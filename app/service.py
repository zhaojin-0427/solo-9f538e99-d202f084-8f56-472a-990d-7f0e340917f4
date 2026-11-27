"""Match rules layered on top of SQLite.

Model
-----
* A match records ``first_hammer``: the team that throws last (holds the hammer)
  in the first end.
* Each end stores its hammer.  End 1 uses ``first_hammer``; later ends get their
  hammer when the referee opens them.
* Stones are registered in the house per end, up to 8 per colour.
* Measurements are strict closeness comparisons between two registered stones.
  A comparison that would contradict the current partial order (create a cycle)
  is rejected.
* The possible end scores are those of *every* strict total order consistent
  with the measurements.  A blank score (0 points) is possible only when the
  house is empty.
* ``scored`` is true when exactly one end score is possible.  The running total
  sums only ``scored`` ends.
* The next end may be opened once every possible end score implies the same
  next hammer.  The scoring team throws first next end, so the *opponent* holds
  the hammer; a blank end carries the hammer over.
* Any change to an end whose successor has already been opened (a correction or
  an extra measurement) must still leave that successor's hammer as the unique
  possible one.  Otherwise the whole change is rejected and the stored
  measurements, scores and totals stay untouched.

Writers use ``BEGIN IMMEDIATE`` so a whole read-validate-write cycle is
serialised; an "open next end" racing a "correct measurement" therefore always
observes one of the two possible orderings.

The API layer maps :class:`Conflict` to HTTP 409 and :class:`NotFound` to 404.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from . import scoring
from .db import Conflict, read_tx, write_tx

MAX_STONES_PER_COLOUR = 8


class NotFound(Exception):
    pass


class InvalidRequest(Exception):
    pass


@dataclass
class StoneView:
    id: int
    color: str


@dataclass
class ComparisonView:
    id: int
    closer_id: int
    farther_id: int


@dataclass
class EndView:
    end_no: int
    hammer: str
    stones: list[StoneView]
    comparisons: list[ComparisonView]
    outcomes: list[scoring.Outcome]
    is_scored: bool
    next_hammers: list[str]
    opened: bool

    @property
    def score(self) -> scoring.Outcome | None:
        return self.outcomes[0] if self.is_scored else None

    def to_dict(self) -> dict:
        score = self.score
        return {
            "end_no": self.end_no,
            "hammer": self.hammer,
            "stones": [{"id": s.id, "color": s.color} for s in self.stones],
            "comparisons": [
                {"id": c.id, "closer_id": c.closer_id, "farther_id": c.farther_id}
                for c in self.comparisons
            ],
            "possible_scores": [
                {"team": o.team, "points": o.points} for o in self.outcomes
            ],
            "scored": self.is_scored,
            "score": None
            if score is None
            else {"team": score.team, "points": score.points},
            "next_hammers": self.next_hammers,
            "next_end_opened": self.opened,
        }


@dataclass
class MatchView:
    id: int
    first_hammer: str
    ends: list[EndView] = field(default_factory=list)
    total_red: int = 0
    total_yellow: int = 0
    scored_ends: int = 0
    next_hammer: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "first_hammer": self.first_hammer,
            "ends": [e.to_dict() for e in self.ends],
            "total": {"red": self.total_red, "yellow": self.total_yellow},
            "scored_ends": self.scored_ends,
            "next_hammer": self.next_hammer,
        }


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _end_row(conn: sqlite3.Connection, match_id: int, end_no: int) -> sqlite3.Row:
    row = conn.execute(
        "SELECT id, match_id, end_no, hammer FROM ends WHERE match_id = ? AND end_no = ?",
        (match_id, end_no),
    ).fetchone()
    if row is None:
        raise NotFound(f"end {end_no} not found for match {match_id}")
    return row


def _load_end(conn: sqlite3.Connection, row: sqlite3.Row) -> EndView:
    match_id = row["match_id"]
    end_id = row["id"]
    end_no = row["end_no"]

    stones = [
        StoneView(id=r["id"], color=r["color"])
        for r in conn.execute(
            "SELECT id, color FROM stones WHERE end_id = ? ORDER BY id", (end_id,)
        )
    ]
    comparisons = [
        ComparisonView(id=r["id"], closer_id=r["closer_id"], farther_id=r["farther_id"])
        for r in conn.execute(
            "SELECT id, closer_id, farther_id FROM comparisons WHERE end_id = ? ORDER BY id",
            (end_id,),
        )
    ]

    index = {s.id: i for i, s in enumerate(stones)}
    colors = [s.color for s in stones]
    edges = [(index[c.closer_id], index[c.farther_id]) for c in comparisons]
    reach = scoring.closure(len(stones), edges) if stones else []
    outcomes = scoring.possible_outcomes(colors, reach)

    opened = (
        conn.execute(
            "SELECT 1 FROM ends WHERE match_id = ? AND end_no = ?",
            (match_id, end_no + 1),
        ).fetchone()
        is not None
    )

    return EndView(
        end_no=end_no,
        hammer=row["hammer"],
        stones=stones,
        comparisons=comparisons,
        outcomes=outcomes,
        is_scored=len(outcomes) == 1,
        next_hammers=scoring.possible_next_hammers(outcomes, row["hammer"]),
        opened=opened,
    )


def _load_match(conn: sqlite3.Connection, match_id: int) -> MatchView:
    match = conn.execute(
        "SELECT id, first_hammer FROM matches WHERE id = ?", (match_id,)
    ).fetchone()
    if match is None:
        raise NotFound(f"match {match_id} not found")

    view = MatchView(id=match["id"], first_hammer=match["first_hammer"])
    for row in conn.execute(
        "SELECT id, match_id, end_no, hammer FROM ends WHERE match_id = ? ORDER BY end_no",
        (match_id,),
    ):
        end = _load_end(conn, row)
        view.ends.append(end)
        if end.is_scored:
            view.scored_ends += 1
            if end.score.team == scoring.RED:
                view.total_red += end.score.points
            elif end.score.team == scoring.YELLOW:
                view.total_yellow += end.score.points

    view.next_hammer = None
    if view.ends and not view.ends[-1].opened:
        # The hammer a not-yet-opened next end would have, if already unique.
        hammers = view.ends[-1].next_hammers
        view.next_hammer = hammers[0] if len(hammers) == 1 else None
    return view


# ---------------------------------------------------------------------------
# Mutation helpers
# ---------------------------------------------------------------------------


def _stone_index(conn: sqlite3.Connection, end_id: int):
    rows = conn.execute(
        "SELECT id, color FROM stones WHERE end_id = ? ORDER BY id", (end_id,)
    ).fetchall()
    ids = [r["id"] for r in rows]
    colors = [r["color"] for r in rows]
    return ids, {sid: i for i, sid in enumerate(ids)}, colors


def _stored_edges(conn: sqlite3.Connection, end_id: int):
    return conn.execute(
        "SELECT id, closer_id, farther_id FROM comparisons WHERE end_id = ? ORDER BY id",
        (end_id,),
    ).fetchall()


def _add_stone(conn: sqlite3.Connection, end_id: int, color: str) -> int:
    if color not in (scoring.RED, scoring.YELLOW):
        raise InvalidRequest("color must be 'red' or 'yellow'")
    count = conn.execute(
        "SELECT COUNT(*) AS n FROM stones WHERE end_id = ? AND color = ?",
        (end_id, color),
    ).fetchone()["n"]
    if count >= MAX_STONES_PER_COLOUR:
        raise Conflict(f"end already holds {MAX_STONES_PER_COLOUR} {color} stones")
    used = {
        r["slot"]
        for r in conn.execute("SELECT slot FROM stones WHERE end_id = ?", (end_id,))
    }
    slot = 0
    while slot in used:
        slot += 1
    cur = conn.execute(
        "INSERT INTO stones (end_id, color, slot) VALUES (?, ?, ?)",
        (end_id, color, slot),
    )
    return cur.lastrowid


def _require_last_end(conn: sqlite3.Connection, match_id: int, end_no: int) -> None:
    last = conn.execute(
        "SELECT COALESCE(MAX(end_no), 0) AS n FROM ends WHERE match_id = ?",
        (match_id,),
    ).fetchone()["n"]
    if end_no != last:
        raise InvalidRequest(
            f"only the latest end ({last}) can be modified, not end {end_no}"
        )


def _successor(conn: sqlite3.Connection, row: sqlite3.Row) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT id, end_no, hammer FROM ends WHERE match_id = ? AND end_no = ?",
        (row["match_id"], row["end_no"] + 1),
    ).fetchone()


def _enforce_opened_hammer(conn: sqlite3.Connection, row: sqlite3.Row) -> None:
    """Reject a change that breaks an already-opened successor's hammer."""
    following = _successor(conn, row)
    if following is None:
        return
    end = _load_end(conn, row)
    if end.next_hammers != [following["hammer"]]:
        raise Conflict(
            f"change would not uniquely support the already-opened hammer of end "
            f"{following['end_no']} ({following['hammer']}); rejected"
        )


def _validate_pair(
    ids: list[int], index: dict[int, int], edges, a: int, b: int
) -> None:
    if a not in index or b not in index:
        raise NotFound("both stones must belong to this end")
    if a == b:
        raise InvalidRequest("a stone cannot be closer than itself")
    if scoring.creates_cycle(len(ids), edges, index[a], index[b]):
        raise Conflict("measurement contradicts earlier measurements (would cycle)")


# ---------------------------------------------------------------------------
# Public operations
# ---------------------------------------------------------------------------


def create_match(db_path: str, first_hammer: str) -> MatchView:
    if first_hammer not in (scoring.RED, scoring.YELLOW):
        raise InvalidRequest("first_hammer must be 'red' or 'yellow'")
    with write_tx(db_path) as conn:
        match_id = conn.execute(
            "INSERT INTO matches (first_hammer) VALUES (?)", (first_hammer,)
        ).lastrowid
        conn.execute(
            "INSERT INTO ends (match_id, end_no, hammer) VALUES (?, 1, ?)",
            (match_id, first_hammer),
        )
        return _load_match(conn, match_id)


def get_match(db_path: str, match_id: int) -> MatchView:
    with read_tx(db_path) as conn:
        return _load_match(conn, match_id)


def list_matches(db_path: str) -> list[MatchView]:
    with read_tx(db_path) as conn:
        ids = [
            r["id"]
            for r in conn.execute("SELECT id FROM matches ORDER BY id DESC").fetchall()
        ]
        return [_load_match(conn, match_id) for match_id in ids]


def set_first_hammer(db_path: str, match_id: int, first_hammer: str) -> MatchView:
    """Set the first end's hammer, allowed only before anything is recorded."""
    if first_hammer not in (scoring.RED, scoring.YELLOW):
        raise InvalidRequest("first_hammer must be 'red' or 'yellow'")
    with write_tx(db_path) as conn:
        match = conn.execute(
            "SELECT id FROM matches WHERE id = ?", (match_id,)
        ).fetchone()
        if match is None:
            raise NotFound(f"match {match_id} not found")
        ends = conn.execute(
            "SELECT id, end_no FROM ends WHERE match_id = ?", (match_id,)
        ).fetchall()
        if len(ends) != 1:
            raise Conflict("the first hammer can only change before later ends open")
        stones = conn.execute(
            "SELECT COUNT(*) AS n FROM stones WHERE end_id = ?", (ends[0]["id"],)
        ).fetchone()["n"]
        if stones:
            raise Conflict(
                "the first hammer can only change before stones are registered"
            )
        conn.execute(
            "UPDATE matches SET first_hammer = ? WHERE id = ?",
            (first_hammer, match_id),
        )
        conn.execute(
            "UPDATE ends SET hammer = ? WHERE id = ?", (first_hammer, ends[0]["id"])
        )
        return _load_match(conn, match_id)


def get_end(db_path: str, match_id: int, end_no: int) -> EndView:
    with read_tx(db_path) as conn:
        return _load_end(conn, _end_row(conn, match_id, end_no))


def add_stone(db_path: str, match_id: int, end_no: int, color: str) -> EndView:
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)
        if color not in (scoring.RED, scoring.YELLOW):
            raise InvalidRequest("color must be 'red' or 'yellow'")
        if _successor(conn, row) is not None:
            raise Conflict(
                f"end {end_no + 1} has already started; stones in end {end_no} "
                "are frozen"
            )
        _require_last_end(conn, match_id, end_no)
        _add_stone(conn, row["id"], color)
        return _load_end(conn, row)


def remove_stone(db_path: str, match_id: int, end_no: int, stone_id: int) -> EndView:
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)
        if _successor(conn, row) is not None:
            raise Conflict(
                f"end {end_no + 1} has already started; stones in end {end_no} "
                "are frozen"
            )
        _require_last_end(conn, match_id, end_no)
        stone = conn.execute(
            "SELECT id FROM stones WHERE id = ? AND end_id = ?", (stone_id, row["id"])
        ).fetchone()
        if stone is None:
            raise NotFound(f"stone {stone_id} not found in end {end_no}")
        conn.execute(
            "DELETE FROM comparisons WHERE closer_id = ? OR farther_id = ?",
            (stone_id, stone_id),
        )
        conn.execute("DELETE FROM stones WHERE id = ?", (stone_id,))
        return _load_end(conn, row)


def add_comparison(
    db_path: str, match_id: int, end_no: int, closer_id: int, farther_id: int
) -> EndView:
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)
        end_id = row["id"]
        ids, index, _ = _stone_index(conn, end_id)

        exists = conn.execute(
            "SELECT 1 FROM comparisons WHERE end_id = ? AND closer_id = ? AND farther_id = ?",
            (end_id, closer_id, farther_id),
        ).fetchone()
        if exists is not None:
            return _load_end(conn, row)  # idempotent: nothing changes

        edges = [
            (index[r["closer_id"]], index[r["farther_id"]])
            for r in _stored_edges(conn, end_id)
        ]
        _validate_pair(ids, index, edges, closer_id, farther_id)
        conn.execute(
            "INSERT INTO comparisons (end_id, closer_id, farther_id) VALUES (?, ?, ?)",
            (end_id, closer_id, farther_id),
        )
        _enforce_opened_hammer(conn, row)
        return _load_end(conn, row)


def delete_comparison(
    db_path: str, match_id: int, end_no: int, comparison_id: int
) -> EndView:
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)
        cur = conn.execute(
            "DELETE FROM comparisons WHERE id = ? AND end_id = ?",
            (comparison_id, row["id"]),
        )
        if cur.rowcount == 0:
            raise NotFound(f"comparison {comparison_id} not found in end {end_no}")
        _enforce_opened_hammer(conn, row)
        return _load_end(conn, row)


def replace_measurements(
    db_path: str,
    match_id: int,
    end_no: int,
    pairs: list[tuple[int, int]],
) -> EndView:
    """Correct an end's measurements atomically.

    ``pairs`` is the complete corrected measurement set (``(closer, farther)``).
    The replacement is rejected if it cycles or if the successor end is already
    open and the corrected set no longer uniquely supports its hammer; in either
    case nothing is written.
    """
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)
        end_id = row["id"]
        ids, index, colors = _stone_index(conn, end_id)

        normalised: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for a, b in pairs:
            if a not in index or b not in index:
                raise NotFound("all corrected stones must belong to this end")
            if a == b:
                raise InvalidRequest("a stone cannot be closer than itself")
            if (a, b) not in seen:
                seen.add((a, b))
                normalised.append((a, b))

        idx_edges = [(index[a], index[b]) for a, b in normalised]
        reach = scoring.closure(len(ids), idx_edges) if ids else []
        if any((reach[b] >> a) & 1 for a, b in idx_edges):
            raise Conflict("corrected measurements contradict each other (cycle)")

        # Compute the guard before touching stored rows, then apply atomically.
        outcomes = scoring.possible_outcomes(colors, reach)
        following = conn.execute(
            "SELECT hammer FROM ends WHERE match_id = ? AND end_no = ?",
            (match_id, end_no + 1),
        ).fetchone()
        if following is not None:
            hammers = scoring.possible_next_hammers(outcomes, row["hammer"])
            if hammers != [following["hammer"]]:
                raise Conflict(
                    f"correction would not uniquely support the already-opened "
                    f"hammer of end {end_no + 1} ({following['hammer']}); rejected"
                )

        conn.execute("DELETE FROM comparisons WHERE end_id = ?", (end_id,))
        for a, b in normalised:
            conn.execute(
                "INSERT INTO comparisons (end_id, closer_id, farther_id) VALUES (?, ?, ?)",
                (end_id, a, b),
            )
        return _load_end(conn, row)


def open_next_end(db_path: str, match_id: int, end_no: int) -> EndView:
    """Open end ``end_no + 1`` once end ``end_no`` implies one hammer."""
    with write_tx(db_path) as conn:
        _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)

        following = conn.execute(
            "SELECT id, match_id, end_no, hammer FROM ends "
            "WHERE match_id = ? AND end_no = ?",
            (match_id, end_no + 1),
        ).fetchone()
        if following is not None:
            raise Conflict(f"end {end_no + 1} is already open")
        _require_last_end(conn, match_id, end_no)

        end = _load_end(conn, row)
        if len(end.next_hammers) != 1:
            raise Conflict(
                "possible end scores do not agree on the next hammer "
                f"({', '.join(end.next_hammers)}); cannot open next end"
            )
        hammer = end.next_hammers[0]
        new_id = conn.execute(
            "INSERT INTO ends (match_id, end_no, hammer) VALUES (?, ?, ?)",
            (match_id, end_no + 1, hammer),
        ).lastrowid
        return _load_end(
            conn,
            conn.execute(
                "SELECT id, match_id, end_no, hammer FROM ends WHERE id = ?", (new_id,)
            ).fetchone(),
        )
