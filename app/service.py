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

Thinking-time clock (timed matches only)
----------------------------------------
* A match created with ``time_limit_seconds`` gives each team that much
  thinking time for the whole match; leftovers carry over to the next end.
* The referee starts the clock of every end.  The non-hammer team throws (and
  runs its clock) first; teams alternate per throw, 16 throws per end.  The
  first end's start locks the first hammer.
* Throw confirmations are sequential by throw number.  Skips are rejected;
  re-confirming an already stored throw is idempotent (no extra deduction, no
  team switch).  The 16th confirmation stops the clock for the end.
* A timed end must have all 16 throws confirmed before the next end opens.
* Time is computed from absolute server timestamps, so downtime while a clock
  runs is charged as usual.  When a team's remaining time reaches zero the
  query reports the timed-out side and further confirmations and opening the
  next end are rejected.

Writers use ``BEGIN IMMEDIATE`` so a whole read-validate-write cycle is
serialised; an "open next end" racing a "correct measurement" therefore always
observes one of the two possible orderings.

The API layer maps :class:`Conflict` to HTTP 409 and :class:`NotFound` to 404.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field

from . import clock, scoring
from .db import Conflict, read_tx, write_tx

MAX_STONES_PER_COLOUR = 8


def _now() -> float:
    """Server time in seconds since the epoch (the single time authority)."""
    return time.time()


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
    time_limit_seconds: int | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "first_hammer": self.first_hammer,
            "time_limit_seconds": self.time_limit_seconds,
            "timed": self.time_limit_seconds is not None,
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
        "SELECT id, first_hammer, time_limit_seconds FROM matches WHERE id = ?",
        (match_id,),
    ).fetchone()
    if match is None:
        raise NotFound(f"match {match_id} not found")

    view = MatchView(
        id=match["id"],
        first_hammer=match["first_hammer"],
        time_limit_seconds=match["time_limit_seconds"],
    )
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


# ---------------------------------------------------------------------------
# Thinking-time clock
# ---------------------------------------------------------------------------


def _clock_events(conn: sqlite3.Connection, match_id: int) -> list[clock.EndEvents]:
    """Stored clock events of every end, ordered by end number."""
    rows = conn.execute(
        "SELECT e.id AS end_id, e.end_no, e.hammer, c.started_at "
        "FROM ends e LEFT JOIN end_clocks c ON c.end_id = e.id "
        "WHERE e.match_id = ? ORDER BY e.end_no",
        (match_id,),
    ).fetchall()
    events: list[clock.EndEvents] = []
    for row in rows:
        confirmations = [
            (r["throw_no"], r["team"], r["confirmed_at"])
            for r in conn.execute(
                "SELECT throw_no, team, confirmed_at FROM throw_confirmations "
                "WHERE end_id = ? ORDER BY throw_no",
                (row["end_id"],),
            )
        ]
        events.append(
            clock.EndEvents(
                end_no=row["end_no"],
                hammer=row["hammer"],
                started_at=row["started_at"],
                confirmations=confirmations,
            )
        )
    return events


def _clock_status(
    conn: sqlite3.Connection, match: MatchView, now: float
) -> clock.ClockStatus:
    return clock.status(match.time_limit_seconds, _clock_events(conn, match.id), now)


def _require_not_timed_out(status: clock.ClockStatus) -> None:
    if status.timed_out is not None:
        raise Conflict(f"team {status.timed_out} has run out of thinking time")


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


def create_match(
    db_path: str, first_hammer: str, time_limit_seconds: int | None = None
) -> MatchView:
    if first_hammer not in (scoring.RED, scoring.YELLOW):
        raise InvalidRequest("first_hammer must be 'red' or 'yellow'")
    if time_limit_seconds is not None:
        if not isinstance(time_limit_seconds, int) or time_limit_seconds <= 0:
            raise InvalidRequest("time_limit_seconds must be a positive integer")
    with write_tx(db_path) as conn:
        match_id = conn.execute(
            "INSERT INTO matches (first_hammer, time_limit_seconds) VALUES (?, ?)",
            (first_hammer, time_limit_seconds),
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
        started = conn.execute(
            "SELECT 1 FROM end_clocks WHERE end_id = ?", (ends[0]["id"],)
        ).fetchone()
        if started is not None:
            raise Conflict(
                "the first hammer is locked once the first end's clock has started"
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
    """Open end ``end_no + 1`` once end ``end_no`` implies one hammer.

    In a timed match the end must additionally have all 16 throws confirmed
    and neither team may have run out of thinking time.
    """
    with write_tx(db_path) as conn:
        match = _load_match(conn, match_id)
        row = _end_row(conn, match_id, end_no)

        following = conn.execute(
            "SELECT id, match_id, end_no, hammer FROM ends "
            "WHERE match_id = ? AND end_no = ?",
            (match_id, end_no + 1),
        ).fetchone()
        if following is not None:
            raise Conflict(f"end {end_no + 1} is already open")
        _require_last_end(conn, match_id, end_no)

        if match.time_limit_seconds is not None:
            status = _clock_status(conn, match, _now())
            _require_not_timed_out(status)
            confirmed = conn.execute(
                "SELECT COUNT(*) AS n FROM throw_confirmations "
                "WHERE end_id = ?",
                (row["id"],),
            ).fetchone()["n"]
            if confirmed < clock.THROWS_PER_END:
                raise Conflict(
                    f"timed match: end {end_no} has {confirmed} of "
                    f"{clock.THROWS_PER_END} confirmed throws; cannot open "
                    "the next end yet"
                )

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


# ---------------------------------------------------------------------------
# Thinking-time clock operations
# ---------------------------------------------------------------------------


def get_clock(db_path: str, match_id: int) -> clock.ClockStatus:
    """Current clock snapshot: throwing team, throw number, remaining times."""
    with read_tx(db_path) as conn:
        match = _load_match(conn, match_id)
        return _clock_status(conn, match, _now())


def start_clock(db_path: str, match_id: int, end_no: int) -> clock.ClockStatus:
    """Start the thinking-time clock for an end (referee opens the end).

    The non-hammer team's clock runs first.  Starting the first end locks the
    first hammer.  Starting an end whose clock already started is a conflict.
    """
    with write_tx(db_path) as conn:
        match = _load_match(conn, match_id)
        if match.time_limit_seconds is None:
            raise Conflict("match is not timed; no clock to start")
        row = _end_row(conn, match_id, end_no)
        _require_last_end(conn, match_id, end_no)
        now = _now()
        status = _clock_status(conn, match, now)
        _require_not_timed_out(status)
        existing = conn.execute(
            "SELECT 1 FROM end_clocks WHERE end_id = ?", (row["id"],)
        ).fetchone()
        if existing is not None:
            raise Conflict(f"clock for end {end_no} has already been started")
        conn.execute(
            "INSERT INTO end_clocks (end_id, started_at) VALUES (?, ?)",
            (row["id"], now),
        )
        return _clock_status(conn, match, now)


def confirm_throw(
    db_path: str, match_id: int, end_no: int, throw_no: int
) -> tuple[clock.ClockStatus, bool]:
    """Confirm that throw ``throw_no`` of end ``end_no`` has been delivered.

    Returns ``(status, created)``.  Confirmations must arrive in order: a
    skipped number is a conflict.  Re-confirming an already stored throw is
    idempotent — it changes nothing (no extra time charged, no team switch)
    and returns ``created=False``.  A confirmation arriving after the throwing
    team's time has run out is rejected.  The 16th confirmation stops the
    clock for the end.
    """
    if not 1 <= throw_no <= clock.THROWS_PER_END:
        raise InvalidRequest(f"throw_no must be in 1..{clock.THROWS_PER_END}")
    with write_tx(db_path) as conn:
        match = _load_match(conn, match_id)
        if match.time_limit_seconds is None:
            raise Conflict("match is not timed; throws are not clocked")
        row = _end_row(conn, match_id, end_no)
        started = conn.execute(
            "SELECT started_at FROM end_clocks WHERE end_id = ?", (row["id"],)
        ).fetchone()
        if started is None:
            raise Conflict(f"clock for end {end_no} has not been started")

        existing = conn.execute(
            "SELECT 1 FROM throw_confirmations WHERE end_id = ? AND throw_no = ?",
            (row["id"], throw_no),
        ).fetchone()
        now = _now()
        if existing is not None:
            # Idempotent resend: no extra deduction, no team switch.
            return _clock_status(conn, match, now), False

        _require_last_end(conn, match_id, end_no)
        status = _clock_status(conn, match, now)
        _require_not_timed_out(status)
        expected = status.confirmed_throws + 1
        if throw_no != expected:
            raise Conflict(
                f"throw {throw_no} cannot be confirmed now; throw {expected} "
                "is next (confirmations must be sequential)"
            )
        team = clock.throw_team(row["hammer"], throw_no)
        conn.execute(
            "INSERT INTO throw_confirmations (end_id, throw_no, team, confirmed_at) "
            "VALUES (?, ?, ?, ?)",
            (row["id"], throw_no, team, now),
        )
        return _clock_status(conn, match, now), True
