"""Pure scoring logic for a partially measured curling end.

Distances are only known as pairwise strict comparisons ("stone A is closer to
the button than stone B").  Every total order consistent with those comparisons
is a possible physical outcome.  A team scores one point for each of its stones
that is closer to the button than *every* opponent stone, so in a total order
the score is the number of leading stones of the same colour before the first
opponent stone.

The functions below enumerate the scores reachable over all linear extensions
without enumerating the extensions themselves (8 stones per colour, at most 16
stones, so a bitmask subset walk is cheap and exact).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

RED = "red"
YELLOW = "yellow"
BLANK = None


def opponent(team: str) -> str:
    return YELLOW if team == RED else RED


@dataclass(frozen=True)
class Outcome:
    """A possible end result.  ``team is None`` means a blank end (0 points)."""

    team: str | None
    points: int


def closure(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Transitive closure of a directed graph, as bitmasks of reachable nodes."""
    reach = [0] * n
    for a, b in edges:
        reach[a] |= 1 << b
    for k in range(n):
        bit = 1 << k
        rk = reach[k]
        for i in range(n):
            if reach[i] & bit:
                reach[i] |= rk
    return reach


def creates_cycle(n: int, edges: list[tuple[int, int]], a: int, b: int) -> bool:
    """Would adding edge a -> b (a closer than b) contradict the poset?"""
    if a == b:
        return True
    reach = closure(n, edges)
    return bool((reach[b] >> a) & 1)


def _possible_counts(own: list[int], other: list[int], reach: list[int]) -> set[int]:
    """All counts of ``own`` stones that can precede the first ``other`` stone.

    Pick the first opponent stone ``b0``; it must be minimal among opponents.
    Stones of ``own`` that can be before it are those that are not constrained
    after any opponent and not constrained after ``b0``.  Among those, any
    downward-closed subset (with respect to the own-colour order) that contains
    everything forced before ``b0`` is realisable.  A downward-closed subset of
    size k gives score k.
    """
    counts: set[int] = set()

    for b0 in other:
        # b0 can be the first opponent stone only if no other opponent must
        # precede it.
        if any(b != b0 and ((reach[b] >> b0) & 1) for b in other):
            continue

        candidates: list[int] = []
        for a in own:
            if any((reach[b] >> a) & 1 for b in other):
                continue  # some opponent is forced closer than a
            if (reach[b0] >> a) & 1:
                continue  # b0 is forced closer than a
            candidates.append(a)

        mandatory = {a for a in own if (reach[a] >> b0) & 1}
        if not mandatory <= set(candidates):
            # With b0 minimal this cannot happen; skip defensively rather than
            # produce an unsound score.
            continue

        k = len(candidates)
        index = {stone: i for i, stone in enumerate(candidates)}
        mandatory_mask = 0
        for stone in mandatory:
            mandatory_mask |= 1 << index[stone]

        predecessors = [0] * k
        forbidden = 0
        for i, stone in enumerate(candidates):
            for p in own:
                if p == stone or not ((reach[p] >> stone) & 1):
                    continue
                if p in index:
                    predecessors[i] |= 1 << index[p]
                else:
                    # A predecessor outside the candidate set could not be
                    # placed before stone, so stone cannot be included.
                    forbidden |= 1 << i

        for mask in range(1 << k):
            if mask & mandatory_mask != mandatory_mask:
                continue
            if mask & forbidden:
                continue
            valid = True
            for i in range(k):
                if (mask >> i) & 1 and (predecessors[i] & ~mask):
                    valid = False
                    break
            if valid:
                counts.add(mask.bit_count())

    return counts


def possible_outcomes(colors: list[str], reach: list[int]) -> list[Outcome]:
    """Every end score consistent with the measured strict order.

    ``colors[i]`` is the colour of local stone index ``i``.  Returns outcomes in
    a stable order: red scores ascending, then yellow scores ascending.  A
    single blank outcome is returned only when there are no stones in the house.
    """
    reds = [i for i, c in enumerate(colors) if c == RED]
    yellows = [i for i, c in enumerate(colors) if c == YELLOW]

    if not reds and not yellows:
        return [Outcome(BLANK, 0)]
    if not yellows:
        return [Outcome(RED, len(reds))]
    if not reds:
        return [Outcome(YELLOW, len(yellows))]

    outcomes: list[Outcome] = []
    for points in sorted(c for c in _possible_counts(reds, yellows, reach) if c > 0):
        outcomes.append(Outcome(RED, points))
    for points in sorted(c for c in _possible_counts(yellows, reds, reach) if c > 0):
        outcomes.append(Outcome(YELLOW, points))
    # With stones present at least one team must score in every total order.
    assert outcomes, "non-empty house must produce at least one scoring outcome"
    return outcomes


def possible_next_hammers(outcomes: list[Outcome], current_hammer: str) -> list[str]:
    """Hammers that the next end can have under the possible end scores.

    The scoring team throws first next end (so the opponent has the hammer);
    a blank end carries the current hammer over.
    """
    result: list[str] = []
    for outcome in outcomes:
        hammer = current_hammer if outcome.team is BLANK else opponent(outcome.team)
        if hammer not in result:
            result.append(hammer)
    return result


# ---------------------------------------------------------------------------
# Brute-force reference used by the tests to validate the fast enumeration.
# ---------------------------------------------------------------------------


def _linear_extensions(items: list[int], reach: list[int]):
    n = len(items)
    remaining = set(items)
    order: list[int] = []

    def visit():
        if not remaining:
            yield tuple(order)
            return
        for item in sorted(remaining):
            if any(other != item and ((reach[other] >> item) & 1) for other in remaining):
                continue
            remaining.remove(item)
            order.append(item)
            yield from visit()
            order.pop()
            remaining.add(item)

    yield from visit()


def brute_force_outcomes(colors: list[str], reach: list[int]) -> list[Outcome]:
    """Reference implementation: score every linear extension."""
    n = len(colors)
    found: set[Outcome] = set()
    for order in _linear_extensions(list(range(n)), reach):
        if not order:
            found.add(Outcome(BLANK, 0))
            continue
        first_color = colors[order[0]]
        points = 0
        for stone in order:
            if colors[stone] != first_color:
                break
            points += 1
        found.add(Outcome(first_color, points))
    return sorted(found, key=lambda o: (o.team is None, o.team or "", o.points))


def all_pair_edges(items: list[int]) -> list[tuple[int, int]]:
    return list(combinations(items, 2))
