"""Thinking-time ("shot clock") accounting for a timed match.

Pure functions and value objects; no I/O.  The service layer loads the stored
clock events (one optional ``started_at`` per end plus the confirmed throws)
and asks this module how much thinking time each team has consumed.

Model
-----
* A match may have a per-team thinking budget of ``time_limit_seconds``.
* The referee starts the clock for each end.  The team *without* the hammer
  throws first, so its clock runs first; teams then alternate every throw.
* Throw ``k`` (1-based) belongs to the non-hammer team for odd ``k`` and to
  the hammer team for even ``k``; an end has exactly ``THROWS_PER_END`` throws.
* Each confirmed throw records the server time of its confirmation.  The
  interval since the previous event (start or previous confirmation) is
  charged to the team that just threw.  After the 16th confirmation the clock
  stops and both teams keep their remaining time for the next end.
* All timestamps are absolute server times, so time keeps accruing while the
  service is down: a restart does not pause a running clock.
* A team is *timed out* when its clock is running and its remaining time has
  reached zero.  Only the running team's remainder decreases, so at most one
  side can be timed out and the condition, once true, stays true.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import scoring

THROWS_PER_END = 16


def throw_team(hammer: str, throw_no: int) -> str:
    """Team that makes 1-based throw ``throw_no`` in an end.

    The non-hammer team throws first, so it takes the odd-numbered throws and
    the hammer team takes the even-numbered ones (including the last one).
    """
    if not 1 <= throw_no <= THROWS_PER_END:
        raise ValueError(f"throw_no must be in 1..{THROWS_PER_END}")
    first = scoring.opponent(hammer)
    return first if throw_no % 2 == 1 else hammer


@dataclass
class EndEvents:
    """Stored clock events of one end."""

    end_no: int
    hammer: str
    started_at: float | None
    # (throw_no, team, confirmed_at), sorted by throw_no.
    confirmations: list[tuple[int, str, float]] = field(default_factory=list)

    @property
    def completed(self) -> bool:
        return len(self.confirmations) >= THROWS_PER_END


@dataclass
class ClockStatus:
    """Snapshot of a match's thinking-time state at one instant."""

    timed: bool
    time_limit_seconds: int | None
    end_no: int | None
    hammer: str | None
    started: bool
    running: bool
    completed: bool
    current_team: str | None
    next_throw_no: int | None
    confirmed_throws: int
    remaining: dict[str, float] | None
    timed_out: str | None

    def to_dict(self) -> dict:
        remaining = None
        if self.remaining is not None:
            remaining = {team: round(sec, 3) for team, sec in self.remaining.items()}
        return {
            "timed": self.timed,
            "time_limit_seconds": self.time_limit_seconds,
            "end_no": self.end_no,
            "hammer": self.hammer,
            "clock_started": self.started,
            "clock_running": self.running,
            "end_completed": self.completed,
            "current_team": self.current_team,
            "next_throw_no": self.next_throw_no,
            "confirmed_throws": self.confirmed_throws,
            "remaining_seconds": remaining,
            "timed_out": self.timed_out,
        }


def consumed_time(events: list[EndEvents], now: float) -> dict[str, float]:
    """Thinking time consumed by each team across all ends, at instant ``now``.

    Every confirmation charges the elapsed interval since the previous event
    to the throwing team.  A still-running end additionally charges the
    interval from its last event up to ``now`` to the team due to throw next.
    """
    consumed = {scoring.RED: 0.0, scoring.YELLOW: 0.0}
    for end in events:
        if end.started_at is None:
            continue
        previous = end.started_at
        for _throw_no, team, confirmed_at in end.confirmations:
            consumed[team] += confirmed_at - previous
            previous = confirmed_at
        if not end.completed:
            on_clock = throw_team(end.hammer, len(end.confirmations) + 1)
            consumed[on_clock] += now - previous
    return consumed


def status(
    time_limit_seconds: int | None,
    events: list[EndEvents],
    now: float,
) -> ClockStatus:
    """Clock snapshot for the match's latest end at instant ``now``."""
    if time_limit_seconds is None:
        return ClockStatus(
            timed=False,
            time_limit_seconds=None,
            end_no=None,
            hammer=None,
            started=False,
            running=False,
            completed=False,
            current_team=None,
            next_throw_no=None,
            confirmed_throws=0,
            remaining=None,
            timed_out=None,
        )

    consumed = consumed_time(events, now)
    remaining = {
        team: float(time_limit_seconds) - used for team, used in consumed.items()
    }

    current = events[-1] if events else None
    if current is None:
        return ClockStatus(
            timed=True,
            time_limit_seconds=time_limit_seconds,
            end_no=None,
            hammer=None,
            started=False,
            running=False,
            completed=False,
            current_team=None,
            next_throw_no=None,
            confirmed_throws=0,
            remaining=remaining,
            timed_out=None,
        )

    started = current.started_at is not None
    completed = current.completed
    running = started and not completed
    confirmed = len(current.confirmations)
    current_team = throw_team(current.hammer, confirmed + 1) if running else None
    timed_out = None
    if running and remaining[current_team] <= 0.0:
        timed_out = current_team

    return ClockStatus(
        timed=True,
        time_limit_seconds=time_limit_seconds,
        end_no=current.end_no,
        hammer=current.hammer,
        started=started,
        running=running,
        completed=completed,
        current_team=current_team,
        next_throw_no=confirmed + 1 if running else None,
        confirmed_throws=confirmed,
        remaining=remaining,
        timed_out=timed_out,
    )
