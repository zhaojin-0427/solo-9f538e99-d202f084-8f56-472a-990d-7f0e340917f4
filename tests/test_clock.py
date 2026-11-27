"""Tests for the thinking-time clock (timed matches)."""

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import service  # noqa: E402
from app.main import create_app  # noqa: E402


class FakeClock:
    """Controllable stand-in for the server clock."""

    def __init__(self, start: float = 1_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def fake_clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr(service, "_now", fake)
    return fake


@pytest.fixture
def client(tmp_path, fake_clock):
    db = str(tmp_path / "test.db")
    app = create_app(db)
    with TestClient(app) as c:
        yield c


def make_timed_match(client, first_hammer="red", limit=600):
    r = client.post(
        "/matches",
        json={"first_hammer": first_hammer, "time_limit_seconds": limit},
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


def start(client, match_id, end_no):
    return client.post(f"/matches/{match_id}/ends/{end_no}/clock/start")


def confirm(client, match_id, end_no, throw_no):
    return client.post(
        f"/matches/{match_id}/ends/{end_no}/throws/{throw_no}/confirm"
    )


def clock_of(client, match_id):
    r = client.get(f"/matches/{match_id}/clock")
    assert r.status_code == 200, r.text
    return r.json()


def play_end(client, fake_clock, match_id, end_no, seconds_per_throw=1.0):
    """Confirm all 16 throws of an end, advancing time before each."""
    for throw_no in range(1, 17):
        fake_clock.advance(seconds_per_throw)
        r = confirm(client, match_id, end_no, throw_no)
        assert r.status_code == 201, r.text


# ---------------------------------------------------------------------------
# Match creation and clock lifecycle
# ---------------------------------------------------------------------------


def test_create_timed_match_reports_limit(client):
    r = client.post(
        "/matches", json={"first_hammer": "red", "time_limit_seconds": 300}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["time_limit_seconds"] == 300
    assert body["timed"] is True


def test_create_match_rejects_nonpositive_limit(client):
    for bad in (0, -5):
        r = client.post(
            "/matches",
            json={"first_hammer": "red", "time_limit_seconds": bad},
        )
        assert r.status_code == 422


def test_untimed_match_has_no_clock(client):
    r = client.post("/matches", json={"first_hammer": "red"})
    match_id = r.json()["id"]
    assert r.json()["timed"] is False
    assert clock_of(client, match_id)["timed"] is False
    assert start(client, match_id, 1).status_code == 409
    assert confirm(client, match_id, 1, 1).status_code == 409
    # Untimed open-next is unaffected (blank end opens immediately).
    assert client.post(f"/matches/{match_id}/ends/1/open-next").status_code == 201


def test_clock_before_start(client):
    m = make_timed_match(client, "red", 600)
    state = clock_of(client, m)
    assert state["timed"] is True
    assert state["clock_started"] is False
    assert state["clock_running"] is False
    assert state["current_team"] is None
    assert state["next_throw_no"] is None
    assert state["remaining_seconds"] == {"red": 600.0, "yellow": 600.0}
    assert state["timed_out"] is None
    # Cannot confirm before the referee starts the clock.
    assert confirm(client, m, 1, 1).status_code == 409


def test_non_hammer_team_runs_first(client, fake_clock):
    m = make_timed_match(client, "red", 600)  # red holds the hammer
    r = start(client, m, 1)
    assert r.status_code == 201, r.text
    state = r.json()
    assert state["current_team"] == "yellow"  # non-hammer throws first
    assert state["next_throw_no"] == 1
    assert state["clock_running"] is True

    fake_clock.advance(4.0)
    state = clock_of(client, m)
    assert state["remaining_seconds"]["yellow"] == pytest.approx(596.0)
    assert state["remaining_seconds"]["red"] == pytest.approx(600.0)


def test_second_start_rejected(client):
    m = make_timed_match(client)
    assert start(client, m, 1).status_code == 201
    assert start(client, m, 1).status_code == 409


def test_first_hammer_locked_once_clock_started(client):
    m = make_timed_match(client, "red")
    # Still changeable before the clock starts.
    r = client.put(f"/matches/{m}/first-hammer", json={"first_hammer": "yellow"})
    assert r.status_code == 200
    assert start(client, m, 1).status_code == 201
    r = client.put(f"/matches/{m}/first-hammer", json={"first_hammer": "red"})
    assert r.status_code == 409


# ---------------------------------------------------------------------------
# Confirmations: order, switching, idempotency
# ---------------------------------------------------------------------------


def test_confirmation_switches_team_and_charges_thrower(client, fake_clock):
    m = make_timed_match(client, "red", 600)
    start(client, m, 1)

    fake_clock.advance(5.0)
    r = confirm(client, m, 1, 1)
    assert r.status_code == 201, r.text
    state = r.json()
    assert state["confirmed_throws"] == 1
    assert state["current_team"] == "red"  # switched after yellow's throw
    assert state["next_throw_no"] == 2
    assert state["remaining_seconds"]["yellow"] == pytest.approx(595.0)
    assert state["remaining_seconds"]["red"] == pytest.approx(600.0)

    fake_clock.advance(7.0)
    r = confirm(client, m, 1, 2)
    assert r.status_code == 201, r.text
    state = r.json()
    assert state["current_team"] == "yellow"
    assert state["remaining_seconds"]["red"] == pytest.approx(593.0)
    assert state["remaining_seconds"]["yellow"] == pytest.approx(595.0)


def test_skip_rejected(client):
    m = make_timed_match(client)
    start(client, m, 1)
    assert confirm(client, m, 1, 1).status_code == 201
    # Throw 3 before throw 2: out-of-order confirmation refused.
    r = confirm(client, m, 1, 3)
    assert r.status_code == 409
    state = clock_of(client, m)
    assert state["confirmed_throws"] == 1
    assert state["next_throw_no"] == 2


def test_throw_number_out_of_range_rejected(client):
    m = make_timed_match(client)
    start(client, m, 1)
    assert confirm(client, m, 1, 0).status_code == 422
    assert confirm(client, m, 1, 17).status_code == 422


def test_resend_is_idempotent_no_double_charge_no_switch(client, fake_clock):
    m = make_timed_match(client, "red", 600)
    start(client, m, 1)
    fake_clock.advance(5.0)
    assert confirm(client, m, 1, 1).status_code == 201
    before = clock_of(client, m)

    # Resend the same throw: accepted but changes nothing.
    r = confirm(client, m, 1, 1)
    assert r.status_code == 200, r.text
    after = clock_of(client, m)
    assert after["confirmed_throws"] == before["confirmed_throws"] == 1
    assert after["current_team"] == before["current_team"] == "red"
    assert after["remaining_seconds"] == before["remaining_seconds"]

    # The next real throw still has to be 2.
    assert confirm(client, m, 1, 3).status_code == 409
    assert confirm(client, m, 1, 2).status_code == 201


def test_sixteenth_throw_stops_the_clock(client, fake_clock):
    m = make_timed_match(client, "red", 600)
    start(client, m, 1)
    play_end(client, fake_clock, m, 1, seconds_per_throw=2.0)

    state = clock_of(client, m)
    assert state["end_completed"] is True
    assert state["clock_running"] is False
    assert state["current_team"] is None
    assert state["next_throw_no"] is None
    assert state["confirmed_throws"] == 16
    # 8 throws per team, 2 seconds each.
    assert state["remaining_seconds"]["red"] == pytest.approx(584.0)
    assert state["remaining_seconds"]["yellow"] == pytest.approx(584.0)

    # Time passes: a stopped clock does not burn anyone's time.
    fake_clock.advance(30.0)
    assert clock_of(client, m)["remaining_seconds"] == state["remaining_seconds"]

    # Resending throw 16 is still idempotent.
    assert confirm(client, m, 1, 16).status_code == 200


# ---------------------------------------------------------------------------
# Opening the next end in a timed match
# ---------------------------------------------------------------------------


def test_open_next_requires_sixteen_throws(client, fake_clock):
    m = make_timed_match(client, "red", 600)
    start(client, m, 1)
    # Blank end: hammer would be unique, but the end is not fully thrown.
    r = client.post(f"/matches/{m}/ends/1/open-next")
    assert r.status_code == 409

    for throw_no in range(1, 16):
        fake_clock.advance(1.0)
        assert confirm(client, m, 1, throw_no).status_code == 201
    # 15 of 16: still not enough.
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 409

    fake_clock.advance(1.0)
    assert confirm(client, m, 1, 16).status_code == 201
    r = client.post(f"/matches/{m}/ends/1/open-next")
    assert r.status_code == 201, r.text
    assert r.json()["end_no"] == 2


def test_remaining_time_carries_over_to_next_end(client, fake_clock):
    m = make_timed_match(client, "red", 600)
    start(client, m, 1)
    play_end(client, fake_clock, m, 1, seconds_per_throw=2.0)
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201

    # End 2 starts from the leftover budget, not a fresh 600.
    state = clock_of(client, m)
    assert state["end_no"] == 2
    assert state["remaining_seconds"] == {"red": 584.0, "yellow": 584.0}

    assert start(client, m, 2).status_code == 201
    fake_clock.advance(3.0)
    state = clock_of(client, m)
    # End 2 hammer is still red (blank end 1), so yellow runs first again.
    assert state["current_team"] == "yellow"
    assert state["remaining_seconds"]["yellow"] == pytest.approx(581.0)
    assert state["remaining_seconds"]["red"] == pytest.approx(584.0)


# ---------------------------------------------------------------------------
# Timeout
# ---------------------------------------------------------------------------


def test_timeout_blocks_confirmation_and_open_next(client, fake_clock):
    m = make_timed_match(client, "red", 10)
    start(client, m, 1)
    fake_clock.advance(5.0)
    assert confirm(client, m, 1, 1).status_code == 201  # yellow used 5s

    fake_clock.advance(11.0)  # red's clock has now run 11s > 10s budget
    state = clock_of(client, m)
    assert state["timed_out"] == "red"
    assert state["remaining_seconds"]["red"] <= 0.0

    # New confirmations are refused...
    assert confirm(client, m, 1, 2).status_code == 409
    # ...and so is opening the next end.
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 409
    # The query keeps pointing at the timed-out side.
    assert clock_of(client, m)["timed_out"] == "red"


def test_confirmation_at_the_last_moment_is_accepted(client, fake_clock):
    m = make_timed_match(client, "red", 10)
    start(client, m, 1)
    fake_clock.advance(9.5)  # yellow still has 0.5s when confirming
    r = confirm(client, m, 1, 1)
    assert r.status_code == 201, r.text
    state = clock_of(client, m)
    assert state["timed_out"] is None
    assert state["remaining_seconds"]["yellow"] == pytest.approx(0.5)


def test_timeout_persists_across_restart(tmp_path, fake_clock, monkeypatch):
    """A new app instance on the same database still sees the elapsed time."""
    db = str(tmp_path / "restart.db")
    app = create_app(db)
    with TestClient(app) as client:
        m = make_timed_match(client, "red", 10)
        start(client, m, 1)
        fake_clock.advance(4.0)
        assert confirm(client, m, 1, 1).status_code == 201

    # "Restart": a fresh app over the same database file.  The fake clock
    # stands in for the server clock, which keeps running while the service
    # is down.
    fake_clock.advance(20.0)
    app2 = create_app(db)
    with TestClient(app2) as client2:
        state = clock_of(client2, m)
        assert state["timed_out"] == "red"
        assert state["confirmed_throws"] == 1
        assert confirm(client2, m, 1, 2).status_code == 409


def test_downtime_counts_while_clock_runs(tmp_path, fake_clock):
    db = str(tmp_path / "downtime.db")
    app = create_app(db)
    with TestClient(app) as client:
        m = make_timed_match(client, "red", 100)
        start(client, m, 1)

    fake_clock.advance(30.0)  # service down for 30s with the clock running
    app2 = create_app(db)
    with TestClient(app2) as client2:
        state = clock_of(client2, m)
        # Yellow (non-hammer) was on the clock; the downtime is charged.
        assert state["remaining_seconds"]["yellow"] == pytest.approx(70.0)
        assert state["remaining_seconds"]["red"] == pytest.approx(100.0)
        assert state["timed_out"] is None


# ---------------------------------------------------------------------------
# Concurrency: duplicate confirmations racing
# ---------------------------------------------------------------------------


def test_concurrent_duplicate_confirmation(tmp_path, fake_clock):
    import threading

    db = str(tmp_path / "race.db")
    app = create_app(db)
    with TestClient(app) as client:
        m = make_timed_match(client, "red", 600)
        start(client, m, 1)

        barrier = threading.Barrier(2)
        codes: list[int] = []

        def do_confirm():
            barrier.wait()
            codes.append(confirm(client, m, 1, 1).status_code)

        threads = [threading.Thread(target=do_confirm) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Exactly one confirmation is created; the resend is idempotent.
        assert sorted(codes) == [200, 201]
        state = clock_of(client, m)
        assert state["confirmed_throws"] == 1
        assert state["current_team"] == "red"
        assert state["remaining_seconds"]["red"] == pytest.approx(600.0)
