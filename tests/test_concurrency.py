import os
import sys
import threading

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import service, scoring  # noqa: E402
from app.db import initialise  # noqa: E402
from app.main import create_app  # noqa: E402


# ---------------------------------------------------------------------------
# Scoring reference cross-check
# ---------------------------------------------------------------------------


def _key(o):
    return (o.team is None, o.team or "", o.points)


def score_key(match):
    """Identify which single team scored end 1 and how many points."""
    end = match.ends[0]
    assert end.is_scored
    return end.score.team, end.score.points


@pytest.mark.parametrize("seed", range(60))
def test_fast_scoring_matches_brute_force(seed):
    import random

    rng = random.Random(seed)
    nr = rng.randint(0, 4)
    ny = rng.randint(0, 4)
    if nr + ny == 0:
        return
    colors = ["red"] * nr + ["yellow"] * ny
    rng.shuffle(colors)
    n = len(colors)
    perm = list(range(n))
    rng.shuffle(perm)
    rank = {s: i for i, s in enumerate(perm)}
    edges = [
        (a, b)
        for a in range(n)
        for b in range(n)
        if a != b and rank[a] < rank[b] and rng.random() < 0.4
    ]
    reach = scoring.closure(n, edges)
    fast = sorted(scoring.possible_outcomes(colors, reach), key=_key)
    slow = scoring.brute_force_outcomes(colors, reach)
    assert fast == slow


@pytest.mark.parametrize("seed", range(3))
def test_fast_scoring_matches_brute_force_sixteen(seed):
    # Dense poset (near total order) keeps the brute-force walk tractable while
    # still exercising the full 8-per-colour size.
    import random

    rng = random.Random(1000 + seed)
    colors = ["red"] * 8 + ["yellow"] * 8
    rng.shuffle(colors)
    n = 16
    perm = list(range(n))
    rng.shuffle(perm)
    rank = {s: i for i, s in enumerate(perm)}
    edges = [
        (a, b)
        for a in range(n)
        for b in range(n)
        if a != b and rank[a] < rank[b] and rng.random() < 0.9
    ]
    reach = scoring.closure(n, edges)
    assert sorted(scoring.possible_outcomes(colors, reach), key=_key) == (
        scoring.brute_force_outcomes(colors, reach)
    )


# ---------------------------------------------------------------------------
# Concurrency: opening the next end racing a correction
# ---------------------------------------------------------------------------


def _interleaved(tmp_path, correction_targets_end_one: bool):
    """Run open-next and a correction concurrently and check a serial ordering.

    Whichever order wins, the final state must be one of:
      * correction committed first, then open (open must be refused if the
        corrected end no longer implies a unique hammer), or
      * open committed first, then the correction is refused if it breaks the
        opened hammer.
    In all cases the persisted state must be internally consistent.
    """
    db = str(tmp_path / "race.db")
    initialise(db)
    app = create_app(db)
    match_id = service.create_match(db, "red").id
    r1 = service.add_stone(db, match_id, 1, "red").stones[0].id
    y1 = service.add_stone(db, match_id, 1, "yellow").stones[1].id
    service.add_comparison(db, match_id, 1, r1, y1)  # red 1 -> hammer yellow

    barrier = threading.Barrier(2)
    results: dict[str, str] = {}

    def do_open():
        barrier.wait()
        try:
            service.open_next_end(db, match_id, 1)
            results["open"] = "ok"
        except service.Conflict:
            results["open"] = "conflict"

    def do_correct():
        barrier.wait()
        # Flip the measurement so red would NOT score -> would imply red hammer.
        try:
            service.replace_measurements(db, match_id, 1, [(y1, r1)])
            results["correct"] = "ok"
        except service.Conflict:
            results["correct"] = "conflict"

    t1 = threading.Thread(target=do_open)
    t2 = threading.Thread(target=do_correct)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    match = service.get_match(db, match_id)
    end1 = match.ends[0]

    # Whatever interleaving happened, the committed state must be a consistent
    # serial order:
    #  * end 1 must store one of the two measurement sets, never a mix;
    #  * if end 2 is open, end 1 must still uniquely imply its hammer;
    #  * totals must match the end-1 outcome actually stored.
    stored = {(c.closer_id, c.farther_id) for c in end1.comparisons}
    assert stored in ({(r1, y1)}, {(y1, r1)})

    expected_hammer = "yellow" if (r1, y1) in stored else "red"
    if len(match.ends) == 2:
        assert match.ends[1].hammer == expected_hammer
        assert end1.next_hammers == [expected_hammer]
        assert results["open"] == "ok"
    else:
        assert results["open"] == "conflict"
        # The correction may or may not have landed; both are serial outcomes.
        assert results["correct"] in ("ok", "conflict")

    if (r1, y1) in stored:
        assert score_key(match) == ("red", 1)
    else:
        assert score_key(match) == ("yellow", 1)

    assert results["open"] in ("ok", "conflict")
    assert results["correct"] in ("ok", "conflict")


def test_race_open_vs_correction(tmp_path):
    for _ in range(5):
        _interleaved(tmp_path, False)


def test_http_race_open_vs_correction(tmp_path):
    """Same race via the HTTP layer, which opens its own connections."""
    db = str(tmp_path / "race_http.db")
    app = create_app(db)
    with TestClient(app) as client:
        m = client.post("/matches", json={"first_hammer": "red"}).json()["id"]
        r1 = client.post(
            f"/matches/{m}/ends/1/stones", json={"color": "red"}
        ).json()["stones"][0]["id"]
        y1 = client.post(
            f"/matches/{m}/ends/1/stones", json={"color": "yellow"}
        ).json()["stones"][1]["id"]
        client.post(
            f"/matches/{m}/ends/1/comparisons",
            json={"closer_id": r1, "farther_id": y1},
        )

        barrier = threading.Barrier(2)
        outcomes: dict[str, int] = {}

        def do_open():
            barrier.wait()
            outcomes["open"] = client.post(
                f"/matches/{m}/ends/1/open-next"
            ).status_code

        def do_correct():
            barrier.wait()
            outcomes["correct"] = client.put(
                f"/matches/{m}/ends/1/comparisons",
                json={"pairs": [{"closer_id": y1, "farther_id": r1}]},
            ).status_code

        threads = [threading.Thread(target=do_open), threading.Thread(target=do_correct)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        match = client.get(f"/matches/{m}").json()
        stored = (match["ends"][0]["comparisons"][0]["closer_id"],
                  match["ends"][0]["comparisons"][0]["farther_id"])
        expected_hammer = "yellow" if stored == (r1, y1) else "red"
        if outcomes["open"] == 201:
            assert len(match["ends"]) == 2
            # Consistency is the invariant: the opened hammer must match what
            # end 1 actually persists.  Both calls may succeed when the
            # correction ran first (then open already saw the corrected set).
            assert match["ends"][1]["hammer"] == expected_hammer
            assert match["ends"][0]["next_hammers"] == [expected_hammer]
            if outcomes["correct"] == 200:
                assert stored == (y1, r1)  # only the flip-first order permits it
            else:
                assert outcomes["correct"] == 409
        else:
            assert outcomes["open"] == 409
            assert match["total"] in (
                {"red": 1, "yellow": 0},
                {"red": 0, "yellow": 1},
            )
