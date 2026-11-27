import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.main import create_app  # noqa: E402


@pytest.fixture
def client(tmp_path):
    db = str(tmp_path / "test.db")
    app = create_app(db)
    with TestClient(app) as c:
        yield c


def make_match(client, first_hammer="red"):
    r = client.post("/matches", json={"first_hammer": first_hammer})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def add_stone(client, match_id, end_no, color):
    r = client.post(
        f"/matches/{match_id}/ends/{end_no}/stones", json={"color": color}
    )
    assert r.status_code == 201, r.text
    return r.json()


def compare(client, match_id, end_no, closer, farther):
    r = client.post(
        f"/matches/{match_id}/ends/{end_no}/comparisons",
        json={"closer_id": closer, "farther_id": farther},
    )
    return r


def score_of(end):
    if not end["scored"]:
        return None
    return (end["score"]["team"], end["score"]["points"])


def possible(end):
    return sorted(
        (o["team"] is None, o["team"] or "", o["points"])
        for o in end["possible_scores"]
    )


# ---------------------------------------------------------------------------
# Scoring semantics
# ---------------------------------------------------------------------------


def test_blank_end_is_zero_and_opens_with_same_hammer(client):
    m = make_match(client, "red")
    end = client.get(f"/matches/{m}/ends/1").json()
    assert end["possible_scores"] == [{"team": None, "points": 0}]
    assert end["scored"] and end["score"] == {"team": None, "points": 0}
    assert end["next_hammers"] == ["red"]

    nxt = client.post(f"/matches/{m}/ends/1/open-next")
    assert nxt.status_code == 201, nxt.text
    assert nxt.json()["hammer"] == "red"

    match = client.get(f"/matches/{m}").json()
    assert match["total"] == {"red": 0, "yellow": 0}
    assert match["scored_ends"] == 2  # blank ends are scored ends (0 points)


def test_counting_stones_closer_than_all_opponents(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    r2 = add_stone(client, m, 1, "red")["stones"][1]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][2]["id"]
    # r1 < r2 < y1  (fully measured order)
    assert compare(client, m, 1, r1, r2).status_code == 201
    assert compare(client, m, 1, r2, y1).status_code == 201
    assert compare(client, m, 1, r1, y1).status_code == 201
    end = client.get(f"/matches/{m}/ends/1").json()
    assert score_of(end) == ("red", 2)


def test_partial_order_enumerates_all_possible_scores(client):
    m = make_match(client, "yellow")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    y2 = add_stone(client, m, 1, "yellow")["stones"][2]["id"]
    # Only know r1 < y1.  The other yellow y2 is unconstrained: it may come
    # first (yellow 1) or after r1 (red 1).  Yellow 2 is impossible because y1
    # must come after r1.
    assert compare(client, m, 1, r1, y1).status_code == 201
    end = client.get(f"/matches/{m}/ends/1").json()
    assert not end["scored"]
    assert end["score"] is None
    assert possible(end) == [
        (False, "red", 1),
        (False, "yellow", 1),
    ]
    # Possible next hammers: red-scoring -> yellow hammers? No: scoring team
    # throws first, so opponent hammers.  Red scores -> yellow hammer; yellow
    # scores -> red hammer.  So both hammers remain possible.
    assert sorted(end["next_hammers"]) == ["red", "yellow"]

    match = client.get(f"/matches/{m}").json()
    assert match["total"] == {"red": 0, "yellow": 0}
    assert match["scored_ends"] == 0


def test_open_next_rejected_while_hammer_ambiguous(client):
    m = make_match(client, "red")
    add_stone(client, m, 1, "red")
    add_stone(client, m, 1, "yellow")
    # No comparisons: both a red-first and yellow-first order exist.
    r = client.post(f"/matches/{m}/ends/1/open-next")
    assert r.status_code == 409
    # Nothing was opened.
    match = client.get(f"/matches/{m}").json()
    assert len(match["ends"]) == 1


def test_open_next_when_scores_ambiguous_but_hammer_unique(client):
    """The score can still be undecided while the hammer is already fixed."""
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    r2 = add_stone(client, m, 1, "red")["stones"][2]["id"]
    # Only r1 < y1 is known.  r2 may sit before r1 (red 2) or after y1 (red 1),
    # so the score is undecided but red always wins -> end 2 hammer is yellow.
    assert compare(client, m, 1, r1, y1).status_code == 201
    end = client.get(f"/matches/{m}/ends/1").json()
    assert not end["scored"]
    assert possible(end) == [(False, "red", 1), (False, "red", 2)]
    assert end["next_hammers"] == ["yellow"]
    r = client.post(f"/matches/{m}/ends/1/open-next")
    assert r.status_code == 201, r.text
    assert r.json()["hammer"] == "yellow"


def test_contradictory_measurement_rejected(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    r2 = add_stone(client, m, 1, "red")["stones"][1]["id"]
    assert compare(client, m, 1, r1, r2).status_code == 201
    bad = compare(client, m, 1, r2, r1)
    assert bad.status_code == 409
    # Transitive contradiction too.
    y1 = add_stone(client, m, 1, "yellow")["stones"][2]["id"]
    assert compare(client, m, 1, r2, y1).status_code == 201
    assert compare(client, m, 1, y1, r1).status_code == 409


def test_duplicate_measurement_is_idempotent(client):
    m = make_match(client, "red")
    a = add_stone(client, m, 1, "red")["stones"][0]["id"]
    b = add_stone(client, m, 1, "red")["stones"][1]["id"]
    assert compare(client, m, 1, a, b).status_code == 201
    again = compare(client, m, 1, a, b)
    assert again.status_code == 201
    assert len(again.json()["comparisons"]) == 1


def test_eight_stone_limit_per_colour(client):
    m = make_match(client, "red")
    for _ in range(8):
        add_stone(client, m, 1, "red")
    ninth = client.post(
        f"/matches/{m}/ends/1/stones", json={"color": "red"}
    )
    assert ninth.status_code == 409
    # Yellow still available.
    add_stone(client, m, 1, "yellow")


def test_total_counts_only_uniquely_scored_ends(client):
    m = make_match(client, "red")
    # End 1: blank, opens with red hammer.
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    # End 2: red scores 1 uniquely? No stones -> blank too. Add stones instead.
    # End 1 blank means end 2 hammer red. Register two reds fully measured.
    r1 = add_stone(client, m, 2, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 2, "yellow")["stones"][1]["id"]
    assert compare(client, m, 2, r1, y1).status_code == 201
    # r1 closer than y1 -> red 1 unique.
    match = client.get(f"/matches/{m}").json()
    assert match["total"] == {"red": 1, "yellow": 0}
    assert match["scored_ends"] == 2
    assert match["next_hammer"] == "yellow"


# ---------------------------------------------------------------------------
# Opening the next end and corrections
# ---------------------------------------------------------------------------


def test_scoring_team_throws_first_next_end(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    assert compare(client, m, 1, y1, r1).status_code == 201  # yellow 1
    end = client.get(f"/matches/{m}/ends/1").json()
    assert score_of(end) == ("yellow", 1)
    assert end["next_hammers"] == ["red"]  # yellow scored -> red throws first
    nxt = client.post(f"/matches/{m}/ends/1/open-next")
    assert nxt.status_code == 201
    assert nxt.json()["hammer"] == "red"


def test_open_next_twice_rejected(client):
    m = make_match(client, "red")
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 409


def test_correction_updates_total(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    assert compare(client, m, 1, r1, y1).status_code == 201
    assert client.get(f"/matches/{m}").json()["total"] == {"red": 1, "yellow": 0}
    # Correct the measurement: yellow is actually closer than red.
    fix = client.put(
        f"/matches/{m}/ends/1/comparisons",
        json={"pairs": [{"closer_id": y1, "farther_id": r1}]},
    )
    assert fix.status_code == 200, fix.text
    assert client.get(f"/matches/{m}").json()["total"] == {"red": 0, "yellow": 1}
    assert score_of(fix.json()) == ("yellow", 1)


def test_correction_to_cycle_rejected_and_state_unchanged(client):
    m = make_match(client, "red")
    a = add_stone(client, m, 1, "red")["stones"][0]["id"]
    b = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    c = add_stone(client, m, 1, "red")["stones"][2]["id"]
    compare(client, m, 1, a, b)
    compare(client, m, 1, b, c)
    before = client.get(f"/matches/{m}/ends/1").json()
    bad = client.put(
        f"/matches/{m}/ends/1/comparisons",
        json={
            "pairs": [
                {"closer_id": c, "farther_id": b},
                {"closer_id": b, "farther_id": a},
                {"closer_id": a, "farther_id": b},
            ]
        },
    )
    assert bad.status_code == 409
    after = client.get(f"/matches/{m}/ends/1").json()
    assert before["comparisons"] == after["comparisons"]
    assert before["possible_scores"] == after["possible_scores"]


def test_correction_refused_when_next_end_already_opened(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    assert compare(client, m, 1, r1, y1).status_code == 201  # red 1
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    # End 2 hammer is yellow (red scored).  Correcting to "yellow closer" would
    # imply a red hammer -> must be refused.
    fix = client.put(
        f"/matches/{m}/ends/1/comparisons",
        json={"pairs": [{"closer_id": y1, "farther_id": r1}]},
    )
    assert fix.status_code == 409
    match = client.get(f"/matches/{m}").json()
    assert match["total"] == {"red": 1, "yellow": 0}
    assert match["ends"][1]["hammer"] == "yellow"
    assert match["ends"][0]["possible_scores"] == [{"team": "red", "points": 1}]


def test_correction_allowed_after_open_when_hammer_unchanged(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    r2 = add_stone(client, m, 1, "red")["stones"][1]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][2]["id"]
    # red can score 1 or 2 (r1, r2 both closer than y1); hammer for end 2 is
    # yellow either way, so opening is allowed while the score is ambiguous.
    compare(client, m, 1, r1, y1)
    compare(client, m, 1, r2, y1)
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    # Pin the red order so red scores exactly 2 - hammer stays yellow, allowed.
    fix = client.put(
        f"/matches/{m}/ends/1/comparisons",
        json={
            "pairs": [
                {"closer_id": r1, "farther_id": y1},
                {"closer_id": r2, "farther_id": y1},
                {"closer_id": r1, "farther_id": r2},
            ]
        },
    )
    assert fix.status_code == 200, fix.text
    assert fix.json()["score"] == {"team": "red", "points": 2}
    match = client.get(f"/matches/{m}").json()
    assert match["total"] == {"red": 2, "yellow": 0}
    assert match["ends"][1]["hammer"] == "yellow"


def test_cannot_remove_measurement_after_next_end_opened_if_it_breaks_hammer(client):
    m = make_match(client, "red")
    r1 = add_stone(client, m, 1, "red")["stones"][0]["id"]
    y1 = add_stone(client, m, 1, "yellow")["stones"][1]["id"]
    compare(client, m, 1, r1, y1)
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    comp = client.get(f"/matches/{m}/ends/1").json()["comparisons"][0]
    r = client.delete(f"/matches/{m}/ends/1/comparisons/{comp['id']}")
    assert r.status_code == 409
    match = client.get(f"/matches/{m}").json()
    assert [c["id"] for c in match["ends"][0]["comparisons"]] == [comp["id"]]
    assert match["total"] == {"red": 1, "yellow": 0}


def test_stones_frozen_after_next_end_opened(client):
    m = make_match(client, "red")
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    r = client.post(f"/matches/{m}/ends/1/stones", json={"color": "red"})
    assert r.status_code == 409


def test_only_latest_end_is_modifiable(client):
    m = make_match(client, "red")
    assert client.post(f"/matches/{m}/ends/1/open-next").status_code == 201
    r = client.post(f"/matches/{m}/ends/1/stones", json={"color": "red"})
    assert r.status_code == 409
    # The freshly opened end accepts stones.
    assert (
        client.post(f"/matches/{m}/ends/2/stones", json={"color": "yellow"}).status_code
        == 201
    )


def test_first_hammer_can_be_set_before_play(client):
    m = make_match(client, "red")
    r = client.put(f"/matches/{m}/first-hammer", json={"first_hammer": "yellow"})
    assert r.status_code == 200
    assert r.json()["first_hammer"] == "yellow"
    assert client.get(f"/matches/{m}/ends/1").json()["hammer"] == "yellow"


def test_first_hammer_frozen_once_stones_exist(client):
    m = make_match(client, "red")
    add_stone(client, m, 1, "red")
    r = client.put(f"/matches/{m}/first-hammer", json={"first_hammer": "yellow"})
    assert r.status_code == 409


def test_not_found_paths(client):
    assert client.get("/matches/999").status_code == 404
    m = make_match(client, "red")
    assert client.get(f"/matches/{m}/ends/2").status_code == 404


def test_docs_served(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/matches" in schema["paths"]
