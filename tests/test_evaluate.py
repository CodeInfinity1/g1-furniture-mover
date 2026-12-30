import csv

import pytest

from mover.evaluate import PLANNERS, evaluate, summary


def test_walking_straight_ahead_gets_the_box_to_a_goal_ahead_but_not_beside():
    rows = evaluate("box", "straight", test="around", tries=1, directions=(0, 90), limit=12)
    assert [row["direction"] for row in rows] == [0, 90]
    assert not rows[1]["done"]
    assert rows[1]["seconds"] == pytest.approx(12)
    assert rows[1]["left"] > 1  # metres to the goal


def test_every_planner_can_be_evaluated(tmp_path):
    out = tmp_path / "results.csv"
    for planner in PLANNERS:
        evaluate("box", planner, test="paper", tries=1, limit=0.4, out=out)
    with open(out) as file:
        rows = list(csv.DictReader(file))
    assert [row["planner"] for row in rows] == list(PLANNERS)
    assert {row["scene"] for row in rows} == {"box"} and rows[0]["direction"] == ""
    # how many robot seconds it simulates to plan one second
    simulated = {row["planner"]: float(row["simulated"]) for row in rows}
    assert simulated["straight"] == 0
    assert simulated["paper"] == pytest.approx(32 * 2.5 * 20)
    assert simulated["network"] < simulated["paper"] / 8


def test_the_summary_counts_what_was_done():
    rows = [
        {"done": True, "fell": False, "seconds": 4.0, "plan_ms": 10.0},
        {"done": True, "fell": False, "seconds": 6.0, "plan_ms": 30.0},
        {"done": False, "fell": True, "seconds": 1.0, "plan_ms": 20.0},
    ]
    text = summary(rows)
    assert "2 of 3 done" in text and "1 fell" in text and "5.0 ± 1.0 s" in text and "20 ms" in text


def test_the_same_seed_does_the_same():
    first, again = (
        evaluate("chair", "small", test="around", tries=1, directions=(45,), limit=1) for _ in "ab"
    )
    assert first[0]["left"] == again[0]["left"]
