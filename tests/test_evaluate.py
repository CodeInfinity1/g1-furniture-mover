import csv

import pytest

from mover.evaluate import PLANNERS, evaluate, jobs_for, summary


def test_every_direction_gets_its_tries():
    jobs = jobs_for("box", "network", tries=2)
    assert len(jobs) == 16 and {job.direction for job in jobs} == set(range(0, 360, 45))
    assert [job.direction for job in jobs_for("box", "paper", test="paper", tries=2)] == [
        None,
        None,
    ]


def test_walking_straight_ahead_gets_the_box_to_a_goal_ahead_but_not_beside():
    rows = evaluate(jobs_for("box", "straight", tries=1, directions=(0, 90), limit=12))
    assert [row["direction"] for row in rows] == [0, 90]
    assert not rows[1]["done"]
    assert rows[1]["seconds"] == pytest.approx(12)
    assert rows[1]["left"] > 1  # metres to the goal


def test_every_planner_can_be_evaluated(tmp_path):
    out = tmp_path / "results.csv"
    for planner in PLANNERS:
        evaluate(jobs_for("box", planner, test="paper", tries=1, limit=0.4), out=out)
    with open(out) as file:
        rows = list(csv.DictReader(file))
    assert [row["planner"] for row in rows] == list(PLANNERS)
    assert {row["scene"] for row in rows} == {"box"} and rows[0]["direction"] == ""
    # how many robot seconds it simulates to plan one second
    simulated = {row["planner"]: float(row["simulated"]) for row in rows}
    assert simulated["straight"] == 0
    assert simulated["paper"] == pytest.approx(32 * 2.5 * 20)
    assert simulated["network"] < simulated["paper"] / 8


def test_the_amount_of_simulation_can_be_changed():
    (row,) = evaluate(
        jobs_for("box", "small", test="paper", tries=1, limit=0.2, samples=4, horizon=0.4)
    )
    assert (row["samples"], row["horizon"], row["simulated"]) == (4, 0.4, pytest.approx(16))


def test_in_real_time_it_tells_how_late_the_world_was():
    (row,) = evaluate(jobs_for("box", "small", test="paper", tries=1, limit=0.5, live=True))
    assert row["behind_ms"] >= 0 and row["seconds"] == pytest.approx(0.5)


def test_the_summary_counts_what_was_done():
    rows = [
        {"done": True, "fell": False, "seconds": 4.0, "plan_ms": 10.0},
        {"done": True, "fell": False, "seconds": 6.0, "plan_ms": 30.0},
        {"done": False, "fell": True, "seconds": 1.0, "plan_ms": 20.0},
    ]
    text = summary(rows)
    assert "2 of 3 done" in text and "1 fell" in text and "5.0 ± 1.0 s" in text and "20 ms" in text


def test_the_same_seed_does_the_same():
    jobs = jobs_for("chair", "small", tries=1, directions=(45,), limit=1)
    (first,), (again,) = evaluate(jobs), evaluate(jobs)
    assert first["left"] == again["left"]
