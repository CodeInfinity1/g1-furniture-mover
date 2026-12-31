import csv

import numpy as np
import pytest

from mover.figures import draw_directions, draw_map, draw_simulation, read, share_done


@pytest.fixture
def results(tmp_path):
    """Two planners: one gets the box to a goal straight ahead, the other one anywhere."""
    rows = [
        {
            "scene": "box", "planner": planner, "direction": direction, "seed": 0,
            "simulated": simulated, "done": planner == "network" or direction == 0,
        }
        for planner, simulated in (("network", 96.0), ("small", 96.0), ("paper_fast", 1600.0))
        for direction in range(0, 360, 45)
    ]  # fmt: skip
    with open(tmp_path / "results.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path / "results.csv"


def test_the_right_rows_are_counted(results):
    assert share_done(read(results, planner="network")) == 1
    assert share_done(read(results, planner="small")) == 1 / 8
    assert share_done(read(results, planner="small", direction=0)) == 1
    assert np.isnan(share_done(read(results, planner="straight")))


def test_the_figures_can_be_drawn(results, tmp_path):
    draw_directions(tmp_path / "directions.png", results, ["box"], {"small": "a", "network": "b"})
    draw_simulation(tmp_path / "simulation.png", results, results)
    for name in ("directions.png", "simulation.png"):
        assert (tmp_path / name).stat().st_size > 5000


def test_the_map_knows_that_the_robot_has_to_walk_around_the_box(tmp_path):
    seconds = draw_map(tmp_path / "map.png", reach=1.5, step=0.5)  # the goal is on the right
    behind, in_the_way = seconds[3, 0], seconds[3, -1]
    assert behind < 6 and in_the_way > behind + 4
    assert np.isnan(seconds[3, 3])  # inside of the box
