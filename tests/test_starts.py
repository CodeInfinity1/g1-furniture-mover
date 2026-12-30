import numpy as np
import pytest

from conftest import turned
from mover import Simulation, situation
from mover.starts import anywhere, around, like_the_paper


def test_touching_is_noticed():
    sim = Simulation("box")
    assert not sim.touching
    qpos = sim.qpos
    qpos[0] = -1.55  # the box begins at -1.5
    sim.set_state(qpos, sim.qvel)
    assert sim.touching


@pytest.mark.parametrize("scene", ["box", "chair", "table", "door"])
def test_like_the_paper_is_almost_its_start(scene):
    usual = Simulation(scene).qpos
    sims = [like_the_paper(scene, np.random.default_rng(seed)) for seed in range(5)]
    for sim, task in sims:
        assert np.abs(sim.qpos - usual)[:3].max() <= 0.05
        assert task.goal == ((2, 0) if scene == "door" else (0, 0))
    assert not np.array_equal(sims[0][0].qpos, sims[1][0].qpos)


@pytest.mark.parametrize("scene", ["box", "chair", "table"])
@pytest.mark.parametrize("easy", [False, True])
def test_anywhere_really_means_anywhere(scene, easy):
    bearings, distances = [], []
    for seed in range(60):
        sim, task = anywhere(scene, np.random.default_rng(seed), easy)
        assert not sim.touching
        assert not task.done(sim)
        now = situation(sim)
        ways = np.array([now[:2] - now[9:11], np.subtract(task.goal, now[9:11])])
        angle = np.diff(np.arctan2(ways[:, 1], ways[:, 0]))[0]
        bearings.append(np.degrees(angle) % 360)
        distances.append(np.linalg.norm(ways[1]))
    if easy:  # the object is between the robot and the goal
        assert np.abs(np.array(bearings) - 180).max() < 36
    else:  # the robot starts on every side of the object, seen from the goal
        assert len(np.unique(np.array(bearings) // 45)) == 8
    assert 0.3 < min(distances) and max(distances) < 2.6


@pytest.mark.parametrize("degrees, goal", [(0, (0.5, 0)), (90, (-1, 1.5)), (180, (-2.5, 0))])
def test_around_puts_the_goal_in_a_direction_seen_from_the_robot(degrees, goal):
    sim, task = around("box", degrees, 1.5, np.random.default_rng(0))
    assert task.goal == pytest.approx(goal)
    assert situation(sim)[9:11] == pytest.approx([-1, 0])
    assert abs(situation(sim)[0] + 2) < 0.2


def test_turned_objects_stand_upright():
    sim, _ = anywhere("table", np.random.default_rng(3))
    assert sim.qpos[39:43] == pytest.approx(turned(np.degrees(situation(sim)[11])))
