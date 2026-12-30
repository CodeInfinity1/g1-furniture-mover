import time

import numpy as np
import pytest

from mover import Planner, Simulation, Task, run, run_live, situation
from mover.evaluate import make_planner
from mover.starts import like_the_paper


def small_planner(task, **more):
    return Planner(task, samples=16, horizon=1.0, **more)


def test_ends_when_the_job_is_done():
    sim, task = Simulation("box"), Task("box")
    episode = run(sim, task, small_planner(task), limit=20)
    assert episode.done and not episode.fell
    assert task.done(sim)
    assert episode.time == pytest.approx(sim.time)
    assert len(episode.planning) == pytest.approx(episode.time / 0.05, abs=1)
    assert all(seconds > 0 for seconds in episode.planning)


def test_ends_when_the_time_is_up():
    sim, task = Simulation("box"), Task("box")
    task.goal = (50, 0)
    episode = run(sim, task, small_planner(task), limit=0.5)
    assert not episode.done and not episode.fell
    assert episode.time == pytest.approx(0.5)


def test_ends_when_the_robot_falls():
    sim, task = Simulation("box"), Task("box")
    qvel = sim.qvel
    qvel[3] = 15
    sim.set_state(sim.qpos, qvel)
    episode = run(sim, task, small_planner(task), limit=5)
    assert episode.fell and not episode.done
    assert episode.time < 2


@pytest.mark.parametrize("limit", [0.5, 0.51])
def test_can_be_recorded(limit):
    sim, task = Simulation("box"), Task("box")
    task.goal = (50, 0)
    start = sim.qpos
    episode = run(sim, task, small_planner(task), limit=limit, record=True)
    assert episode.states.shape == (26, len(start))  # every 20 ms, and the start
    np.testing.assert_array_equal(episode.states[0], start)
    if limit == 0.5:
        np.testing.assert_array_equal(episode.states[-1], sim.qpos)


def test_keeps_what_a_value_network_can_learn_from():
    sim, task = Simulation("table"), Task("table")
    task.goal = (50, 0)
    first = situation(sim)
    episode = run(sim, task, small_planner(task), limit=0.5, plan_every=0.1)
    assert episode.situations.shape == (6, 15)  # at every plan, and at the end
    np.testing.assert_array_equal(episode.situations[0], first)
    np.testing.assert_array_equal(episode.situations[-1], situation(sim))


def test_in_real_time_the_world_does_not_wait_for_the_planner():
    sim, task = like_the_paper("box", np.random.default_rng(0))
    planner, _ = make_planner("network", task)
    begin = time.perf_counter()
    episode = run_live(sim, task, planner, limit=1.5, plan_every=0.1, record=True)
    took = time.perf_counter() - begin
    assert episode.time == pytest.approx(1.5)
    assert took >= 1.499
    assert 3 <= len(episode.planning) <= 16
    assert episode.behind >= 0
    assert len(episode.states) == 76
    assert np.linalg.norm(episode.states[-1, :2] - episode.states[0, :2]) > 0.2  # it walks


def test_in_real_time_it_stops_when_the_job_is_done():
    sim, task = like_the_paper("box", np.random.default_rng(0))
    task.goal = (-0.75, 0)  # already there
    begin = time.perf_counter()
    assert run_live(sim, task, Planner(task, samples=2, horizon=0.2), limit=20).done
    assert time.perf_counter() - begin < 2
