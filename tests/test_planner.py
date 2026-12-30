import numpy as np
import pytest

from mover import Planner, Simulation, Task

SMALL = {"samples": 16, "horizon": 1.0}


def follow(sim, planner, task, seconds, every=0.1):
    """Plan, walk a bit, plan again. Returns when the task was done, or None."""
    while sim.time < seconds:
        planner.plan(sim)
        for _ in range(round(every / 0.02)):
            sim.walk(planner.command(sim.time), 0.02)
            if task.done(sim):
                return sim.time
    return None


@pytest.mark.parametrize("scene", ["box", "table"])
def test_the_plan_does_not_depend_on_the_number_of_threads(scene):
    plans = []
    for threads in (1, 2, 3):
        sim, task = Simulation(scene), Task(scene)
        planner = Planner(task, **SMALL, threads=threads, seed=5)
        for _ in range(3):
            planner.plan(sim)
            sim.walk(planner.command(sim.time), 0.1)
        plans.append([planner.command(sim.time + dt) for dt in (0, 0.4, 0.8)])
    np.testing.assert_array_equal(plans[0], plans[1])
    np.testing.assert_array_equal(plans[0], plans[2])


def test_every_command_stays_inside_the_limits():
    sim, task = Simulation("door"), Task("door")
    task.set_speed_limits(-0.1, 0.3, 0.2, 0.1)
    planner = Planner(task, **SMALL)
    for _ in range(5):
        planner.plan(sim)
        for dt in np.linspace(0, 1, 7):
            for value, (low, high) in zip(planner.command(sim.time + dt), task.knobs, strict=True):
                assert low <= value <= high
        sim.walk(planner.command(sim.time), 0.1)


def test_planning_again_and_again_beats_standing_still():
    sim, task = Simulation("box"), Task("box")
    planner = Planner(task, **SMALL)
    planner.plan(sim)
    assert len(planner.scores) == 16
    standing_still = planner.scores[0]  # the first future is always the plan so far
    for _ in range(10):
        planner.plan(sim)
    assert planner.scores[0] < standing_still


def test_a_future_in_which_the_robot_falls_is_expensive():
    sim, task = Simulation("box"), Task("box")
    qpos, qvel = sim.qpos, sim.qvel
    qvel[3] = 15  # tumbling, and nothing can save it
    sim.set_state(qpos, qvel)
    planner = Planner(task, **SMALL)
    planner.plan(sim)
    assert min(planner.scores) > 2000


@pytest.mark.parametrize("scene", ["box", "chair"])
def test_pushes_the_object_straight_ahead(scene):
    sim, task = Simulation(scene), Task(scene)
    done = follow(sim, Planner(task, **SMALL), task, seconds=20)
    assert done is not None


def test_forgets_its_plan_when_asked():
    sim, task = Simulation("box"), Task("box")
    planner = Planner(task, **SMALL)
    planner.plan(sim)
    assert np.abs(planner.command(0)).max() > 0
    planner.reset()
    assert np.abs(planner.command(0)).max() == 0
