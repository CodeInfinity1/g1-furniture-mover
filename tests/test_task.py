import numpy as np
import pytest

from conftest import turned
from mover import Simulation, Task

PUSHING = ["box", "chair", "table"]
STAND = [0, 0, 0]


def place(scene, robot=(-1, 0), facing=0, object=(0, 0), tipped=0, speed=0.0):
    """A robot (x, y, degrees) and an object that may lean to its side by some degrees."""
    sim = Simulation(scene)
    qpos, qvel = sim.qpos, sim.qvel
    qpos[:2], qpos[3:7] = robot, turned(facing)
    qpos[36:38] = object
    qpos[40:43] = np.sin(np.radians(tipped) / 2) * np.array([1, 0, 0])
    qpos[39] = np.cos(np.radians(tipped) / 2)
    qvel[35] = speed
    sim.set_state(qpos, qvel)
    return sim


@pytest.mark.parametrize("scene", PUSHING)
def test_the_object_has_to_be_at_the_goal_and_slow(scene):
    task = Task(scene)
    task.goal = (2, 1)
    assert task.done(place(scene, object=(2.2, 0.8)))
    assert not task.done(place(scene, object=(2.2, 0.6)))
    assert not task.done(place(scene, object=(2.2, 0.8), speed=0.2))


def test_the_robot_has_to_walk_through_the_door():
    task, sim = Task("door"), Simulation("door")
    assert not task.done(sim)
    beyond = sim.qpos
    beyond[:2] = [1.9, 0.1]
    sim.set_state(beyond, sim.qvel)
    assert task.done(sim)


@pytest.mark.parametrize("scene", PUSHING)
def test_the_cost_does_not_depend_on_where_the_world_begins(scene):
    # In Sumo's code, "how far is the hand from the object" was measured from the world's origin.
    # Nobody noticed, because the goal was always there.
    task = Task(scene)
    task.goal = (0.5, 1.0)
    here = task.cost(place(scene, (-1, 0.2), 10, (0, 0)), STAND)
    # the same scene, turned left by 90 degrees and moved by (3, -2)
    task.goal = (3 - 1.0, -2 + 0.5)
    sim = place(scene, (3 - 0.2, -2 - 1), 100, (3, -2))
    qpos = sim.qpos
    qpos[39:43] = turned(90)
    sim.set_state(qpos, sim.qvel)
    assert task.cost(sim, STAND) == pytest.approx(here, rel=1e-6)


@pytest.mark.parametrize("scene", PUSHING)
def test_what_makes_a_moment_cheaper(scene):
    task = Task(scene)
    task.goal = (2, 0)
    usual = task.cost(place(scene), STAND)
    assert task.cost(place(scene, robot=(-0.8, 0), object=(0.2, 0)), STAND) < usual  # closer
    assert task.cost(place(scene, robot=(-2, 0)), STAND) > usual  # hands away from the object
    assert task.cost(place(scene), [0.5, 0, 0]) > usual  # effort
    if scene == "box":  # only this one asks the robot to face where the object has to go
        assert task.cost(place(scene, facing=60), STAND) > usual


@pytest.mark.parametrize("scene", PUSHING)
@pytest.mark.parametrize("degrees", [-20, 20])
def test_an_upright_object_is_cheaper_than_a_leaning_one(scene, degrees):
    # Sumo's code looks at the wrong axis of the box and of the table: there, leaning is cheaper.
    task = Task(scene)
    task.goal = (2, 0)
    far = (-3, 0)  # so that the hands do not matter
    assert task.cost(place(scene, far, tipped=degrees), STAND) > task.cost(place(scene, far), STAND)


@pytest.mark.parametrize("scene, count", [("box", 3), ("chair", 3), ("door", 7), ("table", 11)])
def test_which_numbers_the_planner_may_choose(scene, count):
    task = Task(scene)
    assert len(task.knobs) == count
    assert all(low < high for low, high in task.knobs)
    task.set_speed_limits(-0.25, 0.25, 0.25, 0.1)
    assert task.knobs[:3] == [(-0.25, 0.25), (-0.25, 0.25), (-0.1, 0.1)]


def test_the_arms_can_be_left_to_the_walking_policy():
    task = Task("table")
    assert len(task.knobs) == 11
    task.only_walk()
    assert len(task.knobs) == 3
    sim = Simulation("table")
    assert task.cost(sim, [0, 0, 0]) == pytest.approx(Task("table").cost(sim, [0, 0, 0]))
