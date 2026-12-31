import numpy as np
import pytest

from conftest import turned
from mover import Simulation


@pytest.mark.parametrize("scene", ["box", "chair", "table", "door"])
def test_starts_with_a_standing_robot(scene):
    sim = Simulation(scene)
    sim.walk([0, 0, 0], 1.0)
    assert sim.time == pytest.approx(1.0)
    assert sim.qpos[2] > 0.7


@pytest.mark.parametrize("scene", ["box", "chair", "table"])
def test_the_planning_copy_predicts_the_world(scene):
    # One second ahead, pushing the object. The planner looks about this far.
    world, copy = Simulation(scene), Simulation(scene, planning=True)
    world.walk([0.6, 0, 0], 2.0)
    copy.set_state(world.qpos, world.qvel, world.last_action)
    start = world.qpos
    for sim in (world, copy):
        sim.walk([0.6, 0, 0.2], 1.0)
    assert np.linalg.norm(world.qpos[36:38] - start[36:38]) > 0.2, "nothing was pushed"
    assert copy.qpos[:2] == pytest.approx(world.qpos[:2], abs=0.08)
    assert copy.qpos[36:38] == pytest.approx(world.qpos[36:38], abs=0.12)


def test_the_planning_copy_is_much_cheaper():
    world, copy = Simulation("box"), Simulation("box", planning=True)
    assert copy.step == 2 * world.step
    assert copy.shapes == world.shapes - 10  # five of the seven capsules under each foot


def test_a_state_can_be_put_back():
    sim = Simulation("box")
    sim.walk([0.5, 0, 0.3], 1.5)
    saved = sim.qpos, sim.qvel, sim.last_action
    sim.walk([0.5, 0, 0.3], 0.5)
    first = sim.qpos
    sim.set_state(*saved)
    sim.walk([0.5, 0, 0.3], 0.5)
    assert sim.qpos == pytest.approx(first, abs=1e-4)


def test_an_unknown_scene_is_named():
    with pytest.raises(RuntimeError, match="sofa"):
        Simulation("sofa")


def test_turned_is_a_rotation_about_the_vertical():
    assert turned(90) == pytest.approx([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])


def pushed(**surprise):
    sim = Simulation("box", **surprise)
    sim.walk([0.6, 0, 0], 4.0)
    return sim.qpos[36] + 1


def test_the_object_can_be_different_from_what_the_planner_thinks():
    normal = pushed()
    assert pushed(weight=2.5) < normal - 0.1
    assert pushed(grip=1.8) < normal - 0.1
    assert pushed() == normal  # the others still have the usual one


def test_nothing_weighs_less_than_nothing():
    with pytest.raises(ValueError, match="more than nothing"):
        Simulation("box", weight=0)


def test_can_go_on_from_where_another_one_is():
    world, copy = Simulation("box"), Simulation("box", planning=True)
    world.walk([0.5, 0, 0], 1.0)
    copy.follow(world)
    assert copy.time == world.time
    np.testing.assert_array_equal(copy.qpos, world.qpos)
    np.testing.assert_array_equal(copy.last_action, world.last_action)


def test_a_state_is_everything_that_counts_for_what_happens_next():
    sim = Simulation("chair")
    sim.walk([0.5, 0.1, 0.2], 1.0)
    np.testing.assert_array_equal(sim.state, [*sim.qpos, *sim.qvel, *sim.last_action])
