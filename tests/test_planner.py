import numpy as np
import pytest

from mover import Planner, Simulation, Task, Value
from mover.features import FEATURES
from mover.weights import save_weights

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


def simple_value(path, weights, bias=10.0):
    """A value network with one linear layer: features by number, and how much each one costs."""
    row = np.zeros((1, FEATURES))
    for feature, weight in weights.items():
        row[0, feature] = weight
    save_weights(path, {"net.0.weight": row, "net.0.bias": [bias], "symmetry": [4], "axis": [0]})
    return Value(str(path))


@pytest.mark.parametrize("feature, number", [(7, 0), (8, 1), (9, 2)])  # forward, left, turning left
@pytest.mark.parametrize("direction", [-1, 1])
def test_goes_where_the_value_network_wants_it(tmp_path, feature, number, direction):
    sim, task = Simulation("box"), Task("box")
    task.goal = (5, 0)
    planner = Planner(task, **SMALL)
    planner.use(simple_value(tmp_path / "value.bin", {feature: -3 * direction}))
    for _ in range(10):
        planner.plan(sim)
        sim.walk(planner.command(sim.time), 0.1)
    low, high = task.knobs[number]
    assert planner.command(sim.time)[number] * direction > 0.3 * min(-low, high)


def test_with_a_value_network_the_score_is_time(tmp_path):
    sim, task = Simulation("box"), Task("box")
    planner = Planner(task, **SMALL)
    planner.use(simple_value(tmp_path / "value.bin", {}, bias=12.0))
    task.goal = (5, 0)
    planner.plan(sim)
    # one second has passed, and the rest counts a little less
    assert planner.scores[0] == pytest.approx(20 * (1 - np.exp(-1 / 20)) + 12 * np.exp(-1 / 20))
    task.goal = (-1, 0)  # where the box already is
    planner.plan(sim)
    assert planner.scores[0] == pytest.approx(0, abs=0.02)


def test_with_a_value_network_falling_is_worse_than_never_getting_there(tmp_path):
    sim, task = Simulation("box"), Task("box")
    qvel = sim.qvel
    qvel[3] = 15
    sim.set_state(sim.qpos, qvel)
    planner = Planner(task, **SMALL)
    planner.use(simple_value(tmp_path / "value.bin", {}, bias=0.0))
    task.goal = (5, 0)
    planner.plan(sim)
    assert min(planner.scores) > 20
