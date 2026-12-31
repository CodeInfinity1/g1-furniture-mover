import numpy as np
import pytest
import torch

from conftest import turned
from mover import Simulation, Task, Value, situation
from mover.features import FEATURES, features, mirrored
from mover.weights import save_weights


def random_situations(count, seed=0):
    rng = np.random.default_rng(seed)
    many = rng.normal(0, 1, (count, 15))
    many[:, 3] = 0.75
    return many, rng.uniform(-2, 2, (count, 2))


def save_value(path, symmetry=1, axis=0.0, seed=0):
    """A value network with random weights."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(FEATURES, 32), torch.nn.ELU(), torch.nn.Linear(32, 1))
    matrices = {f"net.{name}": value.detach().numpy() for name, value in net.named_parameters()}
    save_weights(path, matrices | {"symmetry": [symmetry], "axis": [axis]})
    return net


@pytest.mark.parametrize("symmetry, axis", [(1, np.pi / 2), (2, 0.0), (4, 0.0)])
def test_cpp_and_pytorch_agree(tmp_path, symmetry, axis):
    net = save_value(tmp_path / "value.bin", symmetry, axis)
    value = Value(str(tmp_path / "value.bin"))
    many, goals = random_situations(50)
    with torch.no_grad():
        wanted = net(features(many, goals, symmetry, axis)).squeeze(1).numpy()
    got = [value.cost(list(s), tuple(g)) for s, g in zip(many, goals, strict=True)]
    np.testing.assert_allclose(got, wanted, atol=2e-5)


@pytest.mark.parametrize(
    "cost, seconds", [(0, 0), (4.424, 5), (12.642, 20), (20, np.inf), (25, np.inf)]
)
def test_a_cost_stands_for_seconds(tmp_path, cost, seconds):
    nothing = {"net.0.weight": np.zeros((1, FEATURES)), "net.0.bias": np.array([cost])}
    save_weights(tmp_path / "value.bin", nothing | {"symmetry": [1], "axis": [0.0]})
    value = Value(str(tmp_path / "value.bin"))
    assert value.seconds_left(np.ones(15), (1, 0)) == pytest.approx(seconds, abs=0.01)


def test_a_situation_is_read_off_the_simulator():
    sim = Simulation("chair")
    qpos, qvel = sim.qpos, sim.qvel
    qpos[:2], qpos[3:7] = [-1.5, 0.4], turned(30)
    qpos[36:38], qpos[39:43] = [0.7, -0.2], turned(-100)
    qvel[:2], qvel[5] = [0.3, -0.1], 0.6
    qvel[35:37], qvel[40] = [0.2, 0.05], -0.3
    sim.set_state(qpos, qvel)
    now = situation(sim)
    assert now[:3] == pytest.approx([-1.5, 0.4, np.radians(30)])
    assert now[3:7] == pytest.approx([qpos[2], 0.3, -0.1, 0.6])
    assert now[7:9] == pytest.approx([0, 0], abs=1e-9)  # it stands upright
    assert now[9:] == pytest.approx([0.7, -0.2, np.radians(-100), 0.2, 0.05, -0.3])


def test_leaning_is_seen_from_the_robot():
    sim = Simulation("box")
    qpos = sim.qpos
    for facing in (0, 130):
        half = np.radians(10) / 2
        w, _, _, z = turned(facing)
        qpos[3:7] = [w * np.cos(half), -z * np.sin(half), w * np.sin(half), z * np.cos(half)]
        sim.set_state(qpos, sim.qvel)
        lean = situation(sim)[7:9]
        assert lean == pytest.approx([np.sin(np.radians(10)), 0], abs=1e-6)  # forward by 10 degrees


def test_features_do_not_depend_on_where_the_world_begins():
    many, goals = random_situations(20)
    angle, shift = 1.1, np.array([3.0, -2.0])
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    moved = many.copy()
    for places in ([0, 1], [9, 10]):
        moved[:, places] = many[:, places] @ turn.T + shift
    for speeds in ([4, 5], [12, 13]):
        moved[:, speeds] = many[:, speeds] @ turn.T
    moved[:, [2, 11]] += angle
    np.testing.assert_allclose(
        features(moved, goals @ turn.T + shift, 1, 0.3), features(many, goals, 1, 0.3), atol=1e-5
    )


@pytest.mark.parametrize("symmetry", [2, 4])
def test_an_object_that_looks_the_same_is_the_same(symmetry):
    many, goals = random_situations(20)
    turned_object = many.copy()
    turned_object[:, 11] += 2 * np.pi / symmetry
    np.testing.assert_allclose(
        features(turned_object, goals, symmetry, 0), features(many, goals, symmetry, 0), atol=1e-5
    )


def test_mirrored_features_are_those_of_the_mirrored_scene():
    many, goals = random_situations(20)
    flip = many.copy()
    flip[:, [1, 2, 5, 6, 8, 10, 13, 14]] *= -1
    axis = np.pi / 2
    flip[:, 11] = -(many[:, 11] + axis) - axis  # the object's axis is mirrored
    np.testing.assert_allclose(
        features(flip, goals * [1, -1], 1, axis),
        mirrored(features(many, goals, 1, axis)),
        atol=1e-5,
    )


def test_the_task_knows_which_objects_look_the_same_when_turned():
    assert [Task(scene).symmetry for scene in ("box", "table", "chair")] == [4, 2, 1]
