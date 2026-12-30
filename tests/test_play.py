import numpy as np
import pytest

from mover import Simulation, play
from mover.starts import anywhere


def starts(scene, count):
    return [anywhere(scene, np.random.default_rng(seed))[0].qpos for seed in range(count)]


@pytest.mark.parametrize("scene", ["box", "chair", "table"])
def test_robots_play_with_the_object(scene):
    tries = play(scene, starts(scene, 16), seconds=15, seed=1)
    assert len(tries) == 16
    upright = [t for t in tries if t.shape == (151, 15)]  # every 0.1 s, and the start
    assert len(upright) >= 14  # hardly anybody falls
    pushed = [np.linalg.norm(t[-1, 9:11] - t[0, 9:11]) > 0.3 for t in upright]
    assert np.mean(pushed) > 0.5
    away = [np.linalg.norm(t[:, :2] - t[:, 9:11], axis=1).max() for t in upright]
    assert max(away) < 4  # nobody walks off


def test_a_fall_ends_the_game():
    qpos = Simulation("box").qpos
    qpos[4] = 0.9  # lying on its side, more or less
    (tried,) = play("box", [qpos], seconds=5, seed=0)
    assert len(tried) < 20


def test_playing_can_be_repeated():
    first, again = (play("box", starts("box", 3), seconds=2, seed=7) for _ in range(2))
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
