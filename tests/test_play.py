import numpy as np
import pytest

from mover import Simulation, play, situation
from mover.starts import anywhere


def starts(scene, count):
    return [anywhere(scene, np.random.default_rng(seed))[0].state for seed in range(count)]


@pytest.mark.parametrize("scene", ["box", "chair", "table"])
def test_eight_robots_try_something_and_all_go_on_from_one_of_them(scene):
    games = play(scene, starts(scene, 4), rounds=6, ahead=1.5, seed=1)
    assert games.shape == (4, 6, 8, 16, 15)  # every 0.1 s, and the start
    begin, end = games[:, :, :, 0], games[:, :, :, -1]
    assert (begin == begin[:, :, :1]).all()
    assert (np.ptp(end[..., 0], axis=2) > 0.1).all()  # then every robot does something else
    for game in range(4):
        for later in range(1, 6):
            assert (end[game, later - 1] == begin[game, later, 0]).all(axis=1).any()


def test_they_push_the_object_around_and_stay_with_it():
    games = play("box", starts("box", 8), rounds=20, seed=1)
    begin = games[:, :, 0, 0]
    assert np.linalg.norm(begin[:, -1, 9:11] - begin[:, 0, 9:11], axis=1).mean() > 0.5
    assert np.linalg.norm(begin[..., :2] - begin[..., 9:11], axis=2).max() < 4
    assert (games[..., 3] > 0.6).mean() > 0.98  # hardly anybody falls


def test_who_falls_stays_there_and_the_others_go_on():
    sim = Simulation("box")
    qpos = sim.qpos
    qpos[4] = 0.35  # about to fall over; some moves might save it
    sim.set_state(qpos, sim.qvel)
    (game,) = play("box", [sim.state], rounds=4, seed=0)
    fell = game[..., 3] < 0.6
    assert fell.any()
    np.testing.assert_array_equal(fell, np.maximum.accumulate(fell, axis=2))
    assert not fell[:, :, 0].any()


def test_a_game_can_begin_in_the_middle_of_a_movement():
    sim = Simulation("box")
    sim.walk([0.6, 0, 0], 1.0)
    (game,) = play("box", [sim.state], rounds=1, seed=0)
    np.testing.assert_allclose(game[0, :, 0], np.tile(situation(sim), (8, 1)), atol=1e-12)
    assert game[0, 0, 0, 4] > 0.3  # it is walking
    with pytest.raises(ValueError, match="state"):
        play("box", [sim.state[:-1]], rounds=1)


def test_playing_can_be_repeated_with_any_number_of_threads():
    first, again = (play("box", starts("box", 3), rounds=2, seed=7, threads=t) for t in (1, 2))
    np.testing.assert_array_equal(first, again)
    assert (first != play("box", starts("box", 3), rounds=2, seed=8)).any()
