import numpy as np
import pytest
import torch

from mover.features import features
from mover.learn import FELL, NEVER, STEP, Memory, fit, waiting


def slides(games=30, rounds=20, metres=0.5, seed=0):
    """A toy world. In every round, each of the eight robots slides the object half a metre into
    another direction and stops, all in one second."""
    rng = np.random.default_rng(seed)
    way = np.arange(8) * np.pi / 4
    directions = np.stack([np.cos(way), np.sin(way)], axis=1)
    steps = metres * directions[:, None] * np.linspace(0, 1, 11)[:, None]
    many = np.zeros((games, rounds, 8, 11, 15))
    for game in many:
        start = np.zeros(2)
        for now in game:
            now[..., 9:11] = start + steps
            start = now[rng.integers(8), -1, 9:11]
    many[..., :2] = many[..., 9:11] - [1, 0]
    many[..., 3] = 0.75
    many[..., 1:-1, 12] = metres  # its speed, except at the beginning and at the end
    return many


def ask(network, situation, goal):
    return network.predict(features(situation[None], [goal], 4, 0.0))[0]


def cost_of(seconds):
    return float(waiting(torch.tensor(float(seconds))))


def learn(games, steps=1500):
    memory = Memory(symmetry=4, axis=0.0)
    memory.add(games)
    return fit(memory, steps=steps, batch=256, seed=0)


def test_waiting_longer_costs_more_but_less_and_less():
    costs = waiting(torch.tensor([0, 5, 10, 1000]))
    assert costs.numpy() == pytest.approx([0, 4.42, 7.87, 20], abs=0.01)


def test_finds_out_how_long_it_takes_by_joining_the_best_moves():
    # Nobody slid it to one place on purpose. They all went around at random.
    network, begin = learn(slides()), slides(1)[0, 0, 0, 0]
    assert ask(network, begin, (0, 1.0)) == pytest.approx(cost_of(2), abs=0.5)
    assert ask(network, begin, (-2.0, 0)) == pytest.approx(cost_of(4), abs=0.7)


def test_does_not_hope_for_what_nobody_can_do():
    network, begin = learn(slides(metres=0)), slides(1)[0, 0, 0, 0]
    assert ask(network, begin, (0.4, 0)) == pytest.approx(NEVER, abs=1)
    assert ask(network, begin, (2.0, 0)) == pytest.approx(NEVER, abs=1)


def test_a_fall_is_worse_than_never_getting_there():
    games = slides()
    games[..., 1:, 3] = 0.5  # whatever they do, they fall
    network = learn(games)
    in_a_second = cost_of(1) + np.exp(-1 / 20) * FELL
    assert ask(network, games[0, 0, 0, 0], (1.5, 0)) == pytest.approx(in_a_second, abs=1)
    assert FELL > NEVER + 5


def test_hindsight_only_looks_at_what_came_later_in_the_same_game():
    memory = Memory(symmetry=4, axis=0.0)
    for far in (10, -10):
        games = slides(games=1, rounds=3)
        games[..., 9:11] += far
        memory.add(games)
    torch.manual_seed(0)
    goals = memory.places_it_got_to(torch.tensor([0] * 50 + [2] * 50 + [3] * 50))
    assert (goals[:100] > 5).all() and (goals[100:] < -5).all()
    last_round = memory.futures[2, :, :, 9:11]
    for goal in goals[50:100]:
        assert ((last_round - goal).abs() <= 0.3).all(dim=-1).any()


def test_the_same_seed_learns_the_same():
    games = slides(games=2)
    seen = features(games[0, :, 0, 0], np.tile([2.0, 0], (20, 1)), 4, 0.0)
    first, again = (learn(games, steps=50).predict(seen) for _ in range(2))
    np.testing.assert_array_equal(first, again)


def test_a_round_is_as_long_as_it_says():
    assert (slides(1).shape[3] - 1) * STEP == pytest.approx(1)
