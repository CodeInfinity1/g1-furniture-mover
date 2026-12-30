import numpy as np
import pytest

from mover.learn import NEVER, Tried, examples, fit, waiting


def slide(seconds=3.0, step=0.1, speed=0.5):
    """An object that slides along +x for a while and then stands still for one second."""
    times = np.arange(0, seconds + 1 + 1e-9, step)
    many = np.zeros((len(times), 15))
    many[:, 0] = -1
    many[:, 3] = 0.75
    many[:, 9] = speed * np.minimum(times, seconds)
    many[times < seconds - 1e-9, 12] = speed
    return many


def attempt(goal, outcome="time up"):
    many = slide()
    return Tried(
        situations=many, goal=goal, step=0.1, seconds=0.1 * (len(many) - 1), outcome=outcome
    )


def test_waiting_longer_costs_more_but_less_and_less():
    costs = waiting(np.array([0, 5, 10, 1000]))
    assert costs == pytest.approx([0, 4.42, 7.87, 20], abs=0.01)


def test_a_success_teaches_how_long_it_took():
    seen, cost = examples(
        [attempt((1.6, 0), "done")], None, hindsight=0, rng=np.random.default_rng(0)
    )
    assert len(seen) == 41
    assert cost[0] == pytest.approx(waiting(4.0))
    assert cost[-1] == pytest.approx(0)


def test_a_fall_is_worse_than_never_getting_there():
    _, cost = examples([attempt((9, 0), "fell")], None, hindsight=0, rng=np.random.default_rng(0))
    assert cost[-1] > NEVER
    assert cost[0] < cost[-1]  # it was still far away then


def test_without_an_answer_yet_running_out_of_time_means_never():
    _, cost = examples([attempt((9, 0))], None, hindsight=0, rng=np.random.default_rng(0))
    assert cost == pytest.approx(NEVER)


def test_running_out_of_time_asks_the_network_about_the_rest():
    _, cost = examples(
        [attempt((9, 0))], lambda seen: np.full(len(seen), 5.0), 0, rng=np.random.default_rng(0)
    )
    assert cost[-1] == pytest.approx(5)
    assert cost[0] == pytest.approx(waiting(4.0) + np.exp(-4.0 / 20) * 5)


def test_hindsight_pretends_that_the_object_was_meant_to_end_up_there():
    # the real goal was never reached, but the object did slide 1.5 m
    many, cost = examples([attempt((-5, 3))], None, hindsight=50, rng=np.random.default_rng(0))
    lucky = cost < NEVER - 1e-6
    assert lucky.sum() > 100
    left_to_go = 2 * many[lucky, 4]
    assert left_to_go.min() >= 0
    # Never closer than it is: the object needs time for the way that is left, minus the tolerance.
    # Seconds, back from the cost:
    seconds = -20 * np.log(1 - cost[lucky] / 20)
    assert np.all(seconds >= (left_to_go - 0.3 * np.sqrt(2)) / 0.5 - 0.11)


def test_fit_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    seen = rng.normal(0, 1, (4000, 16)).astype(np.float32)
    cost = 10 + 3 * seen[:, 4]
    network = fit(seen, cost, steps=600, seed=0)
    assert np.abs(network.predict(seen) - cost).mean() < 0.3


def test_fit_leans_towards_the_better_outcome():
    # the same situation ended well half of the time
    seen = np.zeros((2000, 16), np.float32)
    cost = np.tile([4.0, 12.0], 1000)
    assert fit(seen, cost, steps=300, seed=0).predict(seen[:1])[0] < 7
