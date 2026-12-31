import json

import numpy as np

from mover import Value
from mover.train import pick_moments, train


def test_makes_a_network_that_the_planner_can_read(tmp_path):
    out = tmp_path / "chair.bin"
    log = train("chair", out=out, games=2, rounds=3, steps=20, practice=0)
    situation = np.zeros(15)
    situation[0], situation[3] = -1, 0.75
    assert np.isfinite(Value(str(out)).seconds_left(situation, (1.5, 0)))
    assert [row["what"] for row in log] == ["play", "learn"]
    assert log[0]["robot_seconds"] == 2 * 3 * 8 * 1.5
    assert json.loads(out.with_suffix(".json").read_text()) == log


def test_practice_begins_where_the_planner_gets_into_trouble():
    # Three jobs of 10 s. In the second one the robot falls after 4 s, and nobody knows why.
    ends = {0: False, 1: True, 2: False}
    states = {
        i: np.full((500 if i != 1 else 200, 4), i)
        + np.arange(500 if i != 1 else 200)[:, None] / 1e3
        for i in ends
    }
    picked = pick_moments(states, ends, count=400, rng=np.random.default_rng(0))
    assert len(picked) == 400
    job = np.array([i for i, _ in picked])
    moment = np.array([round(1e3 * (state[0] - i)) for i, state in picked])
    assert (job == 1).mean() > 0.5
    assert ((job == 1) & (moment >= 100)).mean() > 0.45  # in the last 2 s before the fall
    assert set(job) == {0, 1, 2}


def test_the_same_seed_makes_the_same_network(tmp_path):
    files = [tmp_path / name for name in ("a.bin", "b.bin", "c.bin")]
    for file, seed in zip(files, (0, 0, 1), strict=True):
        train("box", out=file, games=2, rounds=2, steps=10, seed=seed, practice=1, jobs=2, limit=1)
    assert files[0].read_bytes() == files[1].read_bytes() != files[2].read_bytes()
