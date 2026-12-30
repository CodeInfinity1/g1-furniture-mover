import json

import numpy as np

from mover import Value
from mover.train import train


def test_makes_a_network_that_the_planner_can_read(tmp_path):
    out = tmp_path / "chair.bin"
    log = train("chair", out=out, games=2, rounds=3, steps=20)
    situation = np.zeros(15)
    situation[0], situation[3] = -1, 0.75
    assert np.isfinite(Value(str(out)).seconds_left(situation, (1.5, 0)))
    assert log["scene"] == "chair" and log["played_seconds"] == 2 * 3 * 8 * 1.5
    assert json.loads(out.with_suffix(".json").read_text()) == log


def test_the_same_seed_makes_the_same_network(tmp_path):
    files = [tmp_path / name for name in ("a.bin", "b.bin", "c.bin")]
    for file, seed in zip(files, (0, 0, 1), strict=True):
        train("box", out=file, games=2, rounds=2, steps=10, seed=seed)
    assert files[0].read_bytes() == files[1].read_bytes() != files[2].read_bytes()
