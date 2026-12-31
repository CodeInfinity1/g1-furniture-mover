"""Makes the value network of an object: python -m mover.train box

First robots play with the object, then the network learns from what they did. On two processor
cores, that takes about six minutes and three minutes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mover import HOME, Task, play
from mover.learn import Memory, fit
from mover.starts import anywhere

AHEAD = 1.5  # seconds that a round lasts


def train(scene, out, games=600, rounds=20, steps=12000, seed=0):
    rng = np.random.default_rng(seed)
    starts = [anywhere(scene, rng)[0].state for _ in range(games)]
    task = Task(scene)
    memory = Memory(task.symmetry, task.axis)
    begin = time.perf_counter()
    memory.add(play(scene, starts, rounds=rounds, ahead=AHEAD, seed=int(rng.integers(2**30))))
    played = time.perf_counter()
    network = fit(memory, steps=steps, seed=seed)
    learned = time.perf_counter()
    network.save(out, task.symmetry, task.axis)
    log = {
        "scene": scene,
        "games": games,
        "moments": len(memory),
        "played_seconds": games * rounds * 8 * AHEAD,
        "steps": steps,
        "seed": seed,
        "minutes_of_playing": round((played - begin) / 60, 1),
        "minutes_of_learning": round((learned - played) / 60, 1),
    }
    Path(out).with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["box", "chair", "table"])
    parser.add_argument("--out", type=Path, help="models/<scene>.bin")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    options.out = options.out or HOME / "models" / f"{options.scene}.bin"
    options.out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(train(**vars(options))))
