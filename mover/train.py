"""Makes the value network of an object: python -m mover.train box

First robots play with the object, and the network learns from what they did. Then the planner tries
some jobs with this network. The moments that it gets into are not like those of the first games. So
robots play again from there, especially from the moments before a fall, and the network goes on
learning. That is repeated three times. All of it takes about 20 minutes on two processor cores.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from mover import HOME, Task, play, run
from mover.evaluate import make_planner
from mover.learn import Memory, fit
from mover.starts import anywhere

AHEAD = 1.5  # seconds that a round of a game lasts
STATES_PER_SECOND = 50


def try_jobs(scene, value, jobs, limit, rng):
    """Returns the states of every job, its goal and how it ended."""
    tried = []
    for _ in range(jobs):
        sim, task = anywhere(scene, rng)
        planner, plan_every = make_planner("network", task, value, threads=0, seed=len(tried))
        episode = run(sim, task, planner, limit=limit, plan_every=plan_every, record=True)
        tried.append((episode.states, task.goal, episode))
    return tried


def pick_moments(states, fell, count, rng):
    """Returns pairs of a job and one of its states. If robots fell, half of the moments are from
    the last two seconds before that."""
    falls = [job for job in range(len(states)) if fell[job] and len(states[job]) > 10]
    lengths = np.array([len(states[job]) for job in range(len(states))])
    picked = []
    for i in range(count):
        if falls and i % 2:
            job = falls[rng.integers(len(falls))]
            end = lengths[job] - 5  # after that, nothing helps
            moment = rng.integers(max(0, end - 2 * STATES_PER_SECOND), end)
        else:
            job = rng.choice(len(lengths), p=lengths / lengths.sum())
            moment = rng.integers(lengths[job])
        picked.append((job, states[job][moment]))
    return picked


def train(
    scene, out, games=600, rounds=20, steps=12000, practice=3, jobs=60, limit=15.0, seed=0,
    report=lambda row: None,
):  # fmt: skip
    rng = np.random.default_rng(seed)
    task = Task(scene)
    memory = Memory(task.symmetry, task.axis)
    log = []

    def note(what, begin, **more):
        log.append({"what": what, "minutes": round((time.perf_counter() - begin) / 60, 1)} | more)
        report(log[-1])

    begin = time.perf_counter()
    starts = [anywhere(scene, rng)[0].state for _ in range(games)]
    memory.add(play(scene, starts, rounds=rounds, ahead=AHEAD, seed=int(rng.integers(2**30))))
    note("play", begin, moments=len(memory), robot_seconds=len(memory) * 8 * AHEAD)
    begin = time.perf_counter()
    network = fit(memory, steps, seed=seed)
    network.save(out, task.symmetry, task.axis)
    note("learn", begin, steps=steps)

    for number in range(1, practice + 1):
        begin = time.perf_counter()
        tried = try_jobs(scene, out, jobs, limit, rng)
        episodes = [episode for _, _, episode in tried]
        note(
            "try jobs", begin, jobs=jobs, done=sum(e.done for e in episodes),
            fell=sum(e.fell for e in episodes),
        )  # fmt: skip
        begin = time.perf_counter()
        states = [states for states, _, _ in tried]
        picked = pick_moments(states, [e.fell for e in episodes], max(2, games // 3), rng)
        again = play(
            scene, [state for _, state in picked], rounds=max(1, rounds // 4), ahead=AHEAD,
            seed=int(rng.integers(2**30)),
        )  # fmt: skip
        memory.add(again, goals=[tried[job][1] for job, _ in picked])
        network = fit(memory, steps // 3, seed=seed + number, network=network, rate=5e-4)
        network.save(out, task.symmetry, task.axis)
        note("play from there and learn", begin, moments=len(memory), steps=steps // 3)

    Path(out).with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["box", "chair", "table"])
    parser.add_argument("--out", type=Path, help="models/<scene>.bin")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--practice", type=int, default=3, help="how often to try jobs in between")
    parser.add_argument("--jobs", type=int, default=60, help="how many to try each time")
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    options.out = options.out or HOME / "models" / f"{options.scene}.bin"
    options.out.parent.mkdir(parents=True, exist_ok=True)
    train(**vars(options), report=lambda row: print(options.scene, json.dumps(row), flush=True))
