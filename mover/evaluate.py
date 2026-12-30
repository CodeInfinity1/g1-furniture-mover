"""How often does a planner get the job done, and how fast?

python -m mover.evaluate box network               # goals in eight directions
python -m mover.evaluate box paper --test paper    # the paper's own test: straight ahead
"""

import argparse
import csv
import itertools
import multiprocessing
from pathlib import Path

import numpy as np

from mover import HOME, Planner, Value, run
from mover.starts import around, like_the_paper

# 32 futures of 2.5 s, 20 times a second. A future is a cubic curve through 4 commands, and the
# best 3 of them make the plan.
PAPER = {"samples": 32, "horizon": 2.5}
# What the value network makes possible: 16 futures of 0.6 s, 10 times a second.
SMALL = {
    "samples": 16,
    "horizon": 0.6,
    "knots": 2,
    "curve": "linear",
    "elites": 4,
    "least_spread": 0.2,
    "most_spread": 0.8,
}

PLANNERS = {
    "straight": "walks straight ahead, whatever happens",
    "paper": "the paper's planner with the settings that were released",
    "paper_fast": "the same, but the robot may walk as fast as with the network",
    "small": "the paper's costs with as little simulation as with the network",
    "network": "a small planner with the value network",
}
DIRECTIONS = tuple(range(0, 360, 45))


def make_planner(name, task, value=None, **settings):
    """Returns the planner, and how many seconds pass between two plans."""
    settings = {"threads": 1} | settings
    if name in ("paper", "paper_fast"):
        if name == "paper":
            task.set_speed_limits(-0.25, 0.25, 0.25, 0.1)
        return Planner(task, **PAPER, **settings), 0.05
    if name not in ("small", "network"):
        raise ValueError(f"{name} does not plan")
    planner = Planner(task, **SMALL, **settings)
    if name == "network":
        planner.use(Value(str(value or HOME / "models" / f"{task.scene}.bin")))
    return planner, 0.1


def walk_straight(sim, task, limit, speed=0.25):
    while sim.time < limit and not task.done(sim) and sim.qpos[2] > 0.6:
        sim.walk([speed, 0, 0], 0.02)
    return {"done": task.done(sim), "fell": sim.qpos[2] < 0.6, "seconds": sim.time, "plan_ms": 0.0}


def try_once(job):
    scene, name, test, direction, seed, limit, value, surprise = job
    if test == "paper":
        sim, task = like_the_paper(scene, np.random.default_rng(seed), **surprise)
    else:
        rng = np.random.default_rng([seed, direction])
        sim, task = around(scene, direction, 1.5, rng, **surprise)
    simulated = 0
    if name == "straight":
        result = walk_straight(sim, task, limit)
    else:
        planner, plan_every = make_planner(name, task, seed=seed, value=value)
        settings = PAPER if name.startswith("paper") else SMALL
        simulated = settings["samples"] * settings["horizon"] / plan_every
        episode = run(sim, task, planner, limit=limit, plan_every=plan_every)
        result = {
            "done": episode.done,
            "fell": episode.fell,
            "seconds": episode.time,
            "plan_ms": 1000 * float(np.median(episode.planning)),
        }
    left = "" if scene == "door" else float(np.linalg.norm(sim.qpos[36:38] - task.goal))
    about = {"scene": scene, "test": test, "planner": name, "direction": direction, "seed": seed}
    return about | surprise | result | {"left": left, "simulated": simulated}


def evaluate(
    scene, planner, test="around", tries=10, directions=DIRECTIONS, limit=30.0, value=None,
    processes=1, out=None, **surprise,
):  # fmt: skip
    """Returns one row for every try, and adds them to a csv file."""
    surprise = {"weight": 1.0, "grip": 1.0} | surprise
    directions = [""] if test == "paper" else directions
    jobs = [
        (scene, planner, test, direction, seed, limit, value, surprise)
        for seed, direction in itertools.product(range(tries), directions)
    ]
    if processes == 1:
        rows = [try_once(job) for job in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(processes) as pool:
            rows = pool.map(try_once, jobs, chunksize=1)
    if out:
        new = not Path(out).exists()
        with open(out, "a", newline="") as file:
            writer = csv.DictWriter(file, rows[0].keys())
            if new:
                writer.writeheader()
            writer.writerows(rows)
    return rows


def summary(rows):
    seconds = [row["seconds"] for row in rows if row["done"]] or [np.nan]
    text = f"{sum(row['done'] for row in rows)} of {len(rows)} done"
    text += f", {sum(row['fell'] for row in rows)} fell"
    text += f", {np.mean(seconds):.1f} ± {np.std(seconds):.1f} s"
    return text + f", {np.median([row['plan_ms'] for row in rows]):.0f} ms per plan on one core"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", choices=["box", "chair", "table", "door"])
    parser.add_argument("planner", choices=PLANNERS, help=str(PLANNERS))
    parser.add_argument("--test", choices=["around", "paper"], default="around")
    parser.add_argument("--tries", type=int, default=10, help="in each direction")
    parser.add_argument("--limit", type=float, default=30, help="seconds for a job, like the paper")
    parser.add_argument("--value", type=Path, help="another value network than models/<scene>.bin")
    parser.add_argument(
        "--weight", type=float, default=1, help="times as heavy as the planner thinks"
    )
    parser.add_argument(
        "--grip", type=float, default=1, help="times as rough as the planner thinks"
    )
    parser.add_argument("--out", type=Path, help="add the results to this csv file")
    parser.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    options = parser.parse_args()
    rows = evaluate(**vars(options))
    print(options.scene, options.planner, options.test, "|", summary(rows))
    if options.test == "around":
        for direction in DIRECTIONS:
            some = [row["done"] for row in rows if row["direction"] == direction]
            print(f"  {direction:3} degrees: {sum(some)} of {len(some)}")
