"""How often does a planner get the job done, and how fast?

python -m mover.evaluate box network               # goals in eight directions
python -m mover.evaluate box paper --test paper    # the paper's own test: straight ahead
python -m mover.evaluate box network --live        # in real time, like on a robot
"""

import argparse
import csv
import itertools
import multiprocessing
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from mover import HOME, Planner, Value, run, run_live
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


def settings_of(name):
    """The planner's settings, and how many seconds pass between two plans."""
    if name in ("paper", "paper_fast"):
        return PAPER, 0.05
    if name in ("small", "network"):
        return SMALL, 0.1
    raise ValueError(f"{name} does not plan")


def make_planner(name, task, value=None, **change):
    settings, plan_every = settings_of(name)
    if name == "paper":
        task.set_speed_limits(-0.25, 0.25, 0.25, 0.1)
    if name == "network":
        task.only_walk()  # the network cannot see where the arms are
    planner = Planner(task, **({"threads": 1} | settings | change))
    if name == "network":
        planner.use(Value(str(value or HOME / "models" / f"{task.scene}.bin")))
    return planner, plan_every


@dataclass(frozen=True)
class Job:
    scene: str
    planner: str
    test: str = "around"  # or "paper": straight ahead
    direction: int | None = None  # of the goal, in degrees
    seed: int = 0
    samples: int | None = None  # how much to simulate, if not as much as usual
    horizon: float | None = None
    weight: float = 1.0  # how many times as heavy the object is as the planner thinks
    grip: float = 1.0  # and how many times as rough
    live: bool = False  # in real time
    limit: float = 30.0  # seconds, like in the paper
    value: str | None = None  # another value network than models/<scene>.bin


def jobs_for(scene, planner, test="around", tries=10, directions=DIRECTIONS, **more):
    """The jobs of a whole test: some tries in every direction."""
    if test == "paper":
        directions = (None,)
    return [
        Job(scene, planner, test, direction, seed, **more)
        for seed, direction in itertools.product(range(tries), directions)
    ]


def walk_straight(sim, task, limit, speed=0.25):
    while sim.time < limit and not task.done(sim) and sim.qpos[2] > 0.6:
        sim.walk([speed, 0, 0], 0.02)
    return {"done": task.done(sim), "fell": sim.qpos[2] < 0.6, "seconds": sim.time}


def try_once(job):
    surprise = {} if job.scene == "door" else {"weight": job.weight, "grip": job.grip}
    if job.test == "paper":
        sim, task = like_the_paper(job.scene, np.random.default_rng(job.seed), **surprise)
    else:
        rng = np.random.default_rng([job.seed, job.direction])
        sim, task = around(job.scene, job.direction, 1.5, rng, **surprise)
    row = asdict(job) | {"simulated": 0.0, "plan_ms": 0.0, "behind_ms": 0.0}
    if job.planner == "straight":
        row |= walk_straight(sim, task, job.limit)
    else:
        settings, plan_every = settings_of(job.planner)
        row["samples"] = job.samples or settings["samples"]
        row["horizon"] = job.horizon or settings["horizon"]
        row["simulated"] = row["samples"] * row["horizon"] / plan_every
        planner, _ = make_planner(
            job.planner, task, job.value, seed=job.seed, threads=0 if job.live else 1,
            samples=row["samples"], horizon=row["horizon"],
        )  # fmt: skip
        go = run_live if job.live else run
        episode = go(sim, task, planner, limit=job.limit, plan_every=plan_every)
        row |= {"done": episode.done, "fell": episode.fell, "seconds": episode.time}
        row["plan_ms"] = 1000 * float(np.median(episode.planning))
        row["behind_ms"] = 1000 * episode.behind
    has_goal = job.scene != "door"
    row["left"] = float(np.linalg.norm(sim.qpos[36:38] - task.goal)) if has_goal else None
    row["value"] = Path(job.value).stem if job.value else None
    return row


def evaluate(jobs, processes=1, out=None):
    """Returns one row for every try, and adds them to a csv file."""
    if processes == 1 or any(job.live for job in jobs):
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
            writer.writerows(
                {key: round(x, 4) if isinstance(x, float) else x for key, x in row.items()}
                for row in rows
            )
    return rows


def summary(rows):
    seconds = [row["seconds"] for row in rows if row["done"]] or [np.nan]
    text = f"{sum(row['done'] for row in rows)} of {len(rows)} done"
    text += f", {sum(row['fell'] for row in rows)} fell"
    text += f", {np.mean(seconds):.1f} ± {np.std(seconds):.1f} s"
    return text + f", {np.median([row['plan_ms'] for row in rows]):.0f} ms per plan"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", choices=["box", "chair", "table", "door"])
    parser.add_argument("planner", choices=PLANNERS, help=str(PLANNERS))
    parser.add_argument("--test", choices=["around", "paper"], default="around")
    parser.add_argument("--tries", type=int, default=10, help="in each direction")
    parser.add_argument("--limit", type=float, default=30, help="seconds for a job")
    parser.add_argument("--live", action="store_true", help="in real time")
    parser.add_argument("--samples", type=int, help="how many futures to simulate")
    parser.add_argument("--horizon", type=float, help="and for how many seconds")
    parser.add_argument("--weight", type=float, default=1, help="times what the planner thinks")
    parser.add_argument("--grip", type=float, default=1, help="times what the planner thinks")
    parser.add_argument("--value", help="another value network than models/<scene>.bin")
    parser.add_argument("--out", type=Path, help="add the results to this csv file")
    parser.add_argument("--processes", type=int, default=multiprocessing.cpu_count())
    options = vars(parser.parse_args())
    out, processes = options.pop("out"), options.pop("processes")
    jobs = jobs_for(**options)
    rows = evaluate(jobs, processes, out)
    print(options["scene"], options["planner"], options["test"], "|", summary(rows), flush=True)
    if options["test"] == "around":
        by_direction = [
            (d, [row["done"] for row in rows if row["direction"] == d]) for d in DIRECTIONS
        ]
        print("  " + "  ".join(f"{d}°: {sum(done)}/{len(done)}" for d, done in by_direction))
