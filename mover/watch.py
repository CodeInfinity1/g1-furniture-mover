"""Watch a robot at work, in real time: python -m mover.watch box

On a Mac, a window needs MuJoCo's own Python: mjpython -m mover.watch box

The arrow keys move the goal, also while the robot is working. When the job is done, the robot waits
until you move the goal again. The lines are the futures that it has just simulated.
"""

import argparse
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from mover import Simulation
from mover.evaluate import make_planner
from mover.film import FROM_THE_SIDE, TOP, draw_futures, mark_goal, studio
from mover.starts import around

TICK = 0.02  # seconds
KEYS = {265: (0.25, 0), 264: (-0.25, 0), 263: (0, 0.25), 262: (0, -0.25)}  # up, down, left, right


class Live:
    """The world and the planner run in threads of their own, so nobody waits for the drawing."""

    def __init__(self, scene, direction, seed):
        rng = np.random.default_rng([seed, direction])
        self.world, self.task = around(scene, direction, 1.5, rng)
        self.planner, self.plan_every = make_planner(
            "network", self.task, threads=0, seed=seed, keep_paths=True
        )
        self.lock = threading.Lock()  # for the world, and for what follows
        self.paths, self.scores, self.took, self.done = None, None, 0.0, False
        self.over = False
        self.threads = [threading.Thread(target=t, daemon=True) for t in (self._go, self._think)]

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *_):
        self.over = True
        for thread in self.threads:
            thread.join()

    def _go(self):
        start = time.perf_counter() - self.world.time
        while not self.over:
            with self.lock:
                self.done = self.task.done(self.world)
                rest = [0, 0, 0]
                self.world.walk(rest if self.done else self.planner.command(self.world.time), TICK)
            time.sleep(max(0, start + self.world.time - time.perf_counter()))

    def _think(self):
        own = Simulation(self.task.scene)
        while not self.over:
            start = time.perf_counter()
            with self.lock:
                own.follow(self.world)
            self.planner.plan(own)
            with self.lock:
                self.paths, self.scores = self.planner.paths, np.array(self.planner.scores)
                self.took = time.perf_counter() - start
            time.sleep(max(0, self.plan_every - self.took))

    def move_goal(self, key):
        if key in KEYS:
            self.task.goal = tuple(np.add(self.task.goal, KEYS[key]))


def watch(live, limit=np.inf):
    model = studio(live.task.scene)
    data = mujoco.MjData(model)
    window = mujoco.viewer.launch_passive(
        model, data, key_callback=live.move_goal, show_left_ui=False, show_right_ui=False
    )
    with window as viewer, live:
        with viewer.lock():
            viewer.cam.lookat[:], viewer.cam.distance = FROM_THE_SIDE["lookat"], 7
            viewer.cam.azimuth, viewer.cam.elevation = 0, -35  # up on the keyboard is ahead
        while viewer.is_running() and live.world.time < limit:
            with live.lock:
                data.qpos[:] = live.world.qpos
                paths, scores, took, done = live.paths, live.scores, live.took, live.done
            mujoco.mj_forward(model, data)
            with viewer.lock():
                viewer.user_scn.ngeom = 0
                mark_goal(viewer.user_scn, live.task.goal)
                if paths is not None and not done:
                    draw_futures(viewer.user_scn, paths, scores, TOP[live.task.scene])
            state = "done" if done else f"a plan takes {1000 * took:.0f} ms"
            viewer.set_texts((None, None, "arrow keys: move the goal", state))
            viewer.sync()
            time.sleep(TICK)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", choices=["box", "chair", "table"])
    parser.add_argument("--direction", type=int, default=135, help="of the first goal, in degrees")
    parser.add_argument("--seed", type=int, default=0)
    o = parser.parse_args()
    watch(Live(o.scene, o.direction, o.seed))
