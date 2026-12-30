"""Where a try at a job begins. Every function returns a simulation and its task."""

import numpy as np

from mover import Simulation, Task


def _upright(angle):
    return [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


def _place(scene, rng, robot, facing, object=None, object_facing=0.0, **surprise):
    sim = Simulation(scene, **surprise)
    qpos = sim.qpos
    qpos[:2], qpos[3:7] = robot, _upright(facing)
    qpos[7:36] += rng.normal(0, 0.02, 29)  # no two robots stand in exactly the same way
    if object is not None:
        qpos[36:38], qpos[39:43] = object, _upright(object_facing)
    sim.set_state(qpos, sim.qvel)
    return sim


def like_the_paper(scene, rng, **surprise):
    """The object is right in front of the robot, and has to go straight ahead.

    surprise: weight and grip of the object, if they are not what the planner thinks they are.
    """
    x, y = Simulation(scene).qpos[:2] + rng.uniform(-0.05, 0.05, 2)
    facing = np.radians(rng.uniform(-5, 5))
    if scene == "door":
        return _place(scene, rng, (x, y), facing), Task(scene)
    return _place(scene, rng, (x, y), facing, (-1, 0), 0.0, **surprise), Task(scene)


def around(scene, degrees, distance, rng, **surprise):
    """The same, but the goal is in any direction (0: straight ahead, 90: to the left of the robot),
    and the object is turned in any way."""
    robot = np.array([-2.0, 0.0]) + rng.uniform(-0.1, 0.1, 2)
    while True:
        facing, object_facing = np.radians(rng.uniform(-15, 15)), rng.uniform(-np.pi, np.pi)
        sim = _place(scene, rng, robot, facing, (-1, 0), object_facing, **surprise)
        if not sim.touching:
            break
    task = Task(scene)
    way = np.radians(degrees)
    task.goal = (-1 + distance * np.cos(way), distance * np.sin(way))
    return sim, task


def anywhere(scene, rng, easy=False):
    """For practice: the robot stands anywhere around the object, and faces anywhere.

    easy: the object is roughly between the robot and the goal. The paper's planner can only deal
    with those.
    """
    task = Task(scene)
    while True:
        way = rng.uniform(-np.pi, np.pi)  # from the object to the goal
        bearing = way + np.pi + rng.uniform(-1, 1) * (np.radians(35) if easy else np.pi)
        away, distance = rng.uniform(0.6, 2.4), rng.uniform(0.35, 2.4)
        sim = _place(
            scene,
            rng,
            (away * np.cos(bearing), away * np.sin(bearing)),
            bearing + np.pi + rng.uniform(-1, 1) * (np.radians(60) if easy else np.pi),
            (0, 0),
            rng.uniform(-np.pi, np.pi),
        )
        task.goal = (distance * np.cos(way), distance * np.sin(way))
        if not sim.touching and not task.done(sim):
            return sim, task
