import numpy as np
import pytest

from conftest import turned
from mover import Simulation

COMMANDS = [(0, 0, 0), (0.6, 0, 0), (0, -0.4, 0), (0, 0, 0.8), (0.4, 0.2, -0.6)]


@pytest.mark.parametrize("facing", [0, 90, 180, -90])
@pytest.mark.parametrize("command", COMMANDS)
def test_walks_as_told_whichever_way_it_faces(command, facing):
    # Sumo's code turns the body's turning speed into the wrong frame. There, the robot only stays
    # on its feet while it faces forward.
    sim = Simulation("box")
    start = sim.qpos
    start[:2] = [-6, 0]
    start[3:7] = turned(facing)
    sim.set_state(start, sim.qvel)
    sim.walk(command, 1.0)
    before = sim.qpos
    sim.walk(command, 3.0)
    assert sim.qpos[2] > 0.7, "fell"

    turned_by = np.ptp(np.unwrap([heading(before), heading(sim.qpos)]))
    assert turned_by / 3 == pytest.approx(abs(command[2]), abs=0.12)
    if command[2] == 0:
        way = (sim.qpos[:2] - before[:2]) / 3
        angle = np.radians(facing)
        ahead = way @ [np.cos(angle), np.sin(angle)]
        left = way @ [-np.sin(angle), np.cos(angle)]
        assert (ahead, left) == pytest.approx(command[:2], abs=0.08)


def test_can_be_told_where_to_hold_its_arms():
    sim = Simulation("box")
    start = sim.qpos
    start[:2] = [-6, 0]
    sim.set_state(start, sim.qvel)
    arms = [-0.8, 0.3, 0.0, 0.5, -0.8, -0.3, 0.0, 0.5]  # shoulders and elbow, left then right
    sim.walk([0, 0, 0, *arms], 2.0)
    # the motors are soft, so the arms hang a little below where they should be
    assert sim.qpos[7 + 15 : 7 + 19] == pytest.approx(arms[:4], abs=0.3)
    assert sim.qpos[7 + 22 : 7 + 26] == pytest.approx(arms[4:], abs=0.3)
    assert sim.qpos[2] > 0.7


def heading(qpos):
    w, x, y, z = qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
