"""What the value network looks at.

A situation is 15 numbers, see src/value.hpp: where the robot and the object are, where they face,
and how fast they move. The features describe the same thing seen from the object, with the goal
straight ahead. So the network never has to learn that north and south are the same.

src/value.cpp has the same formulas in C++, for the planner. tests/test_value.py compares them.
"""

import numpy as np

FEATURES = 16
SITUATION = 15

# which features change their sign when everything is mirrored, left to right
_FLIPPED = [1, 3, 6, 8, 9, 11, 12, 14]


def features(situations, goals, symmetry, axis):
    """[many, 15] situations and [many, 2] goals in, [many, 16] out.

    symmetry: how often the object looks the same while it turns once (a box: 4).
    axis: direction of the line along which the object can be mirrored, in its own frame.
    """
    s = np.asarray(situations, dtype=np.float64)
    goal = np.asarray(goals) - s[:, 9:11]
    left_to_go = np.linalg.norm(goal, axis=1)
    ahead = np.arctan2(goal[:, 1], goal[:, 0])
    c, d = np.cos(ahead), np.sin(ahead)

    def seen(x, y):
        return c * x + d * y, -d * x + c * y

    robot = seen(s[:, 0] - s[:, 9], s[:, 1] - s[:, 10])
    facing = s[:, 2] - ahead
    object_facing = symmetry * (s[:, 11] + axis - ahead)
    walking = seen(s[:, 4], s[:, 5])
    sliding = seen(s[:, 12], s[:, 13])
    columns = [
        robot[0] / 2,
        robot[1] / 2,
        np.cos(facing),
        np.sin(facing),
        left_to_go / 2,
        np.cos(object_facing),
        np.sin(object_facing),
        walking[0],
        walking[1],
        s[:, 6],
        sliding[0],
        sliding[1],
        s[:, 14],
        5 * s[:, 7],
        5 * s[:, 8],
        10 * (s[:, 3] - 0.75),
    ]
    return np.stack(columns, axis=1).astype(np.float32)


def mirrored(seen):
    """The features of the same scene in a mirror."""
    other = seen.copy()
    other[:, _FLIPPED] *= -1
    return other
