import time

import numpy as np

from mover.watch import Live


def test_the_robot_works_in_real_time_and_follows_a_goal_that_moves():
    with Live("box", 0, seed=0) as live:
        time.sleep(1.5)
        with live.lock:
            seconds, start = live.world.time, live.task.goal
        live.move_goal(265)  # arrow up
        live.move_goal(65)  # some other key
        time.sleep(0.3)
    assert 0.8 < seconds < 1.6
    assert np.subtract(live.task.goal, start).tolist() == [0.25, 0]
    assert np.hypot(*(live.world.qpos[:2] - [-2, 0])) > 0.2  # it walks
    assert live.paths.shape == (16, 6, 4) and live.took > 0
