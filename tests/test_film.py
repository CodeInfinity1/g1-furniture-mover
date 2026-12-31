from itertools import islice

import numpy as np
import pytest
from PIL import Image

from mover.evaluate import make_planner
from mover.film import FROM_THE_SIDE, film, save, work
from mover.starts import like_the_paper

SIZE = (160, 96)


@pytest.fixture(scope="module")
def pictures():
    takes = [("box", "network", "with"), ("table", "small", "without")]
    films = film(takes, 90, seed=0, limit=0.2, size=SIZE, view=FROM_THE_SIDE)
    try:
        return list(islice(films, 6))
    except Exception as error:  # a computer without any graphics, not even in software
        pytest.skip(f"cannot draw here: {error}")


def test_two_robots_work_side_by_side(pictures):
    assert len(pictures) == 6
    assert all(picture.shape == (96, 320, 3) for picture in pictures)
    assert (pictures[0] != pictures[-1]).any(), "nothing moves"


def test_a_film_can_be_saved(pictures, tmp_path):
    save(pictures, tmp_path / "film.gif", per_second=10)
    with Image.open(tmp_path / "film.gif") as film:
        assert film.n_frames == 6 and film.info["duration"] == 100 and film.size == (320, 96)
    odd = [picture[:95, :319] for picture in pictures]  # the mp4 encoder does not like odd sizes
    save(odd, tmp_path / "film.mp4", per_second=25)
    assert (tmp_path / "film.mp4").stat().st_size > 1000


def test_the_goal_moves_on_when_the_object_is_there():
    sim, task = like_the_paper("box", np.random.default_rng(0))
    task.goal = (-0.8, 0)  # already there
    planner, plan_every = make_planner("network", task, keep_paths=True)
    seen = list(work(sim, task, planner, plan_every, 1.5, step=0.1, goals=[(-1.2, 0), (2, 0)]))
    goals = [frame["goal"] for frame in seen]
    assert goals[0] == (-0.8, 0) and (-1.2, 0) in goals and goals[-1] == (2, 0)
    assert seen[1]["text"].startswith("done after") and seen[-1]["text"] == "time is up"
    assert len(seen[0]["paths"]) == 16 and seen[1]["paths"] is None


def test_who_does_not_plan_cannot_be_filmed():
    with pytest.raises(ValueError, match="does not plan"):
        next(film([("box", "straight", "")], 0, 0, 1, SIZE, FROM_THE_SIDE))
