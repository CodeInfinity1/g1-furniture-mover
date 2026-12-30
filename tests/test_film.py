from itertools import islice

import pytest

from mover.film import FROM_THE_SIDE, film, save

SIZE = (160, 96)


@pytest.fixture(scope="module")
def pictures():
    films = film("box", ["network", "small"], 90, seed=0, limit=0.2, size=SIZE, view=FROM_THE_SIDE)
    try:
        return list(islice(films, 6))
    except Exception as error:  # a computer without any graphics, not even in software
        pytest.skip(f"cannot draw here: {error}")


def test_two_planners_work_side_by_side(pictures):
    assert len(pictures) == 6
    assert all(picture.shape == (96, 320, 3) for picture in pictures)
    assert (pictures[0] != pictures[-1]).any(), "nothing moves"


def test_a_film_can_be_saved(pictures, tmp_path):
    from PIL import Image

    save(pictures, tmp_path / "film.gif", every=2)
    assert Image.open(tmp_path / "film.gif").n_frames == 3
    save(pictures, tmp_path / "film.mp4")
    assert (tmp_path / "film.mp4").stat().st_size > 1000


def test_who_does_not_plan_cannot_be_filmed():
    with pytest.raises(ValueError, match="does not plan"):
        next(film("box", ["straight"], 0, 0, 1, SIZE, FROM_THE_SIDE))
