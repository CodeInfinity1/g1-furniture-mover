import numpy as np
import pytest

from mover import Curve

KNOTS = np.array([[0.0, 1.0], [2.0, 1.0], [1.0, 0.0], [3.0, -1.0]])


@pytest.mark.parametrize("kind", ["linear", "cubic"])
def test_goes_through_its_knots(kind):
    curve = Curve(KNOTS, 3.0, kind)
    for i, knot in enumerate(KNOTS):
        assert curve.at(i) == pytest.approx(knot)


@pytest.mark.parametrize("kind", ["linear", "cubic"])
def test_stays_at_the_first_and_the_last_knot(kind):
    curve = Curve(KNOTS, 3.0, kind)
    assert curve.at(-1) == pytest.approx(KNOTS[0])
    assert curve.at(99) == pytest.approx(KNOTS[-1])


def test_linear_is_halfway_between_two_knots():
    assert Curve(KNOTS, 3.0, "linear").at(0.5) == pytest.approx([1.0, 1.0])


def test_cubic_repeats_a_cubic_polynomial():
    def polynomial(t):
        return np.array([1 - 2 * t + 0.5 * t**3, 0.3 * t**2])

    knots = np.array([polynomial(t) for t in np.linspace(0, 2, 4)])
    curve = Curve(knots, 2.0, "cubic")
    for t in np.linspace(0, 2, 11):
        assert curve.at(t) == pytest.approx(polynomial(t))


def test_one_knot_is_a_constant():
    assert Curve([[0.4, -0.2]], 1.0, "linear").at(0.7) == pytest.approx([0.4, -0.2])


def test_a_cubic_needs_four_knots():
    with pytest.raises(ValueError, match="four"):
        Curve(KNOTS[:3], 3.0, "cubic")
