import numpy as np
import pytest

from conftest import MODELS, ROOT
from mover import Network
from mover.weights import save_weights


@pytest.fixture
def reference():
    return np.load(ROOT / "tests/data/walker_reference.npz")


def test_answers_like_the_original_walking_policy(reference):
    network = Network(str(MODELS / "walker.bin"), "actor")
    assert (network.inputs, network.outputs) == (99, 29)
    np.testing.assert_allclose(network.run(reference["seen"]), reference["answers"], atol=2e-5)


@pytest.mark.parametrize("robots", [1, 7, 8, 9])
def test_the_answer_does_not_depend_on_the_other_robots(reference, robots):
    network = Network(str(MODELS / "walker.bin"), "actor")
    together = network.run(reference["seen"])[:robots]
    np.testing.assert_allclose(network.run(reference["seen"][:robots]), together, atol=1e-6)


def test_elu_is_right_from_very_negative_to_positive(tmp_path):
    # the first layer copies the input, so the second one shows the activation
    save_weights(
        tmp_path / "copy.bin",
        {
            f"net.{i}.{k}": v
            for i in (0, 2)
            for k, v in {"weight": np.eye(1), "bias": np.zeros(1)}.items()
        },
    )
    x = np.concatenate([np.linspace(-120, 5, 2001), [-1e-6, 0, 1e-6]]).astype(np.float32)[:, None]
    wanted = np.where(x > 0, x, np.expm1(x.astype(np.float64)))
    np.testing.assert_allclose(Network(str(tmp_path / "copy.bin"), "net").run(x), wanted, atol=3e-7)


def test_a_missing_file_is_named():
    with pytest.raises(RuntimeError, match="nothing_here.bin"):
        Network("nothing_here.bin", "actor")


def test_wrong_number_of_inputs_is_refused():
    with pytest.raises(ValueError, match="99"):
        Network(str(MODELS / "walker.bin"), "actor").run(np.zeros((2, 98), np.float32))
