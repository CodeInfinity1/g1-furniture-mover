"""Turns Sumo's walking policy into models/walker.bin: python tools/export_walker.py path/to/sumo

Also saves a few inputs with the original's answers, so that a test can compare. Needs onnx and
onnxruntime.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from mover.weights import save_weights  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("sumo", type=Path)
file = parser.parse_args().sumo / "g1_extensions/policy/g1_velocity_policy.onnx"

model = onnx.load(file)
matrices = {w.name: onnx.numpy_helper.to_array(w) for w in model.graph.initializer}
for entry in model.metadata_props:
    if entry.key in ("default_joint_pos", "action_scale"):
        matrices[entry.key] = np.array([float(x) for x in entry.value.split(",")])
save_weights(ROOT / "models/walker.bin", matrices)

seen = np.random.default_rng(0).normal(0, 1, (20, 99)).astype(np.float32)
session = onnxruntime.InferenceSession(file)
answers = np.concatenate([session.run(None, {"obs": row[None]})[0] for row in seen])
np.savez(ROOT / "tests/data/walker_reference.npz", seen=seen, answers=answers)
