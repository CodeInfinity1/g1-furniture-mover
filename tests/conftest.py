from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"


def turned(degrees):
    """The orientation (w, x, y, z) of something that stands upright and faces this way."""
    half = np.radians(degrees) / 2
    return [np.cos(half), 0, 0, np.sin(half)]
