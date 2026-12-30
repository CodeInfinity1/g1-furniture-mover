"""A humanoid robot that moves furniture. The planner itself is in src/, in C++."""

from pathlib import Path

import mujoco  # noqa: F401  loads the library that _core needs

from mover import _core
from mover._core import Network, Simulation

HOME = Path(__file__).parent.parent
_core.set_home(str(HOME))

__all__ = ["HOME", "Network", "Simulation"]
