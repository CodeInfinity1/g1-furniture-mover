"""A humanoid robot that moves furniture. The planner itself is in src/, in C++."""

import mujoco  # noqa: F401  loads the library that _core needs

from mover._core import Network

__all__ = ["Network"]
