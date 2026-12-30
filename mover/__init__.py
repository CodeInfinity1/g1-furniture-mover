"""A humanoid robot that moves furniture. The planner itself is in src/, in C++."""

import os
import platform
from pathlib import Path

if platform.system() == "Linux" and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # so that films can be made without a screen

import mujoco  # noqa: F401  loads the library that _core needs

from mover import _core
from mover._core import (
    Curve,
    Network,
    Planner,
    Simulation,
    Task,
    Value,
    play,
    run,
    run_live,
    situation,
)

HOME = Path(__file__).parent.parent
_core.set_home(str(HOME))

__all__ = [
    "HOME",
    "Curve",
    "Network",
    "Planner",
    "Simulation",
    "Task",
    "Value",
    "play",
    "run",
    "run_live",
    "situation",
]
