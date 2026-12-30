import mujoco
import numpy as np
import pytest

from conftest import ASSETS

SCENES = ["box", "chair", "table", "door"]


@pytest.fixture(params=SCENES)
def scene(request):
    return mujoco.MjModel.from_xml_path(str(ASSETS / f"{request.param}.xml"))


def test_every_scene_has_a_robot_with_29_motors(scene):
    assert scene.nu == 29
    assert scene.joint(0).type == mujoco.mjtJoint.mjJNT_FREE  # the robot's body comes first
    motors = [scene.actuator(i).name for i in range(29)]
    joints = [scene.joint(i + 1).name for i in range(29)]
    assert motors == joints


@pytest.mark.parametrize("name, mass", [("box", 10), ("chair", 16.58), ("table", 10)])
def test_objects_weigh_what_the_paper_says(name, mass):
    model = mujoco.MjModel.from_xml_path(str(ASSETS / f"{name}.xml"))
    assert model.body("object").mass[0] == pytest.approx(mass)


@pytest.mark.parametrize("name", ["box", "chair", "table"])
def test_objects_stay_where_they_are_put(name):
    model = mujoco.MjModel.from_xml_path(str(ASSETS / f"{name}.xml"))
    data = mujoco.MjData(model)
    data.qpos[:2] = [-5, 0]  # the robot is out of the way
    start = data.joint("object").qpos.copy()
    mujoco.mj_step(model, data, 400)
    assert np.abs(data.joint("object").qpos - start).max() < 0.015


def test_the_door_only_opens_away_from_the_robot():
    model = mujoco.MjModel.from_xml_path(str(ASSETS / "door.xml"))
    assert model.joint("door").range == pytest.approx([-np.pi / 2, 0], abs=1e-3)
