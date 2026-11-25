"""Checks KinematicsProbe (CoM, CoM velocity, end effectors). Run: ./run.sh python tests/test_kinematics.py"""
import mujoco
import numpy as np

from deepmimic.character import OUTPUT_XML
from deepmimic.motion import MotionClip, clip_path
from _runner import run

model = mujoco.MjModel.from_xml_path(str(OUTPUT_XML))
clip = MotionClip(model, clip_path("backflip"))


def test_com_velocity_matches_finite_difference():
    h = 1e-6
    for t in np.linspace(0.05, 1.7, 12):
        ref = clip.sample(t)
        com_vel = clip.kinematics(ref.qpos, ref.qvel).com_vel
        q_next = ref.qpos.copy()
        mujoco.mj_integratePos(model, q_next, ref.qvel, h)
        fd = (clip.kinematics(q_next).com - clip.kinematics(ref.qpos).com) / h
        assert np.allclose(com_vel, fd, atol=1e-4), (t, com_vel, fd)


def test_end_effectors_are_extremities():
    kin = clip.kinematics(clip.sample(0.0).qpos)
    hands, feet = kin.ee_pos[:2], kin.ee_pos[2:]
    assert np.all(feet[:, 2] < 0.15) and np.all(hands[:, 2] > 0.6)
    assert kin.ee_pos[0, 1] < 0 < kin.ee_pos[1, 1], "right hand must be at -y, left at +y"


def test_kinematics_does_not_touch_caller_arrays():
    ref = clip.sample(0.7)
    q, v = ref.qpos.copy(), ref.qvel.copy()
    clip.kinematics(ref.qpos, ref.qvel)
    assert np.array_equal(q, ref.qpos) and np.array_equal(v, ref.qvel)


if __name__ == "__main__":
    run(globals())
