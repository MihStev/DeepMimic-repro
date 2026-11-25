"""Reference motion clips (MimicKit .pkl) sampled at arbitrary times.

A .pkl frame is [root_pos(3), root_rot exp-map(3), 28 joint dofs]; ball joints are exp-maps,
hinges are angles, in the order of `character.actuated_joints`. Frames are converted once to
qpos/qvel of our model:
  - rotations are interpolated with slerp, positions and hinge angles linearly,
  - velocities are the exact derivative of that interpolation (constant per frame interval,
    via mj_differentiatePos, i.e. MuJoCo conventions for free and ball joints),
  - wrap clips repeat with a horizontal root offset per cycle, so the character keeps moving
    instead of jumping back to the start.
Kinematic quantities for the reward (end effectors, center of mass) come from MuJoCo FK on
the same model the simulation uses.
"""
import io
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from deepmimic.character import actuated_joints, dof_to_qpos
from deepmimic.mjutil import body_ids
from deepmimic.rotations import quat_from_expmap, quat_make_continuous, quat_slerp

REPO = Path(__file__).resolve().parents[1]
MOTION_DIR = REPO / "third_party/MimicKit_Data/motions/humanoid"
END_EFFECTORS = ("right_hand", "left_hand", "right_foot", "left_foot")
ROOT_BODY = "pelvis"
LOOP_CLAMP, LOOP_WRAP = 0, 1

_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
}


class _SafeUnpickler(pickle.Unpickler):
    """Pickle can execute arbitrary code on load; only plain containers and numpy arrays are allowed."""

    def find_class(self, module, name):
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"forbidden global in motion file: {module}.{name}")


def load_pkl(path):
    """Returns (frames, fps, loop_mode). NaNs in the data (e.g. the neck of humanoid_walk.pkl) become 0."""
    with open(path, "rb") as f:
        raw = _SafeUnpickler(io.BytesIO(f.read())).load()
    frames = np.asarray(raw["frames"], dtype=np.float64)
    nan_cols = np.flatnonzero(np.isnan(frames).any(axis=0))
    if nan_cols.size:
        warnings.warn(f"{Path(path).name}: NaN in frame columns {nan_cols.tolist()}, replaced with 0")
        frames = np.nan_to_num(frames, nan=0.0)
    return frames, float(raw["fps"]), int(raw["loop_mode"])


@dataclass
class RefState:
    qpos: np.ndarray
    qvel: np.ndarray
    phase: float
    cycle: int


@dataclass
class Kinematics:
    """World-frame quantities of one state (simulated or reference). ee_pos rows follow END_EFFECTORS;
    end effectors are body frame origins, i.e. wrist and ankle joint positions as in the original."""
    ee_pos: np.ndarray
    com: np.ndarray
    com_vel: np.ndarray
    body_pos: np.ndarray
    body_quat: np.ndarray


class KinematicsProbe:
    """Computes Kinematics for any MjData of `model`. Recomputes FK in place: after mj_step the stored
    xpos/xquat belong to the state before the last integration."""

    def __init__(self, model):
        self.model = model
        self.ee_ids = body_ids(model, END_EFFECTORS)
        self.root_id = body_ids(model, [ROOT_BODY])[0]

    def __call__(self, data):
        m = self.model
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        mujoco.mj_comVel(m, data)
        mujoco.mj_subtreeVel(m, data)
        return Kinematics(ee_pos=data.xpos[self.ee_ids].copy(), com=data.subtree_com[self.root_id].copy(),
                          com_vel=data.subtree_linvel[self.root_id].copy(),
                          body_pos=data.xpos.copy(), body_quat=data.xquat.copy())


class MotionClip:
    def __init__(self, model, path):
        self.model = model
        self.path = Path(path)
        self.name = self.path.stem
        self.joints = actuated_joints(model)
        frames, self.fps, self.loop_mode = load_pkl(self.path)
        n_dof = sum(j.ndof for j in self.joints)
        if frames.shape[1] != 6 + n_dof:
            raise ValueError(f"{self.path.name}: frame size {frames.shape[1]}, expected {6 + n_dof}")

        self.num_frames = len(frames)
        self.dt = 1.0 / self.fps
        self.duration = (self.num_frames - 1) * self.dt
        self.wrap = self.loop_mode == LOOP_WRAP

        root_quat = quat_make_continuous(quat_from_expmap(frames[:, 3:6]))
        self.frame_qpos = dof_to_qpos(self.joints, model.nq, frames[:, :3], root_quat, frames[:, 6:])
        for j in self.joints:
            if j.kind == "ball":
                sl = slice(j.qposadr, j.qposadr + 4)
                self.frame_qpos[:, sl] = quat_make_continuous(self.frame_qpos[:, sl])

        self.cycle_offset = np.zeros(3)
        if self.wrap:
            self.cycle_offset[:2] = self.frame_qpos[-1, :2] - self.frame_qpos[0, :2]
        self.interval_qvel = self._interval_velocities()

        self._ball = [(j.qposadr, j.dofadr) for j in self.joints if j.kind == "ball"]
        self._hinge = [(j.qposadr, j.dofadr) for j in self.joints if j.kind == "hinge"]
        self._data = mujoco.MjData(model)
        self._probe = KinematicsProbe(model)

    def _interval_velocities(self):
        """Velocity of interval [i, i+1]: the exact time derivative of the interpolated reference
        (constant within the interval), so sampled qpos and qvel are always consistent."""
        qvel = np.zeros((self.num_frames - 1, self.model.nv))
        for i in range(self.num_frames - 1):
            mujoco.mj_differentiatePos(self.model, qvel[i], self.dt, self.frame_qpos[i], self.frame_qpos[i + 1])
        return qvel

    def _locate(self, t):
        if self.wrap:
            cycle = int(np.floor(t / self.duration))
            local = t - cycle * self.duration
        else:
            cycle, local = 0, float(np.clip(t, 0.0, self.duration))
        f = local * self.fps
        i0 = min(int(np.floor(f)), self.num_frames - 2)
        return cycle, local, i0, f - i0

    def sample(self, t):
        cycle, local, i0, alpha = self._locate(t)
        q0, q1 = self.frame_qpos[i0], self.frame_qpos[i0 + 1]
        qpos = (1.0 - alpha) * q0 + alpha * q1
        qpos[:3] += cycle * self.cycle_offset
        qpos[3:7] = quat_slerp(q0[3:7], q1[3:7], alpha)
        for qadr, _ in self._ball:
            sl = slice(qadr, qadr + 4)
            qpos[sl] = quat_slerp(q0[sl], q1[sl], alpha)
        qvel = self.interval_qvel[i0].copy()
        return RefState(qpos=qpos, qvel=qvel, phase=local / self.duration, cycle=cycle)

    def kinematics(self, qpos, qvel=None):
        d = self._data
        d.qpos[:] = qpos
        d.qvel[:] = 0.0 if qvel is None else qvel
        return self._probe(d)

    def trajectory(self, seconds, fps):
        times = np.arange(0.0, seconds + 1e-9, 1.0 / fps)
        states = [self.sample(t) for t in times]
        return times, np.array([s.qpos for s in states]), np.array([s.qvel for s in states])


def clip_path(name):
    path = Path(name)
    if path.suffix == ".pkl" and path.exists():
        return path
    return MOTION_DIR / f"humanoid_{name}.pkl"
