"""Imitation reward r_I = Σ_k w_k exp(-c_k · err_k), k ∈ {pose, vel, ee, com, root}.

Two presets:
  PAPER     Eq. 5-9 of the paper: r = 0.65 r_p + 0.1 r_v + 0.15 r_e + 0.1 r_c.
  ORIGINAL  DeepMimicCore/scenes/SceneImitate.cpp::CalcRewardImitate, the code behind the paper's
            results: per-joint weights, an extra root term, CoM *velocity*, end effectors in the
            heading frame (see docs/plan.md, "Nagrada: rad vs. originalni kod").

Conventions (see CLAUDE.md, "Ugovori"):
  - Joint list for pose/vel errors: "root" (the free joint's rotation) followed by
    actuated_joints(model) in action order; 13 entries.
  - Ball joints: error angle θ of quat_conj(q_ref) ⊗ q (rotations.quat_angle), contributes θ².
    Hinge joints: (q_ref - q)².
  - Ball joint qvel is a local angular velocity; compare sim and reference components directly.
    Root angular velocity is qvel[3:6] in the root's local frame; rotate it to world with the
    root quaternion (rotations.quat_rotate) before comparing. Root linear velocity qvel[0:3] is world.
  - All functions are pure: they never modify their inputs.
"""
from dataclasses import asdict, dataclass

import numpy as np

from deepmimic.character import actuated_joints
from deepmimic.motion import Kinematics, RefState
from deepmimic.rotations import heading_quat, quat_angle, quat_conj, quat_mul, quat_rotate

TERMS = ("pose", "vel", "ee", "com", "root")

JOINT_DIFF_WEIGHTS = {
    "root": 1.0, "abdomen": 0.5, "neck": 0.3,
    "right_shoulder": 0.3, "right_elbow": 0.2, "left_shoulder": 0.3, "left_elbow": 0.2,
    "right_hip": 0.5, "right_knee": 0.3, "right_ankle": 0.2,
    "left_hip": 0.5, "left_knee": 0.3, "left_ankle": 0.2,
}
"""DiffWeight from data/characters/humanoid3d.txt (wrists have weight 0 and no joint in our model)."""


@dataclass(frozen=True)
class RewardConfig:
    weights: dict
    scales: dict
    joint_weights: bool
    """False: every joint has weight 1 (paper's plain Σ_j). True: JOINT_DIFF_WEIGHTS normalized to sum 1."""
    com_term: str
    """"pos": ||p̂_c - p_c||² (paper). "vel": 0.1 · ||v̂_c - v_c||² (original)."""
    ee_frame: str
    """"world": world positions (paper). "heading": horizontal offset from the root expressed in the
    root's heading frame, plus absolute height above the floor (original)."""


PAPER = RewardConfig(
    weights=dict(pose=0.65, vel=0.10, ee=0.15, com=0.10, root=0.0),
    scales=dict(pose=2.0, vel=0.1, ee=40.0, com=10.0, root=5.0),
    joint_weights=False, com_term="pos", ee_frame="world",
)
ORIGINAL = RewardConfig(
    weights=dict(pose=0.50, vel=0.05, ee=0.15, com=0.10, root=0.20),
    scales=dict(pose=2.0, vel=0.1, ee=10.0, com=10.0, root=5.0),
    joint_weights=True, com_term="vel", ee_frame="heading",
)
PRESETS = {"paper": PAPER, "original": ORIGINAL}


@dataclass
class RewardTerms:
    """Each term is exp(-c_k · err_k) ∈ (0, 1]; total = Σ_k w_k · term_k."""
    pose: float
    vel: float
    ee: float
    com: float
    root: float
    total: float

    def as_dict(self):
        return asdict(self)


class ImitationReward:
    def __init__(self, model, config=PAPER):
        self.config = config
        self.joints = actuated_joints(model)
        self.joint_weights = self._joint_weights()
        self._build_indices()

    def _build_indices(self):
        """Index arrays so that pose and velocity errors are computed in a few vectorized calls.
        Ball entries include the root rotation (qpos[3:7]) as the first row; weights follow joint_weights."""
        ball = [j for j in self.joints if j.kind == "ball"]
        hinge = [j for j in self.joints if j.kind == "hinge"]
        weight = dict(zip(["root"] + [j.name for j in self.joints], self.joint_weights))

        self._ball_quat_idx = np.array([np.arange(3, 7)] + [np.arange(j.qposadr, j.qposadr + 4) for j in ball])
        self._ball_quat_w = np.array([weight["root"]] + [weight[j.name] for j in ball])
        self._ball_vel_idx = np.array([np.arange(j.dofadr, j.dofadr + 3) for j in ball])
        self._ball_vel_w = np.array([weight[j.name] for j in ball])
        self._hinge_pos_idx = np.array([j.qposadr for j in hinge])
        self._hinge_vel_idx = np.array([j.dofadr for j in hinge])
        self._hinge_w = np.array([weight[j.name] for j in hinge])

    @staticmethod
    def _root_angvel_world(qpos, qvel):
        """The free joint's angular velocity qvel[3:6] is in the root's local frame."""
        return quat_rotate(qpos[3:7], qvel[3:6])

    def _joint_weights(self):
        """np.ndarray (13,): weight per entry of ["root", *joint names], per config.joint_weights."""
        names = ["root"] + [j.name for j in self.joints]
        if not self.config.joint_weights:
            return np.ones(len(names))
        w = np.array([JOINT_DIFF_WEIGHTS[n] for n in names])
        return w / w.sum()

    def pose_error(self, qpos, ref_qpos):
        """Σ_j w_j · θ_j² over root rotation and all actuated joints (root position excluded)."""
        q, r = qpos[self._ball_quat_idx], ref_qpos[self._ball_quat_idx]
        theta = quat_angle(quat_mul(quat_conj(r), q))
        dh = qpos[self._hinge_pos_idx] - ref_qpos[self._hinge_pos_idx]
        return float(self._ball_quat_w @ theta**2 + self._hinge_w @ dh**2)

    def velocity_error(self, qpos, qvel, ref_qpos, ref_qvel):
        """Σ_j w_j · ||ω̂_j - ω_j||² over root angular velocity (world frame) and all actuated joints."""
        root = self._root_angvel_world(qpos, qvel) - self._root_angvel_world(ref_qpos, ref_qvel)
        dball = qvel[self._ball_vel_idx] - ref_qvel[self._ball_vel_idx]
        dhinge = qvel[self._hinge_vel_idx] - ref_qvel[self._hinge_vel_idx]
        return float(self.joint_weights[0] * (root @ root)
                     + self._ball_vel_w @ np.sum(dball**2, axis=-1) + self._hinge_w @ dhinge**2)

    def _ee_positions(self, qpos, kin):
        """(4, 3) end effector positions in the frame given by config.ee_frame."""
        if self.config.ee_frame == "world":
            return kin.ee_pos
        local = quat_rotate(quat_conj(heading_quat(qpos[3:7])), kin.ee_pos - qpos[:3])
        local[:, 2] = kin.ee_pos[:, 2]
        return local

    def end_effector_error(self, qpos, kin: Kinematics, ref_qpos, ref_kin: Kinematics):
        """Σ_e ||p̂_e - p_e||² over the 4 end effectors, positions per config.ee_frame.
        "heading": p = R_h(q_root)ᵀ · (p_e - p_root) with its z replaced by p_e[z] (floor at z = 0);
        each character uses its own root and heading (rotations.heading_quat)."""
        d = self._ee_positions(ref_qpos, ref_kin) - self._ee_positions(qpos, kin)
        return float(np.sum(d * d))

    def com_error(self, kin: Kinematics, ref_kin: Kinematics):
        """Per config.com_term, from Kinematics.com or Kinematics.com_vel (world frame)."""
        if self.config.com_term == "pos":
            d = ref_kin.com - kin.com
            return float(d @ d)
        d = ref_kin.com_vel - kin.com_vel
        return float(0.1 * (d @ d))

    def root_error(self, qpos, qvel, ref_qpos, ref_qvel):
        """Original only: ||Δp_root||² + 0.1 θ_root² + 0.01 ||Δv_root||² + 0.001 ||Δω_root||² (world frame)."""
        dp = qpos[:3] - ref_qpos[:3]
        theta = quat_angle(quat_mul(quat_conj(ref_qpos[3:7]), qpos[3:7]))
        dv = qvel[:3] - ref_qvel[:3]
        dw = self._root_angvel_world(qpos, qvel) - self._root_angvel_world(ref_qpos, ref_qvel)
        return float(dp @ dp + 0.1 * theta**2 + 0.01 * (dv @ dv) + 0.001 * (dw @ dw))

    def __call__(self, qpos, qvel, kin: Kinematics, ref: RefState, ref_kin: Kinematics) -> RewardTerms:
        """Simulated state (qpos, qvel, kin) against the reference at the same time (ref, ref_kin)."""
        errors = dict(
            pose=self.pose_error(qpos, ref.qpos),
            vel=self.velocity_error(qpos, qvel, ref.qpos, ref.qvel),
            ee=self.end_effector_error(qpos, kin, ref.qpos, ref_kin),
            com=self.com_error(kin, ref_kin),
            root=self.root_error(qpos, qvel, ref.qpos, ref.qvel),
        )
        cfg = self.config
        terms = {k: float(np.exp(-cfg.scales[k] * errors[k])) for k in TERMS}
        total = sum(cfg.weights[k] * terms[k] for k in TERMS)
        return RewardTerms(**terms, total=total)
