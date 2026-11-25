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

    def _joint_weights(self):
        """np.ndarray (13,): weight per entry of ["root", *joint names], per config.joint_weights."""
        raise NotImplementedError

    def pose_error(self, qpos, ref_qpos):
        """Σ_j w_j · θ_j² over root rotation and all actuated joints (root position excluded)."""
        raise NotImplementedError

    def velocity_error(self, qpos, qvel, ref_qpos, ref_qvel):
        """Σ_j w_j · ||ω̂_j - ω_j||² over root angular velocity (world frame) and all actuated joints."""
        raise NotImplementedError

    def end_effector_error(self, qpos, kin: Kinematics, ref_qpos, ref_kin: Kinematics):
        """Σ_e ||p̂_e - p_e||² over the 4 end effectors, positions per config.ee_frame.
        "heading": p = R_h(q_root)ᵀ · (p_e - p_root) with its z replaced by p_e[z] (floor at z = 0);
        each character uses its own root and heading (rotations.heading_quat)."""
        raise NotImplementedError

    def com_error(self, kin: Kinematics, ref_kin: Kinematics):
        """Per config.com_term, from Kinematics.com or Kinematics.com_vel (world frame)."""
        raise NotImplementedError

    def root_error(self, qpos, qvel, ref_qpos, ref_qvel):
        """Original only: ||Δp_root||² + 0.1 θ_root² + 0.01 ||Δv_root||² + 0.001 ||Δω_root||² (world frame)."""
        raise NotImplementedError

    def __call__(self, qpos, qvel, kin: Kinematics, ref: RefState, ref_kin: Kinematics) -> RewardTerms:
        """Simulated state (qpos, qvel, kin) against the reference at the same time (ref, ref_kin)."""
        raise NotImplementedError
