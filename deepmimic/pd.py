"""Joint PD control (decision D1 a).

ball:  τ = kp · log(q⁻¹ q*)   (rotation vector in the child's local frame, the frame of ball dofs)
hinge: τ = kp · (θ* − θ)
The −kd·ω term is not computed here: it is the joint damping in the model, which `implicitfast`
integrates implicitly. Torque limits are enforced by MuJoCo through the motors' `forcerange`.
"""
import numpy as np

from deepmimic.character import actuated_joints
from deepmimic.rotations import quat_conj, quat_from_expmap, quat_mul, quat_to_expmap


class PDController:
    def __init__(self, model, kp_scale=1.0):
        self.joints = actuated_joints(model)
        ball = [j for j in self.joints if j.kind == "ball"]
        hinge = [j for j in self.joints if j.kind == "hinge"]
        self.num_dof = sum(j.ndof for j in self.joints)

        self._ball_qpos = np.array([j.qposadr + np.arange(4) for j in ball])
        self._ball_act = np.array([j.actuators for j in ball])
        self._ball_dof = np.array([np.arange(j.dof_slice.start, j.dof_slice.stop) for j in ball])
        self._ball_kp = kp_scale * np.array([[j.kp] for j in ball])

        self._hinge_qpos = np.array([j.qposadr for j in hinge])
        self._hinge_act = np.array([j.actuators[0] for j in hinge])
        self._hinge_dof = np.array([j.dof_slice.start for j in hinge])
        self._hinge_kp = kp_scale * np.array([j.kp for j in hinge])

        self.set_target(np.zeros(self.num_dof))

    def set_target(self, dof):
        """dof: (28,) in joint order; exp-map (3) per ball joint, angle (1) per hinge."""
        dof = np.asarray(dof, dtype=np.float64)
        self._target_quat = quat_from_expmap(dof[self._ball_dof])
        self._target_angle = dof[self._hinge_dof]

    def apply(self, data):
        q = data.qpos[self._ball_qpos]
        err = quat_to_expmap(quat_mul(quat_conj(q), self._target_quat))
        data.ctrl[self._ball_act] = self._ball_kp * err
        data.ctrl[self._hinge_act] = self._hinge_kp * (self._target_angle - data.qpos[self._hinge_qpos])
