"""Joint PD control (decision D1 a) with a clamped total torque, as the original stable PD.

ball:  τ_pd = kp · log(q⁻¹ q*) − kd · ω   (rotation vector and ω in the child's local frame, the frame of ball dofs)
hinge: τ_pd = kp · (θ* − θ) − kd · θ̇
motor: τ = clip(τ_pd, ±τ_max) + kd · ω

kd is also the joint damping of the model, which `implicitfast` integrates implicitly (−kd · ω at the end of
the step). The explicit +kd·ω cancels it to first order, so the net torque is the clamped PD torque, while an
unclamped joint keeps the implicit (stable) damping. Clamping only the kp term would let the unlimited
damping cancel the motors during fast motions (a backflip push-off reached 0.7 of 3 m/s vertical velocity).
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
        self._ball_dof = np.array([np.arange(j.dof_slice.start, j.dof_slice.stop) for j in ball])
        self._ball_kp = kp_scale * np.array([[j.kp] for j in ball])

        self._hinge_qpos = np.array([j.qposadr for j in hinge])
        self._hinge_dof = np.array([j.dof_slice.start for j in hinge])
        self._hinge_kp = kp_scale * np.array([j.kp for j in hinge])

        self._ball_act = np.array([j.actuators for j in ball])
        self._hinge_act = np.array([j.actuators[0] for j in hinge])
        self._ball_vel = np.array([j.dofadr + np.arange(3) for j in ball])
        self._hinge_vel = np.array([j.dofadr for j in hinge])
        self._ball_kd = model.dof_damping[self._ball_vel]
        self._hinge_kd = model.dof_damping[self._hinge_vel]
        self._ball_tau = np.array([[j.torque_limit] for j in ball])
        self._hinge_tau = np.array([j.torque_limit for j in hinge])

        self.set_target(np.zeros(self.num_dof))

    def set_target(self, dof):
        """dof: (28,) in joint order; exp-map (3) per ball joint, angle (1) per hinge."""
        dof = np.asarray(dof, dtype=np.float64)
        self._target_quat = quat_from_expmap(dof[self._ball_dof])
        self._target_angle = dof[self._hinge_dof]

    def apply(self, data):
        q = data.qpos[self._ball_qpos]
        err = quat_to_expmap(quat_mul(quat_conj(q), self._target_quat))
        damp = self._ball_kd * data.qvel[self._ball_vel]
        data.ctrl[self._ball_act] = np.clip(self._ball_kp * err - damp, -self._ball_tau, self._ball_tau) + damp

        damp = self._hinge_kd * data.qvel[self._hinge_vel]
        pd = self._hinge_kp * (self._target_angle - data.qpos[self._hinge_qpos]) - damp
        data.ctrl[self._hinge_act] = np.clip(pd, -self._hinge_tau, self._hinge_tau) + damp
