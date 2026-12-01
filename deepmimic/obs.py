"""Policy observation, as in the original (DeepMimicCore/sim/CtController.cpp, BuildStatePose/BuildStateVel).

Everything is expressed in the root's heading frame (yaw of the pelvis x axis, origin under the pelvis):
  root height (1)
  per body: center of mass position relative to the root (3), orientation as tangent (local x axis)
            and normal (local z axis) (6), linear velocity of the center of mass (3), angular velocity (3)
  phase φ ∈ [0, 1) (1)
Body positions and velocities are taken at the body's center of mass, like the original rigid body parts.
Requires up-to-date kinematics and com-based velocities in `data` (KinematicsProbe has run on it).
"""
import numpy as np

from deepmimic.mjutil import body_ids
from deepmimic.motion import ROOT_BODY
from deepmimic.rotations import heading_angle


class ObservationBuilder:
    def __init__(self, model):
        self.bodies = np.arange(1, model.nbody)
        self.root = int(body_ids(model, [ROOT_BODY])[0])
        self.tree_root = int(model.body_rootid[self.root])
        self.size = 1 + 15 * len(self.bodies) + 1

    def heading_rotation(self, data):
        """3x3 matrix mapping world vectors into the heading frame."""
        yaw = float(heading_angle(data.xquat[self.root]))
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])

    def __call__(self, data, phase):
        b = self.bodies
        rot = self.heading_rotation(data)
        root_pos = data.xpos[self.root]

        com = data.xipos[b]
        pos = (com - root_pos) @ rot.T
        frames = rot @ data.xmat[b].reshape(-1, 3, 3)
        tangent, normal = frames[:, :, 0], frames[:, :, 2]

        cvel = data.cvel[b]
        ang = cvel[:, :3]
        lin = cvel[:, 3:] + np.cross(ang, com - data.subtree_com[self.tree_root])

        return np.concatenate([
            [root_pos[2]],
            np.concatenate([pos, tangent, normal, lin @ rot.T, ang @ rot.T], axis=1).ravel(),
            [phase],
        ]).astype(np.float32)
