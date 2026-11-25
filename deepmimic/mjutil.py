"""MuJoCo helpers shared by the package and the tools."""
import mujoco
import numpy as np


def geom_extent_z(model, data):
    """z range of all geoms outside the world body (local AABBs rotated into the world frame)."""
    geoms = np.flatnonzero(model.geom_bodyid > 0)
    if geoms.size == 0:
        return 0.0, 0.0
    center_local = model.geom_aabb[geoms, :3]
    half_local = model.geom_aabb[geoms, 3:]
    rot_z = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :]
    center_z = data.geom_xpos[geoms, 2] + np.einsum("ij,ij->i", rot_z, center_local)
    half_z = np.einsum("ij,ij->i", np.abs(rot_z), half_local)
    return float((center_z - half_z).min()), float((center_z + half_z).max())


def name_of(model, objtype, idx):
    return mujoco.mj_id2name(model, objtype, idx)


def body_ids(model, names):
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]
    missing = [n for n, i in zip(names, ids) if i < 0]
    if missing:
        raise ValueError(f"unknown bodies: {missing}")
    return np.array(ids)
