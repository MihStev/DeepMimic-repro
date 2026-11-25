"""Pomoćne funkcije nad MuJoCo modelom koje dele paket i alati."""
import mujoco
import numpy as np


def geom_extent_z(model, data):
    """Raspon z koordinata svih geometrija van world tela (lokalni AABB-ovi zarotirani u svet)."""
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
