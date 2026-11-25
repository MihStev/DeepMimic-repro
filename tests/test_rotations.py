"""Checks deepmimic.rotations against MuJoCo reference functions. Run: ./run.sh python tests/test_rotations.py"""
import mujoco
import numpy as np

from deepmimic.rotations import (heading_angle, heading_quat, quat_angle, quat_conj, quat_from_expmap,
                                 quat_from_yaw, quat_mul, quat_rotate, quat_slerp, quat_to_expmap)

rng = np.random.default_rng(0)
N = 1000


def random_quats(n):
    return quat_from_expmap(rng.uniform(-np.pi, np.pi, (n, 3)) * 0.99)


def test_mul_matches_mujoco():
    a, b = random_quats(N), random_quats(N)
    ours = quat_mul(a, b)
    ref = np.zeros(4)
    for i in range(N):
        mujoco.mju_mulQuat(ref, a[i], b[i])
        assert np.allclose(ours[i], ref, atol=1e-12)


def test_expmap_roundtrip():
    v = rng.normal(size=(N, 3))
    v *= rng.uniform(0, np.pi * 0.999, (N, 1)) / np.linalg.norm(v, axis=1, keepdims=True)
    assert np.allclose(quat_to_expmap(quat_from_expmap(v)), v, atol=1e-9)
    assert np.allclose(quat_to_expmap(quat_from_expmap(np.zeros((1, 3)))), 0)


def test_pd_error_matches_subquat():
    """The PD error log(q⁻¹ q*) must equal mju_subQuat(q*, q): a rotation in the local frame of q."""
    q, target = random_quats(N), random_quats(N)
    ours = quat_to_expmap(quat_mul(quat_conj(q), target))
    ref = np.zeros(3)
    for i in range(N):
        mujoco.mju_subQuat(ref, target[i], q[i])
        assert np.allclose(ours[i], ref, atol=1e-9)


def test_rotate_and_angle():
    q = random_quats(N)
    v = rng.normal(size=(N, 3))
    ref = np.zeros(3)
    for i in range(N):
        mujoco.mju_rotVecQuat(ref, v[i], q[i])
        assert np.allclose(quat_rotate(q[i], v[i]), ref, atol=1e-12)
    assert np.allclose(quat_angle(q), np.linalg.norm(quat_to_expmap(q), axis=1), atol=1e-6)


def test_slerp():
    a, b = random_quats(N), random_quats(N)
    assert np.allclose(quat_slerp(a, b, 0.0), a, atol=1e-9)
    end = quat_slerp(a, b, 1.0)
    assert np.allclose(np.abs(np.sum(end * b, axis=-1)), 1.0, atol=1e-9)
    mid = quat_slerp(a, b, 0.5)
    d1 = quat_angle(quat_mul(quat_conj(a), mid))
    d2 = quat_angle(quat_mul(quat_conj(mid), b))
    assert np.allclose(d1, d2, atol=1e-9)
    assert np.allclose(np.linalg.norm(mid, axis=-1), 1.0, atol=1e-12)


def test_heading():
    yaw = rng.uniform(-np.pi, np.pi, N)
    zero = np.zeros(N)
    pitch = quat_from_expmap(np.stack([zero, rng.uniform(-1.4, 1.4, N), zero], -1))
    roll = quat_from_expmap(np.stack([rng.uniform(-np.pi, np.pi, N), zero, zero], -1))
    q = quat_mul(quat_from_yaw(yaw), quat_mul(pitch, roll))
    assert np.allclose(np.cos(heading_angle(q) - yaw), 1.0, atol=1e-9)
    local = quat_mul(quat_conj(heading_quat(q)), q)
    assert np.allclose(np.cos(heading_angle(local)), 1.0, atol=1e-9)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
