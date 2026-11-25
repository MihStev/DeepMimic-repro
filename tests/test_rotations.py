"""Provera deepmimic.rotations prema MuJoCo referentnim funkcijama. Pokretanje: ./run.sh python tests/test_rotations.py"""
import mujoco
import numpy as np

from deepmimic.rotations import quat_angle, quat_conj, quat_from_expmap, quat_mul, quat_rotate, quat_to_expmap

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
    v *= (rng.uniform(0, np.pi * 0.999, (N, 1)) / np.linalg.norm(v, axis=1, keepdims=True))
    assert np.allclose(quat_to_expmap(quat_from_expmap(v)), v, atol=1e-9)
    assert np.allclose(quat_to_expmap(quat_from_expmap(np.zeros((1, 3)))), 0)


def test_pd_error_matches_subquat():
    """PD greška log(q⁻¹ q*) mora da bude isto što i mju_subQuat(q*, q): rotacija u lokalnom okviru q."""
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"OK  {name}")
