"""Quaternions (w, x, y, z) and exp-maps (rotation vectors), vectorized over the last axis."""
import numpy as np

_EPS = 1e-9


def quat_mul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), dtype=np.result_type(a, b, np.float64))
    out[..., 0] = aw * bw - ax * bx - ay * by - az * bz
    out[..., 1] = aw * bx + ax * bw + ay * bz - az * by
    out[..., 2] = aw * by - ax * bz + ay * bw + az * bx
    out[..., 3] = aw * bz + ax * by - ay * bx + az * bw
    return out


def quat_conj(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_from_expmap(v):
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    half = 0.5 * angle
    scale = np.where(angle > _EPS, np.sin(half) / np.maximum(angle, _EPS), 0.5 - angle**2 / 48.0)
    return np.concatenate([np.cos(half), v * scale], axis=-1)


def quat_to_expmap(q):
    """Shortest rotation: the quaternion is flipped to w >= 0 first, so the angle is in [0, π]."""
    q = np.where(q[..., :1] < 0, -q, q)
    w = np.clip(q[..., :1], -1.0, 1.0)
    xyz = q[..., 1:]
    sin_half = np.linalg.norm(xyz, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(sin_half, w)
    scale = np.where(sin_half > _EPS, angle / np.maximum(sin_half, _EPS), 2.0)
    return xyz * scale


def quat_angle(q):
    """Rotation angle in [0, π]; the paper's q1 ⊖ q2 is quat_angle(quat_mul(quat_conj(q2), q1))."""
    w = np.abs(np.clip(q[..., 0], -1.0, 1.0))
    return 2.0 * np.arccos(w)


def quat_rotate(q, v):
    qv = np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], axis=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def quat_slerp(a, b, t):
    """Spherical interpolation along the shorter arc; t broadcasts against the leading axes."""
    t = np.asarray(t, dtype=np.float64)[..., None]
    b = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -b, b)
    delta = quat_to_expmap(quat_mul(quat_conj(a), b))
    return quat_mul(a, quat_from_expmap(delta * t))


def heading_angle(q):
    """Yaw of the rotated x axis in the ground (xy) plane. Undefined when that axis is vertical
    (e.g. mid backflip); the original has the same singularity."""
    x_axis = quat_rotate(q, np.broadcast_to([1.0, 0.0, 0.0], np.shape(q)[:-1] + (3,)))
    return np.arctan2(x_axis[..., 1], x_axis[..., 0])


def quat_from_yaw(yaw):
    half = 0.5 * np.asarray(yaw, dtype=np.float64)
    zero = np.zeros_like(half)
    return np.stack([np.cos(half), zero, zero, np.sin(half)], axis=-1)


def heading_quat(q):
    """Rotation about world z by the heading of q; quat_conj of it maps world vectors into the heading frame."""
    return quat_from_yaw(heading_angle(q))


def quat_make_continuous(q):
    """Flip signs along axis 0 so consecutive quaternions lie in the same hemisphere."""
    q = np.array(q, dtype=np.float64)
    for i in range(1, len(q)):
        flip = np.sum(q[i] * q[i - 1], axis=-1, keepdims=True) < 0
        q[i] = np.where(flip, -q[i], q[i])
    return q
