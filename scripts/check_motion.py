"""P2 check: loads reference clips, validates cycles and velocities, checks floor contact, exports trajectories.

Usage: ./run.sh python scripts/check_motion.py [clip ...]   (default: backflip walk)
Exports debug/<clip>_ref.npz (two cycles at 30 fps, with qvel) for tools/simtool.py render/view.
"""
import argparse

import mujoco
import numpy as np

from deepmimic.character import OUTPUT_XML
from deepmimic.mjutil import geom_extent_z
from deepmimic.motion import MotionClip, clip_path
from deepmimic.rotations import quat_angle, quat_conj, quat_mul

EXPORT_FPS = 30
CHECK_HZ = 600


def pose_distance(model, clip, qa, qb):
    """Largest joint rotation difference [deg] with its joint name, and root position difference [m]."""
    angles = {"root": quat_angle(quat_mul(quat_conj(qa[3:7]), qb[3:7]))}
    for j in clip.joints:
        if j.kind == "ball":
            sl = slice(j.qposadr, j.qposadr + 4)
            angles[j.name] = quat_angle(quat_mul(quat_conj(qa[sl]), qb[sl]))
        else:
            angles[j.name] = abs(qa[j.qposadr] - qb[j.qposadr])
    worst = max(angles, key=angles.get)
    return float(np.degrees(angles[worst])), worst, float(np.linalg.norm(qa[:3] - qb[:3]))


def velocity_consistency(model, clip, seconds):
    """Integrating qvel(t) over dt must land on qpos(t+dt): returns the median and max error ratio."""
    dt = 1.0 / CHECK_HZ
    errors, magnitudes = [], []
    for t in np.arange(0.0, seconds, dt):
        a, b = clip.sample(t), clip.sample(t + dt)
        predicted = a.qpos.copy()
        mujoco.mj_integratePos(model, predicted, a.qvel, dt)
        diff = np.zeros(model.nv)
        mujoco.mj_differentiatePos(model, diff, dt, predicted, b.qpos)
        errors.append(np.linalg.norm(diff))
        magnitudes.append(np.linalg.norm(a.qvel))
    ratio = np.array(errors) / np.maximum(np.array(magnitudes), 1e-6)
    return float(np.median(ratio)), float(ratio.max())


def check_clip(model, name):
    clip = MotionClip(model, clip_path(name))
    print(f"\n=== {clip.name}: {clip.num_frames} frames @ {clip.fps:g} fps, duration {clip.duration:.3f} s, "
          f"loop={'wrap' if clip.wrap else 'clamp'}")
    print(f"  root offset per cycle: {np.round(clip.cycle_offset, 3)} m")
    first, last = clip.frame_qpos[0].copy(), clip.frame_qpos[-1].copy()
    last[:3] -= clip.cycle_offset
    ang, joint, pos = pose_distance(model, clip, first, last)
    print(f"  last frame vs first frame (after offset): max rotation diff {ang:.2f}° ({joint}), root diff {pos * 100:.1f} cm")

    root_speed = np.linalg.norm(clip.interval_qvel[:, :3], axis=1)
    root_spin = np.linalg.norm(clip.interval_qvel[:, 3:6], axis=1)
    print(f"  root speed max {root_speed.max():.2f} m/s, root angular speed max {root_spin.max():.2f} rad/s, "
          f"max |joint vel| {np.abs(clip.interval_qvel[:, 6:]).max():.2f} rad/s")

    if clip.wrap:
        eps = 1e-6
        a, b = clip.sample(clip.duration - eps), clip.sample(clip.duration + eps)
        ang, joint, pos = pose_distance(model, clip, a.qpos, b.qpos)
        print(f"  cycle boundary continuity: rotation jump {ang:.3f}° ({joint}), root jump {pos * 1000:.2f} mm, "
              f"cycles {a.cycle}->{b.cycle}, phase {a.phase:.3f}->{b.phase:.3f}")

    med, worst = velocity_consistency(model, clip, 2.0 * clip.duration)
    print(f"  velocity consistency |integrate(qpos, qvel, dt) - qpos(t+dt)| / |qvel|: median {med:.2e}, max {worst:.2e}"
          f" (max is at frame boundaries, where the piecewise-constant velocity switches)")

    data = mujoco.MjData(model)
    times, qpos, qvel = clip.trajectory(2.0 * clip.duration if clip.wrap else clip.duration, EXPORT_FPS)
    lowest = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        lowest.append(geom_extent_z(model, data)[0])
    lowest = np.array(lowest)
    print(f"  lowest body point over time: min {lowest.min() * 100:.1f} cm, max {lowest.max() * 100:.1f} cm "
          f"(negative = penetrates the floor)")

    kin = clip.kinematics(qpos[0])
    print(f"  t=0: CoM {np.round(kin.com, 3)}, end effectors z {np.round(kin.ee_pos[:, 2], 3)}")
    out = f"debug/{clip.name.removeprefix('humanoid_')}_ref.npz"
    np.savez(out, qpos=qpos, qvel=qvel, fps=float(EXPORT_FPS))
    print(f"  exported: {out} ({len(qpos)} frames @ {EXPORT_FPS} fps)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="*", default=["backflip", "walk"])
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(OUTPUT_XML))
    for name in args.clips:
        check_clip(model, name)


if __name__ == "__main__":
    main()
