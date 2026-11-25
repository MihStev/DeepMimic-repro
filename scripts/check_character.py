"""P1 check: builds assets/humanoid3d.xml, validates its structure, simulates standing with and without PD, measures speed."""
import argparse
import time

import mujoco
import numpy as np

from deepmimic import character
from deepmimic.mjutil import geom_extent_z, name_of
from deepmimic.pd import PDController
from deepmimic.rotations import quat_angle, quat_conj, quat_mul

FPS = 30


def contact_bodies(model, data):
    pairs = set()
    for c in data.contact[: data.ncon]:
        b1 = name_of(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom1])
        b2 = name_of(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[c.geom2])
        pairs.add(tuple(sorted((b1, b2))))
    return sorted(pairs)


def simulate(model, pd, seconds, use_pd):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    q0 = data.qpos.copy()
    every = round(1.0 / (FPS * model.opt.timestep))
    traj, max_err = [q0.copy()], 0.0
    for k in range(round(seconds / model.opt.timestep)):
        if use_pd:
            pd.apply(data)
        mujoco.mj_step(model, data)
        if (k + 1) % every == 0:
            traj.append(data.qpos.copy())
            ball = pd._ball_qpos
            err = quat_angle(quat_mul(quat_conj(data.qpos[ball]), q0[ball]))
            max_err = max(max_err, float(err.max()))
    tilt = float(np.degrees(quat_angle(data.qpos[3:7])))
    return data, np.array(traj), max_err, tilt


def report(name, model, data, traj, max_err, tilt):
    z = traj[:, 2]
    print(f"\n[{name}] pelvis height: start={z[0]:.3f} min={z.min():.3f} end={z[-1]:.3f} m | "
          f"pelvis tilt at end={tilt:.1f}° | max joint error={np.degrees(max_err):.1f}°")
    print(f"  contacts at the end: {contact_bodies(model, data)}")
    warns = [mujoco.mjtWarning(i).name for i, w in enumerate(data.warning) if w.number]
    if warns:
        print(f"  WARNINGS: {warns}")


def benchmark(model, pd, steps=6000):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    t = time.perf_counter()
    for _ in range(steps):
        pd.apply(data)
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t
    substeps = round(1.0 / (FPS * model.opt.timestep))
    print(f"\n[speed] {steps / dt:,.0f} sim steps/s with PD → ~{steps / dt / substeps:,.0f} policy steps/s per process"
          f" ({substeps} substeps per policy step)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3.0)
    args = parser.parse_args()

    path, _ = character.build()
    model = mujoco.MjModel.from_xml_path(str(path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    pd = PDController(model)
    zmin, zmax = geom_extent_z(model, data)
    n_ball = sum(j.kind == "ball" for j in pd.joints)

    print(f"model: {path}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} | PD joints: {len(pd.joints)} ({n_ball} ball, "
          f"{len(pd.joints) - n_ball} hinge) | action dofs={pd.num_dof}")
    print(f"mass={model.body_mass.sum():.2f} kg | height in 'stand'={zmax - zmin:.3f} m (bottom={zmin:.4f}) | "
          f"dt={model.opt.timestep:.6f} s ({1 / model.opt.timestep:.0f} Hz)")
    print(f"contacts in 'stand': {contact_bodies(model, data)}")
    checks = {"nu == 28": model.nu == 28, "action dofs == 28": pd.num_dof == 28, "8 ball joints": n_ball == 8,
              "feet on the floor": abs(zmin) < 1e-3}
    for name, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")

    for name, use_pd in (("PD holds 'stand'", True), ("no PD", False)):
        pd.set_target(character.stand_dof(pd.joints))
        d, traj, max_err, tilt = simulate(model, pd, args.seconds, use_pd)
        report(name, model, d, traj, max_err, tilt)
        out = f"debug/stand_{'pd' if use_pd else 'nopd'}.npz"
        np.savez(out, qpos=traj, fps=float(FPS))
        print(f"  trajectory: {out}")

    pd.set_target(character.stand_dof(pd.joints))
    benchmark(model, pd)


if __name__ == "__main__":
    main()
