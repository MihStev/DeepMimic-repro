"""Inspection and debugging tool for MuJoCo scenes.

Subcommands:
  info    model summary (masses, height, joints, actuators)
  render  trajectory (.npz with qpos) or a single state -> PNG frame grid or MP4
  scene   set a state, optionally hold the pose, push a body, simulate, export the trajectory
  view    interactive MuJoCo window (WSLg), physics or trajectory playback

Trajectory format (.npz): qpos (T, nq), optional qvel (T, nv) and fps (scalar, default 30).
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from deepmimic.mjutil import geom_extent_z as body_geom_extent_z

JOINT_TYPES = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}


def load_model(path):
    return mujoco.MjModel.from_xml_path(str(path))


def new_data(model):
    """Initial state is keyframe 0 if the model has one (e.g. 'stand' in humanoid3d.xml), else qpos0."""
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    return data


def load_traj(path, model):
    data = np.load(path)
    qpos = np.atleast_2d(data["qpos"])
    if qpos.shape[1] != model.nq:
        raise SystemExit(f"{path}: qpos has {qpos.shape[1]} columns, model.nq = {model.nq}")
    qvel = data["qvel"] if "qvel" in data else None
    fps = float(data["fps"]) if "fps" in data else 30.0
    return qpos, qvel, fps


def save_traj(path, qpos, fps, qvel=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"qpos": np.asarray(qpos), "fps": np.float64(fps)}
    if qvel is not None:
        arrays["qvel"] = np.asarray(qvel)
    np.savez(path, **arrays)
    return path


def obj_name(model, objtype, idx):
    return mujoco.mj_id2name(model, objtype, idx) or f"#{idx}"


def obj_id(model, objtype, name):
    idx = mujoco.mj_name2id(model, objtype, name)
    if idx < 0:
        raise SystemExit(f"No object named '{name}' ({objtype.name})")
    return idx


def root_free_joint(model):
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            return j
    return None


def model_summary(model, data):
    mujoco.mj_forward(model, data)
    zmin, zmax = body_geom_extent_z(model, data)
    bodies = [
        {
            "id": b,
            "name": obj_name(model, mujoco.mjtObj.mjOBJ_BODY, b),
            "parent": obj_name(model, mujoco.mjtObj.mjOBJ_BODY, model.body_parentid[b]),
            "mass": round(float(model.body_mass[b]), 4),
            "pos": np.round(data.xpos[b], 4).tolist(),
        }
        for b in range(1, model.nbody)
    ]
    joints = []
    for j in range(model.njnt):
        entry = {
            "name": obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, j),
            "type": JOINT_TYPES[int(model.jnt_type[j])],
            "body": obj_name(model, mujoco.mjtObj.mjOBJ_BODY, model.jnt_bodyid[j]),
            "qposadr": int(model.jnt_qposadr[j]),
            "dofadr": int(model.jnt_dofadr[j]),
        }
        if model.jnt_limited[j]:
            entry["range"] = np.round(model.jnt_range[j], 4).tolist()
        joints.append(entry)
    actuators = []
    for a in range(model.nu):
        entry = {"name": obj_name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a)}
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            entry["joint"] = obj_name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
        entry["kp"] = float(model.actuator_gainprm[a, 0])
        entry["kv"] = float(-model.actuator_biasprm[a, 2])
        if model.actuator_forcelimited[a]:
            entry["forcerange"] = model.actuator_forcerange[a].tolist()
        if model.actuator_ctrllimited[a]:
            entry["ctrlrange"] = np.round(model.actuator_ctrlrange[a], 4).tolist()
        actuators.append(entry)
    return {
        "nq": model.nq,
        "nv": model.nv,
        "nu": model.nu,
        "nbody": model.nbody - 1,
        "ngeom": model.ngeom,
        "timestep": model.opt.timestep,
        "integrator": mujoco.mjtIntegrator(model.opt.integrator).name,
        "gravity": model.opt.gravity.tolist(),
        "total_mass": round(float(model.body_mass.sum()), 4),
        "height_approx": round(zmax - zmin, 4),
        "z_range": [round(zmin, 4), round(zmax, 4)],
        "bodies": bodies,
        "joints": joints,
        "actuators": actuators,
    }


def print_summary(s):
    print(f"nq={s['nq']} nv={s['nv']} nu={s['nu']} bodies={s['nbody']} geoms={s['ngeom']}")
    print(f"timestep={s['timestep']} integrator={s['integrator']} gravity={s['gravity']}")
    print(f"total mass={s['total_mass']} kg   height≈{s['height_approx']} m   z∈{s['z_range']}")
    print("\nBODIES (name, parent, mass, world position)")
    for b in s["bodies"]:
        print(f"  {b['id']:2d} {b['name']:18s} <- {b['parent']:18s} {b['mass']:7.3f}  {b['pos']}")
    print("\nJOINTS (name, type, body, qposadr, range)")
    for j in s["joints"]:
        print(f"  {j['name']:22s} {j['type']:6s} {j['body']:18s} q[{j['qposadr']}] {j.get('range', '')}")
    if s["actuators"]:
        print("\nACTUATORS (name, joint, kp, kv, forcerange)")
        for a in s["actuators"]:
            print(f"  {a['name']:22s} {a.get('joint', '-'):22s} kp={a['kp']:<8g} kv={a['kv']:<8g} {a.get('forcerange', '')}")


def cmd_info(args):
    model = load_model(args.model)
    data = new_data(model)
    if args.traj:
        qpos, _, _ = load_traj(args.traj, model)
        data.qpos[:] = qpos[args.frame]
    summary = model_summary(model, data)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print_summary(summary)


def make_camera(model, args):
    cam = mujoco.MjvCamera()
    track = args.track
    if track is None:
        free = root_free_joint(model)
        track = model.jnt_bodyid[free] if free is not None else 0
    elif not str(track).isdigit():
        track = obj_id(model, mujoco.mjtObj.mjOBJ_BODY, track)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = int(track)
    cam.distance = args.distance
    cam.azimuth = args.azimuth
    cam.elevation = args.elevation
    return cam


def render_states(model, qpos_seq, args):
    data = new_data(model)
    cam = make_camera(model, args)
    frames = []
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.width)
    model.vis.global_.offheight = max(model.vis.global_.offheight, args.height)
    with mujoco.Renderer(model, args.height, args.width) as renderer:
        for q in qpos_seq:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            frames.append(renderer.render().copy())
    return frames


def save_grid(frames, labels, out, cols):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = min(cols, len(frames))
    rows = int(np.ceil(len(frames) / cols))
    h, w = frames[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, figsize=(cols * w / 100, rows * (h / 100 + 0.3)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, label in zip(axes.flat, frames, labels):
        ax.imshow(img)
        ax.set_title(label, fontsize=9)
    fig.tight_layout(pad=0.2)
    fig.savefig(out, dpi=100)
    plt.close(fig)


def cmd_render(args):
    model = load_model(args.model)
    if args.traj:
        qpos, _, fps = load_traj(args.traj, model)
    else:
        data = new_data(model)
        qpos, fps = data.qpos[None].copy(), 30.0
    if args.ref:
        ref_model = load_model(args.ref_model or args.model)
        ref_qpos, _, _ = load_traj(args.ref, ref_model)
        n = min(len(qpos), len(ref_qpos))
        qpos, ref_qpos = qpos[:n], ref_qpos[:n]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.video:
        step = max(1, int(round(fps / args.video_fps)))
        idx = np.arange(0, len(qpos), step)
    else:
        idx = np.unique(np.linspace(0, len(qpos) - 1, min(args.frames, len(qpos))).round().astype(int))

    frames = render_states(model, qpos[idx], args)
    if args.ref:
        ref_frames = render_states(ref_model, ref_qpos[idx], args)
        frames = [np.concatenate([a, b], axis=1) for a, b in zip(frames, ref_frames)]

    if args.video:
        import imageio.v2 as imageio

        imageio.mimwrite(out, frames, fps=fps / step, macro_block_size=1, quality=9)
    else:
        save_grid(frames, [f"#{i}  t={i / fps:.2f}s" for i in idx], out, args.cols)
    print(f"saved: {out}  ({len(frames)} frames{', left=sim right=ref' if args.ref else ''})")


def parse_set(model, data, assignments):
    for item in assignments:
        name, value = item.split("=", 1)
        j = obj_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        adr = model.jnt_qposadr[j]
        vals = [float(v) for v in value.split(",")]
        data.qpos[adr : adr + len(vals)] = vals


def hold_pose_ctrl(model, data):
    for a in range(model.nu):
        if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
            data.ctrl[a] = data.qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]]


def contact_pairs(model, data):
    pairs = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        pairs.append(
            (
                obj_name(model, mujoco.mjtObj.mjOBJ_BODY, b1),
                obj_name(model, mujoco.mjtObj.mjOBJ_BODY, b2),
                round(float(c.dist), 4),
            )
        )
    return pairs


def cmd_scene(args):
    model = load_model(args.model)
    data = new_data(model)
    if args.traj:
        qpos, qvel, _ = load_traj(args.traj, model)
        data.qpos[:] = qpos[args.frame]
        if qvel is not None and args.with_vel:
            data.qvel[:] = qvel[args.frame]
    parse_set(model, data, args.set)
    if args.lift is not None:
        free = root_free_joint(model)
        mujoco.mj_forward(model, data)
        zmin, _ = body_geom_extent_z(model, data)
        data.qpos[model.jnt_qposadr[free] + 2] += args.lift - zmin
    mujoco.mj_forward(model, data)
    if args.hold:
        hold_pose_ctrl(model, data)

    push = None
    if args.push:
        body, force, start, dur = args.push.split(":")
        push = (obj_id(model, mujoco.mjtObj.mjOBJ_BODY, body), np.array([float(f) for f in force.split(",")]), float(start), float(dur))

    free = root_free_joint(model)
    root_z_adr = model.jnt_qposadr[free] + 2 if free is not None else None
    record_every = max(1, int(round(1.0 / (args.fps * model.opt.timestep))))
    traj_q, traj_v, root_z = [data.qpos.copy()], [data.qvel.copy()], []
    n_steps = int(round(args.seconds / model.opt.timestep))
    for k in range(n_steps):
        data.xfrc_applied[:] = 0
        if push and push[2] <= data.time < push[2] + push[3]:
            data.xfrc_applied[push[0], :3] = push[1]
        mujoco.mj_step(model, data)
        if (k + 1) % record_every == 0:
            traj_q.append(data.qpos.copy())
            traj_v.append(data.qvel.copy())
            if root_z_adr is not None:
                root_z.append(float(data.qpos[root_z_adr]))

    print(f"simulated {data.time:.3f}s ({n_steps} steps, dt={model.opt.timestep})")
    if root_z:
        z = np.array(root_z)
        print(f"root height: start={traj_q[0][root_z_adr]:.3f} min={z.min():.3f} max={z.max():.3f} end={z[-1]:.3f}")
    print(f"contacts at the end ({data.ncon}):")
    for b1, b2, dist in contact_pairs(model, data):
        print(f"  {b1} <-> {b2}  dist={dist}")
    warns = [(mujoco.mjtWarning(i).name, int(w.number)) for i, w in enumerate(data.warning) if w.number]
    if warns:
        print("WARNINGS:", warns)
    if args.out:
        path = save_traj(args.out, np.array(traj_q), args.fps, np.array(traj_v))
        print(f"trajectory: {path}  ({len(traj_q)} frames @ {args.fps} fps)")


def cmd_view(args):
    import mujoco.viewer

    model = load_model(args.model)
    data = new_data(model)
    if args.pd:
        from deepmimic.character import stand_dof
        from deepmimic.pd import PDController

        pd = PDController(model)
        pd.set_target(stand_dof(pd.joints))
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                start = time.time()
                for _ in range(10):
                    pd.apply(data)
                    mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0.0, 10 * model.opt.timestep - (time.time() - start)))
        return
    if not args.traj:
        mujoco.viewer.launch(model, data)
        return
    qpos, _, fps = load_traj(args.traj, model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        start = time.time()
        while viewer.is_running():
            i = int((time.time() - start) * fps * args.speed) % len(qpos)
            data.qpos[:] = qpos[i]
            mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1.0 / 120)


def add_camera_args(p):
    p.add_argument("--track", default=None, help="body followed by the camera (name or id); default: root")
    p.add_argument("--distance", type=float, default=4.0)
    p.add_argument("--azimuth", type=float, default=90.0, help="90 = side view")
    p.add_argument("--elevation", type=float, default=-10.0)
    p.add_argument("--width", type=int, default=320)
    p.add_argument("--height", type=int, default=240)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info")
    p.add_argument("--model", required=True)
    p.add_argument("--traj")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("render")
    p.add_argument("--model", required=True)
    p.add_argument("--traj", help="npz with qpos; without it the initial model state is rendered")
    p.add_argument("--ref", help="second trajectory (e.g. mocap reference) shown on the right")
    p.add_argument("--ref-model", help="model for --ref if it differs")
    p.add_argument("--out", default="debug/render.png")
    p.add_argument("--frames", type=int, default=8, help="number of frames in the PNG grid")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--video", action="store_true", help="MP4 instead of a PNG grid")
    p.add_argument("--video-fps", type=float, default=30.0)
    add_camera_args(p)
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("scene")
    p.add_argument("--model", required=True)
    p.add_argument("--traj", help="initial state from a trajectory")
    p.add_argument("--frame", type=int, default=0)
    p.add_argument("--with-vel", action="store_true", help="also take qvel from the trajectory")
    p.add_argument("--set", action="append", default=[], help="joint=value[,value...] (repeatable)")
    p.add_argument("--lift", type=float, help="lift the root so that the lowest point is at this height")
    p.add_argument("--hold", action="store_true", help="position actuators hold the initial pose")
    p.add_argument("--push", help="body:fx,fy,fz:start_s:duration_s")
    p.add_argument("--seconds", type=float, default=2.0)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--out", default="debug/scene.npz", help="output trajectory for rendering")
    p.set_defaults(func=cmd_scene)

    p = sub.add_parser("view")
    p.add_argument("--model", required=True)
    p.add_argument("--traj")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--pd", action="store_true", help="physics with a PD controller holding 'stand' (humanoid3d.xml only)")
    p.set_defaults(func=cmd_view)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
