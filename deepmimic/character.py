"""MimicKit humanoid -> MuJoCo model for DeepMimic.

The source (`third_party/MimicKit_Data/assets/humanoid/humanoid.xml`) stores every spherical joint
as a hinge triplet `<name>_x/_y/_z` with `stiffness` (kp), `damping` (kd) and `actuatorfrcrange`.
Here each triplet becomes a single `ball` joint (decision D1 a):
  - kd stays as joint damping (`implicitfast` integrates it implicitly),
  - kp and the torque limit are stored in `<custom><numeric name="kp/<joint>">` and `tau/<joint>`,
  - each joint gets unlimited motors (3 for ball, 1 for hinge); `pd.PDController` computes the PD torque
    and clamps the total (kp and kd terms) to the limit, as the original stable PD does.
A floor, a light, simulation options and a 'stand' pose (arms lowered from the T-pose) are added.
"""
import argparse
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from deepmimic.mjutil import geom_extent_z, name_of
from deepmimic.rotations import quat_from_expmap, quat_to_expmap

REPO = Path(__file__).resolve().parents[1]
SOURCE_XML = REPO / "third_party/MimicKit_Data/assets/humanoid/humanoid.xml"
OUTPUT_XML = REPO / "assets/humanoid3d.xml"

SIM_FREQ = 600
STAND_SHOULDER_EXPMAP = {"right_shoulder": (1.5708, 0.0, 0.0), "left_shoulder": (-1.5708, 0.0, 0.0)}
BALL_AXES = (("x", "1 0 0"), ("y", "0 1 0"), ("z", "0 0 1"))


@dataclass(frozen=True)
class JointSpec:
    name: str
    kind: str
    kp: float
    kd: float
    torque_limit: float
    armature: float
    lower: tuple
    upper: tuple


@dataclass(frozen=True)
class ActuatedJoint:
    name: str
    kind: str
    qposadr: int
    dofadr: int
    actuators: tuple
    dof_slice: slice
    kp: float
    torque_limit: float

    @property
    def ndof(self):
        return 3 if self.kind == "ball" else 1


def _fmt(x):
    return f"{x:g}"


def _convert_joints(body):
    joints = body.findall("joint")
    if not joints:
        return None
    first = joints[0]
    gains = {(j.get("stiffness"), j.get("damping"), j.get("armature"), j.get("actuatorfrcrange")) for j in joints}
    if len(gains) != 1:
        raise ValueError(f"{body.get('name')}: joints have different gains {gains}")
    kp, kd = float(first.get("stiffness")), float(first.get("damping"))
    armature = float(first.get("armature", 0.0))
    torque_limit = float(first.get("actuatorfrcrange").split()[1])
    ranges = [tuple(float(x) for x in j.get("range").split()) for j in joints]
    lower, upper = tuple(r[0] for r in ranges), tuple(r[1] for r in ranges)

    if len(joints) == 3:
        names = [j.get("name") for j in joints]
        base = names[0][:-2]
        if names != [f"{base}_x", f"{base}_y", f"{base}_z"]:
            raise ValueError(f"{body.get('name')}: unexpected joint names {names}")
        index = list(body).index(first)
        for j in joints:
            body.remove(j)
        ball = ET.Element("joint", {"name": base, "type": "ball", "limited": "false",
                                    "damping": _fmt(kd), "armature": _fmt(armature)})
        body.insert(index, ball)
        return JointSpec(base, "ball", kp, kd, torque_limit, armature, lower, upper)

    if len(joints) == 1:
        for key in ("stiffness", "actuatorfrcrange"):
            first.attrib.pop(key, None)
        return JointSpec(first.get("name"), "hinge", kp, kd, torque_limit, armature, lower, upper)

    raise ValueError(f"{body.get('name')}: {len(joints)} joints per body are not supported")


def _add_scene(root):
    root.insert(1, ET.Element("option", {"timestep": f"{1.0 / SIM_FREQ:.10g}", "integrator": "implicitfast"}))
    root.insert(2, ET.Element("statistic", {"center": "0 0 0.9", "extent": "2"}))
    visual = ET.Element("visual")
    ET.SubElement(visual, "headlight", {"ambient": ".4 .4 .4", "diffuse": ".6 .6 .6", "specular": "0 0 0"})
    root.insert(3, visual)
    asset = ET.Element("asset")
    ET.SubElement(asset, "texture", {"name": "grid", "type": "2d", "builtin": "checker",
                                     "rgb1": ".2 .3 .4", "rgb2": ".3 .4 .5", "width": "300", "height": "300"})
    ET.SubElement(asset, "material", {"name": "grid", "texture": "grid", "texrepeat": "8 8", "reflectance": ".1"})
    root.insert(4, asset)

    world = root.find("worldbody")
    world.insert(0, ET.Element("light", {"pos": "0 0 4", "dir": "0 0 -1", "directional": "true"}))
    world.insert(1, ET.Element("geom", {"name": "floor", "type": "plane", "size": "0 0 .1", "condim": "3",
                                        "friction": "1 .005 .0001", "material": "grid"}))


def _add_actuators(root, specs):
    old = root.find("actuator")
    if old is not None:
        root.remove(old)
    actuators = ET.SubElement(root, "actuator")
    custom = ET.SubElement(root, "custom")
    for s in specs:
        axes = BALL_AXES if s.kind == "ball" else ((None, "1"),)
        for suffix, gear in axes:
            ET.SubElement(actuators, "motor", {
                "name": s.name if suffix is None else f"{s.name}_{suffix}",
                "joint": s.name, "gear": gear, "ctrllimited": "false", "forcelimited": "false",
            })
        ET.SubElement(custom, "numeric", {"name": f"kp/{s.name}", "data": _fmt(s.kp)})
        ET.SubElement(custom, "numeric", {"name": f"tau/{s.name}", "data": _fmt(s.torque_limit)})
        ET.SubElement(custom, "numeric", {"name": f"range/{s.name}",
                                          "data": " ".join(_fmt(x) for x in s.lower + s.upper)})


def actuated_joints(model):
    joints, offset = [], 0
    for j in range(model.njnt):
        jtype = model.jnt_type[j]
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            continue
        kind = "ball" if jtype == mujoco.mjtJoint.mjJNT_BALL else "hinge"
        name = name_of(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        acts = tuple(int(a) for a in np.flatnonzero(model.actuator_trnid[:, 0] == j))
        ndof = 3 if kind == "ball" else 1
        kp = float(model.numeric(f"kp/{name}").data[0])
        tau = float(model.numeric(f"tau/{name}").data[0])
        joints.append(ActuatedJoint(name, kind, int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j]),
                                    acts, slice(offset, offset + ndof), kp, tau))
        offset += ndof
    return joints


def action_bounds(model, joints):
    """(low, high), each (28,): per-component limits of the PD targets, taken from the source model's
    hinge ranges (an exp-map component is bounded by the range of the hinge about the same axis)."""
    low, high = np.zeros(sum(j.ndof for j in joints)), np.zeros(sum(j.ndof for j in joints))
    for j in joints:
        data = model.numeric(f"range/{j.name}").data
        low[j.dof_slice], high[j.dof_slice] = data[:j.ndof], data[j.ndof:]
    return low, high


def stand_dof(joints):
    dof = np.zeros(sum(j.ndof for j in joints))
    for j in joints:
        if j.name in STAND_SHOULDER_EXPMAP:
            dof[j.dof_slice] = STAND_SHOULDER_EXPMAP[j.name]
    return dof


def dof_to_qpos(joints, nq, root_pos, root_quat, dof):
    """Batched over leading axes: root_pos (..., 3), root_quat (..., 4), dof (..., 28) -> qpos (..., nq)."""
    dof = np.asarray(dof, dtype=np.float64)
    qpos = np.zeros(dof.shape[:-1] + (nq,))
    qpos[..., :3] = root_pos
    qpos[..., 3:7] = root_quat
    for j in joints:
        if j.kind == "ball":
            qpos[..., j.qposadr:j.qposadr + 4] = quat_from_expmap(dof[..., j.dof_slice])
        else:
            qpos[..., j.qposadr] = dof[..., j.dof_slice.start]
    return qpos


def qpos_to_dof(joints, qpos):
    """Inverse of dof_to_qpos for the joint part: qpos (..., nq) -> dof (..., 28)."""
    qpos = np.asarray(qpos, dtype=np.float64)
    dof = np.zeros(qpos.shape[:-1] + (sum(j.ndof for j in joints),))
    for j in joints:
        if j.kind == "ball":
            dof[..., j.dof_slice] = quat_to_expmap(qpos[..., j.qposadr:j.qposadr + 4])
        else:
            dof[..., j.dof_slice.start] = qpos[..., j.qposadr]
    return dof


def _stand_qpos(xml_text):
    model = mujoco.MjModel.from_xml_string(xml_text)
    data = mujoco.MjData(model)
    joints = actuated_joints(model)
    data.qpos[:] = dof_to_qpos(joints, model.nq, (0, 0, 0), (1, 0, 0, 0), stand_dof(joints))
    mujoco.mj_forward(model, data)
    zmin, _ = geom_extent_z(model, data)
    data.qpos[2] = -zmin
    return data.qpos.copy()


def build(source=SOURCE_XML, output=OUTPUT_XML):
    tree = ET.parse(source)
    root = tree.getroot()
    root.set("model", "humanoid3d")
    specs = [s for body in root.iter("body") if (s := _convert_joints(body)) is not None]
    _add_scene(root)
    _add_actuators(root, specs)

    stand = _stand_qpos(ET.tostring(root, encoding="unicode"))
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", {"name": "stand", "qpos": " ".join(f"{x:.6g}" for x in stand)})

    root.insert(0, ET.Comment(f" Generated from {source.name} by deepmimic/character.py; do not edit by hand. "))
    ET.indent(tree, space="  ")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tree.write(output, encoding="unicode", xml_declaration=False)
    return output, specs


def main():
    parser = argparse.ArgumentParser(description="Builds assets/humanoid3d.xml from the MimicKit model.")
    parser.add_argument("--source", type=Path, default=SOURCE_XML)
    parser.add_argument("--out", type=Path, default=OUTPUT_XML)
    args = parser.parse_args()
    path, specs = build(args.source, args.out)
    print(f"saved: {path}")
    for s in specs:
        print(f"  {s.name:16s} {s.kind:5s} kp={s.kp:<6g} kd={s.kd:<5g} τmax={s.torque_limit:<5g} armature={s.armature:g}")


if __name__ == "__main__":
    main()
