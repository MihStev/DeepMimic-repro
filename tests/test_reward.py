"""Acceptance tests for deepmimic/reward.py. Run: ./run.sh python tests/test_reward.py

Every test builds a simulated state by perturbing a reference state in a known way and checks the
error or reward against the value it must have by definition.
"""
import time

import mujoco
import numpy as np

from deepmimic.character import OUTPUT_XML
from deepmimic.motion import MotionClip, clip_path
from deepmimic.reward import JOINT_DIFF_WEIGHTS, ORIGINAL, PAPER, PRESETS, TERMS, ImitationReward
from deepmimic.rotations import quat_from_expmap, quat_from_yaw, quat_mul
from _runner import run

model = mujoco.MjModel.from_xml_path(str(OUTPUT_XML))
clip = MotionClip(model, clip_path("backflip"))
rng = np.random.default_rng(0)
TIMES = (0.0, 0.4, 0.8, 1.2, 1.6)


def joint(name):
    return next(j for j in clip.joints if j.name == name)


def reference(t):
    ref = clip.sample(t)
    return ref, clip.kinematics(ref.qpos, ref.qvel)


def evaluate(reward, qpos, qvel, ref, ref_kin):
    return reward(qpos, qvel, clip.kinematics(qpos, qvel), ref, ref_kin)


def rotate_ball(qpos, name, expmap):
    q = qpos.copy()
    sl = slice(joint(name).qposadr, joint(name).qposadr + 4)
    q[sl] = quat_mul(q[sl], quat_from_expmap(np.asarray(expmap, dtype=float)))
    return q


def test_presets_are_normalized():
    for cfg in PRESETS.values():
        assert set(cfg.weights) == set(TERMS) and set(cfg.scales) == set(TERMS)
        assert np.isclose(sum(cfg.weights.values()), 1.0)


def test_joint_weights():
    names = ["root"] + [j.name for j in clip.joints]
    assert np.array_equal(ImitationReward(model, PAPER).joint_weights, np.ones(13))
    w = ImitationReward(model, ORIGINAL).joint_weights
    expected = np.array([JOINT_DIFF_WEIGHTS[n] for n in names])
    assert w.shape == (13,) and np.allclose(w, expected / expected.sum())


def test_identity_gives_one():
    for cfg in PRESETS.values():
        reward = ImitationReward(model, cfg)
        for t in TIMES:
            ref, ref_kin = reference(t)
            terms = evaluate(reward, ref.qpos, ref.qvel, ref, ref_kin)
            for k, v in terms.as_dict().items():
                assert np.isclose(v, 1.0, atol=1e-9), (cfg.com_term, t, k, v)


def test_pose_error_single_ball_joint():
    ref, _ = reference(0.4)
    theta = 0.4
    q = rotate_ball(ref.qpos, "abdomen", theta * np.array([0.0, 0.6, 0.8]))
    for cfg in PRESETS.values():
        reward = ImitationReward(model, cfg)
        w = reward.joint_weights[1 + [j.name for j in clip.joints].index("abdomen")]
        assert np.isclose(reward.pose_error(q, ref.qpos), w * theta**2, rtol=1e-6)


def test_pose_error_single_hinge_and_root():
    ref, _ = reference(0.8)
    reward = ImitationReward(model, PAPER)
    q = ref.qpos.copy()
    q[joint("right_knee").qposadr] += 0.3
    assert np.isclose(reward.pose_error(q, ref.qpos), 0.3**2, rtol=1e-6)
    q = ref.qpos.copy()
    q[3:7] = quat_mul(quat_from_expmap(np.array([0.0, 0.0, 0.5])), q[3:7])
    q[:3] += 1.0
    assert np.isclose(reward.pose_error(q, ref.qpos), 0.5**2, rtol=1e-6), "root rotation counts, root position not"


def test_pose_error_ignores_quaternion_sign():
    ref, _ = reference(1.2)
    reward = ImitationReward(model, ORIGINAL)
    q = ref.qpos.copy()
    for j in clip.joints:
        if j.kind == "ball":
            q[j.qposadr:j.qposadr + 4] *= -1
    q[3:7] *= -1
    assert np.isclose(reward.pose_error(q, ref.qpos), 0.0, atol=1e-12)


def test_pose_reward_decreases_with_noise():
    ref, ref_kin = reference(0.8)
    direction = {j.name: rng.uniform(-1, 1, 3 if j.kind == "ball" else 1) for j in clip.joints}
    for cfg in PRESETS.values():
        reward = ImitationReward(model, cfg)
        values = []
        for s in (0.0, 0.05, 0.1, 0.2, 0.4, 0.8):
            q = ref.qpos.copy()
            for j in clip.joints:
                if j.kind == "ball":
                    q = rotate_ball(q, j.name, s * direction[j.name])
                else:
                    q[j.qposadr] += s * direction[j.name][0]
            values.append(evaluate(reward, q, ref.qvel, ref, ref_kin).pose)
        assert np.all(np.diff(values) < 0) and values[0] > 0.999, values


def test_velocity_error():
    ref, _ = reference(0.4)
    names = [j.name for j in clip.joints]
    for cfg in PRESETS.values():
        reward = ImitationReward(model, cfg)
        v = ref.qvel.copy()
        v[joint("left_hip").dofadr + 1] += 2.0
        w = reward.joint_weights[1 + names.index("left_hip")]
        assert np.isclose(reward.velocity_error(ref.qpos, v, ref.qpos, ref.qvel), w * 4.0, rtol=1e-6)
        v = ref.qvel.copy()
        v[3:6] += np.array([0.0, 3.0, 0.0])
        assert np.isclose(reward.velocity_error(ref.qpos, v, ref.qpos, ref.qvel), reward.joint_weights[0] * 9.0,
                          rtol=1e-6), "root angular velocity error"


def test_translation_world_vs_heading():
    """Shifting the whole character along the floor: the paper's world-frame terms see it, the original's
    heading-frame end effector term does not (its root term does)."""
    ref, ref_kin = reference(0.0)
    d = np.array([0.3, 0.2, 0.0])
    q = ref.qpos.copy()
    q[:3] += d
    kin = clip.kinematics(q, ref.qvel)
    paper, original = ImitationReward(model, PAPER), ImitationReward(model, ORIGINAL)
    assert np.isclose(paper.end_effector_error(q, kin, ref.qpos, ref_kin), 4 * d @ d, rtol=1e-6)
    assert np.isclose(paper.com_error(kin, ref_kin), d @ d, rtol=1e-6)
    assert np.isclose(original.end_effector_error(q, kin, ref.qpos, ref_kin), 0.0, atol=1e-12)
    assert np.isclose(original.com_error(kin, ref_kin), 0.0, atol=1e-12)
    assert np.isclose(original.root_error(q, ref.qvel, ref.qpos, ref.qvel), d @ d, rtol=1e-6)
    assert np.isclose(paper.pose_error(q, ref.qpos), 0.0, atol=1e-12)


def test_heading_rotation():
    """Turning the whole character about the vertical axis through the pelvis."""
    ref, ref_kin = reference(0.0)
    q = ref.qpos.copy()
    q[3:7] = quat_mul(quat_from_yaw(0.7), q[3:7])
    kin = clip.kinematics(q, ref.qvel)
    assert np.isclose(ImitationReward(model, ORIGINAL).end_effector_error(q, kin, ref.qpos, ref_kin), 0.0,
                      atol=1e-10)
    assert ImitationReward(model, PAPER).end_effector_error(q, kin, ref.qpos, ref_kin) > 0.01


def test_com_velocity_term():
    ref, ref_kin = reference(0.8)
    v = ref.qvel.copy()
    v[:3] += np.array([1.0, 0.0, 0.5])
    kin = clip.kinematics(ref.qpos, v)
    assert np.isclose(ImitationReward(model, ORIGINAL).com_error(kin, ref_kin), 0.1 * 1.25, rtol=1e-6)


def test_total_is_weighted_sum_and_inputs_untouched():
    for cfg in PRESETS.values():
        reward = ImitationReward(model, cfg)
        for t in TIMES:
            ref, ref_kin = reference(t)
            q = rotate_ball(ref.qpos, "right_hip", rng.normal(0, 0.3, 3))
            v = ref.qvel + rng.normal(0, 0.5, model.nv)
            kin = clip.kinematics(q, v)
            before = [a.copy() for a in (q, v, kin.ee_pos, kin.com, ref.qpos, ref.qvel, ref_kin.ee_pos)]
            terms = reward(q, v, kin, ref, ref_kin)
            after = (q, v, kin.ee_pos, kin.com, ref.qpos, ref.qvel, ref_kin.ee_pos)
            assert all(np.array_equal(a, b) for a, b in zip(before, after)), "reward modified its inputs"
            d = terms.as_dict()
            assert all(0.0 < d[k] <= 1.0 for k in TERMS)
            assert np.isclose(d["total"], sum(cfg.weights[k] * d[k] for k in TERMS))


def test_speed():
    """Budget: a policy step costs ~1 ms (20 PD substeps), the reward runs once per step."""
    reward = ImitationReward(model, ORIGINAL)
    ref, ref_kin = reference(0.8)
    q = rotate_ball(ref.qpos, "abdomen", [0.1, 0.0, 0.0])
    kin = clip.kinematics(q, ref.qvel)
    n = 2000
    start = time.perf_counter()
    for _ in range(n):
        reward(q, ref.qvel, kin, ref, ref_kin)
    per_call = (time.perf_counter() - start) / n
    print(f"      reward: {per_call * 1e6:.0f} us per call (target < 200 us)")
    assert per_call < 5e-4, f"{per_call * 1e6:.0f} us per call"


if __name__ == "__main__":
    run(globals())
