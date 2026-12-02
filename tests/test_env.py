"""Checks deepmimic/obs.py and deepmimic/env.py. Run: ./run.sh python tests/test_env.py"""
import time

import mujoco
import numpy as np
from gymnasium.utils.env_checker import check_env

from _runner import run
from deepmimic.character import qpos_to_dof
from deepmimic.env import DeepMimicEnv
from deepmimic.rotations import quat_from_yaw, quat_mul, quat_rotate

env_walk = DeepMimicEnv({"clip": "walk"})
env_flip = DeepMimicEnv({"clip": "backflip"})


def obs_at(env, qpos, qvel, phase=0.3):
    env.data.qpos[:], env.data.qvel[:] = qpos, qvel
    env.probe(env.data)
    return env.obs_builder(env.data, phase)


def test_gymnasium_api():
    check_env(DeepMimicEnv({"clip": "walk"}), skip_render_check=True)


def test_observation_size_and_phase():
    obs, info = env_flip.reset(seed=1)
    assert obs.shape == env_flip.observation_space.shape == (1 + 15 * 15 + 1,)
    assert obs.dtype == np.float32 and np.isclose(obs[-1], info["phase"])


def test_observation_invariant_to_floor_translation_and_heading():
    ref = env_walk.clip.sample(0.37)
    base = obs_at(env_walk, ref.qpos, ref.qvel)
    yaw = quat_from_yaw(1.1)
    q, v = ref.qpos.copy(), ref.qvel.copy()
    q[:2] += [3.0, -2.0]
    q[3:7] = quat_mul(yaw, q[3:7])
    v[:3] = quat_rotate(yaw, v[:3])
    moved = obs_at(env_walk, q, v)
    assert np.allclose(base, moved, atol=1e-5), np.abs(base - moved).max()


def test_observation_velocities_match_mujoco():
    env = env_flip
    ref = env.clip.sample(0.9)
    obs = obs_at(env, ref.qpos, ref.qvel)
    rot = env.obs_builder.heading_rotation(env.data)
    per_body = obs[1:-1].reshape(15, 15)
    vel = np.zeros(6)
    for i, b in enumerate(env.obs_builder.bodies):
        mujoco.mj_objectVelocity(env.model, env.data, mujoco.mjtObj.mjOBJ_BODY, int(b), vel, 0)
        assert np.allclose(per_body[i, 9:12], rot @ vel[3:], atol=1e-5), "linear velocity at body com"
        assert np.allclose(per_body[i, 12:15], rot @ vel[:3], atol=1e-5), "angular velocity"


def test_rsi_matches_reference():
    for env in (env_walk, env_flip):
        for seed in range(5):
            _, info = env.reset(seed=seed)
            ref = env.clip.sample(info["time"])
            assert np.allclose(env.data.qvel, ref.qvel)
            assert np.allclose(env.data.qpos[3:], ref.qpos[3:]) and np.allclose(env.data.qpos[:2], ref.qpos[:2])
            assert 0.0 <= env.data.qpos[2] - ref.qpos[2] < 0.08, "lift only out of the floor"
            _, dist = env._floor_contacts()
            assert dist.size == 0 or dist.min() > -1e-6


def test_reference_inside_action_bounds():
    """Normalized reference actions should mostly lie in [-1, 1]; outside values are clipped by the env."""
    for env in (env_walk, env_flip):
        t = np.linspace(0, env.clip.duration, 200)
        a = np.array([env.dof_to_action(qpos_to_dof(env.joints, env.clip.sample(x).qpos)) for x in t])
        frac = np.mean(np.abs(a) > 1.0)
        print(f"      {env.config.clip}: {100 * frac:.2f}% of reference action components outside [-1, 1]")
        assert frac < 0.02


def test_early_termination_on_head_contact():
    env = DeepMimicEnv({"clip": "walk"})
    env.reset(seed=0, options={"time": 0.0})
    env.data.qpos[2] = 0.3
    env.data.qpos[3:7] = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]
    mujoco.mj_forward(env.model, env.data)
    _, reward, terminated, truncated, info = env.step(env.reference_action())
    assert terminated and info["fallen"] and reward == 0.0 and not truncated


def test_feet_contact_is_not_termination():
    env = DeepMimicEnv({"clip": "walk"})
    env.reset(seed=0, options={"time": 0.0})
    _, reward, terminated, _, _ = env.step(env.reference_action())
    assert not terminated and reward > 0.5


def test_truncation():
    env = DeepMimicEnv({"clip": "walk", "episode_seconds": 0.2, "early_termination": False})
    env.reset(seed=0)
    flags = [env.step(env.reference_action())[3] for _ in range(6)]
    assert flags == [False] * 5 + [True]


def test_reference_actions_track_walk():
    """Open loop PD tracking of the reference (no learning): the character should follow the walk briefly."""
    env = DeepMimicEnv({"clip": "walk"})
    env.reset(seed=0, options={"time": 0.0})
    rewards = []
    for _ in range(60):
        _, r, terminated, _, _ = env.step(env.reference_action())
        rewards.append(r)
        if terminated:
            break
    print(f"      reference actions: {len(rewards) / 30:.2f} s before fall, mean reward {np.mean(rewards):.3f}")
    assert len(rewards) >= 15 and np.mean(rewards[:15]) > 0.6


def test_reference_root_syncs_on_new_cycle():
    """Original --sync_char_root_pos: the reference root jumps onto the character's root at each new cycle only."""
    for sync in (True, False):
        env = DeepMimicEnv({"clip": "backflip", "sync_root_pos": sync, "early_termination": False})
        T = env.clip.duration
        env.reset(options={"time": T - 0.2})
        env.data.qpos[0] += 0.3
        shifts, cycles = [], []
        for _ in range(12):
            env.step(env.reference_action())
            shifts.append(env.ref_shift.copy())
            cycles.append(env.clip.sample(env.time).cycle)
        first = cycles.index(1)
        assert np.allclose(shifts[:first], 0.0)
        if sync:
            ref = env.reference(env.time)
            assert np.linalg.norm(shifts[first]) > 0.2
            assert all(np.allclose(s, shifts[first]) for s in shifts[first:])
            assert np.allclose(ref.qpos[:2], env.clip.sample(env.time).qpos[:2] + shifts[first])
        else:
            assert np.allclose(shifts, 0.0)


def test_throughput():
    env = DeepMimicEnv({"clip": "backflip", "early_termination": False})
    env.reset(seed=0)
    a = np.zeros(env.action_space.shape)
    n = 300
    start = time.perf_counter()
    for _ in range(n):
        env.step(a)
    rate = n / (time.perf_counter() - start)
    print(f"      {rate:.0f} policy steps/s per process")
    assert rate > 500


if __name__ == "__main__":
    run(globals())
