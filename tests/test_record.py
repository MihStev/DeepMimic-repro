"""Checks the high frame rate rollout recorder. Run: ./run.sh python tests/test_record.py"""
import sys
from pathlib import Path

import numpy as np
import torch

from _runner import run
from deepmimic.env import DeepMimicEnv, EnvConfig
from deepmimic.ppo import PPO, PPOConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from record import record  # noqa: E402


def _setup(seconds=1.0):
    torch.manual_seed(0)
    env = DeepMimicEnv(EnvConfig(clip="backflip", episode_seconds=seconds, early_termination=False))
    obs, _ = env.reset(options={"time": 0.0})
    agent = PPO(PPOConfig(), obs.shape[0], env.action_space.shape[0], "cpu")
    return env, agent


def _plain_rollout(env, agent):
    obs, _ = env.reset(options={"time": 0.0})
    qpos, ref, rewards = [env.data.qpos.copy()], [env.reference(0.0).qpos], []
    for _ in range(env.max_steps):
        action, _, _ = agent.act(obs[None], deterministic=True)
        obs, reward, _, truncated, _ = env.step(action[0])
        qpos.append(env.data.qpos.copy())
        ref.append(env.reference(env.time).qpos)
        rewards.append(reward)
        if truncated:
            break
    return np.array(qpos), np.array(ref), float(np.sum(rewards)) / env.max_steps


def test_recording_at_policy_rate_matches_plain_rollout():
    env, agent = _setup()
    qpos, ref, nr = _plain_rollout(env, agent)
    sim30, ref30, nr30, _ = record(env, agent, 30, options={"time": 0.0})
    np.testing.assert_allclose(sim30, qpos, atol=1e-12)
    np.testing.assert_allclose(ref30, ref, atol=1e-12)
    assert abs(nr30 - nr) < 1e-12


def test_higher_rate_contains_policy_rate_frames():
    env, agent = _setup()
    sim30, ref30, nr30, _ = record(env, agent, 30, options={"time": 0.0})
    sim120, ref120, nr120, _ = record(env, agent, 120, options={"time": 0.0})
    assert len(sim120) == 4 * (len(sim30) - 1) + 1
    np.testing.assert_allclose(sim120[::4], sim30, atol=1e-12)
    np.testing.assert_allclose(ref120[::4], ref30, atol=1e-12)
    assert abs(nr120 - nr30) < 1e-12


if __name__ == "__main__":
    run(globals())
