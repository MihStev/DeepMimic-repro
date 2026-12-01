"""Checks deepmimic/ppo.py. Run: ./run.sh python tests/test_ppo.py"""
import numpy as np
import torch

from _runner import run
from deepmimic.ppo import PPO, PPOConfig, RolloutBuffer, RunningNorm

rng = np.random.default_rng(0)


def naive_gae(rewards, values, next_values, terminated, truncated, gamma, lam):
    T = len(rewards)
    adv = np.zeros(T)
    for t in range(T):
        a, discount = 0.0, 1.0
        for k in range(t, T):
            nv = 0.0 if terminated[k] else next_values[k]
            a += discount * (rewards[k] + gamma * nv - values[k])
            if terminated[k] or truncated[k]:
                break
            discount *= gamma * lam
        adv[t] = a
    return adv


def test_gae_matches_naive_definition():
    T, gamma, lam = 40, 0.95, 0.95
    buf = RolloutBuffer(T, 1, 3, 2)
    buf.rewards[:, 0] = rng.uniform(0, 1, T)
    buf.values[:, 0] = rng.uniform(0, 5, T)
    buf.terminated[[9, 25], 0] = True
    buf.truncated[[17], 0] = True
    buf.final_values[17, 0] = 3.3
    last = np.array([2.0], np.float32)
    adv, ret = buf.advantages(last, gamma, lam)
    nv = np.append(buf.values[1:, 0], last)
    nv[17] = 3.3
    ref = naive_gae(buf.rewards[:, 0], buf.values[:, 0], nv, buf.terminated[:, 0], buf.truncated[:, 0], gamma, lam)
    assert np.allclose(adv[:, 0], ref, atol=1e-5) and np.allclose(ret, adv + buf.values)


def test_running_norm_matches_numpy():
    norm = RunningNorm(4)
    data = rng.normal(3.0, 2.0, (1000, 4)).astype(np.float32)
    for chunk in np.array_split(data, 7):
        norm.update(torch.from_numpy(chunk))
    assert np.allclose(norm.mean.numpy(), data.mean(0), atol=1e-4)
    assert np.allclose(norm.var.numpy(), data.var(0), atol=1e-3)


def test_log_prob_and_fixed_std():
    agent = PPO(PPOConfig(hidden=(32, 32)), 5, 3, "cpu")
    obs = rng.normal(size=(64, 5)).astype(np.float32)
    action, logp, _ = agent.act(obs)
    mean, _ = agent.model(torch.from_numpy(obs))
    ref = torch.distributions.Normal(mean, 0.05).log_prob(torch.from_numpy(action)).sum(-1)
    assert np.allclose(logp, ref.detach().numpy(), atol=1e-4)
    assert np.allclose((action - mean.detach().numpy()).std(), 0.05, rtol=0.1)
    assert "log_std" not in dict(agent.model.named_parameters())


def test_update_improves_advantaged_actions():
    """One update must raise the log probability of actions with positive advantage."""
    torch.manual_seed(0)
    cfg = PPOConfig(hidden=(64, 64), num_envs=4, steps_per_env=64, epochs=4, minibatch_size=64, actor_lr=1e-3,
                    gamma=0.0, lam=0.0)
    agent = PPO(cfg, 6, 2, "cpu")
    buf = RolloutBuffer(64, 4, 6, 2)
    buf.obs[:] = rng.normal(size=buf.obs.shape)
    action, logp, value = agent.act(buf.obs.reshape(-1, 6))
    buf.actions[:] = action.reshape(buf.actions.shape)
    buf.logp[:] = logp.reshape(buf.logp.shape)
    buf.values[:] = value.reshape(buf.values.shape)
    buf.rewards[:] = (buf.actions[..., 0] > 0).astype(np.float32)
    agent.update(buf, np.zeros(4, np.float32))
    mean, _ = agent.model(torch.from_numpy(buf.obs.reshape(-1, 6)))
    assert mean[:, 0].mean().item() > 0.0


if __name__ == "__main__":
    run(globals())
