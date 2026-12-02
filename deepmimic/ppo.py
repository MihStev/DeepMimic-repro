"""PPO with a fixed-σ Gaussian policy, as in DeepMimic (data/agents/ct_agent_humanoid_ppo.txt).

Actor and critic are separate MLPs (1024-512, ReLU) on a running-normalized observation. Advantages:
GAE(λ) with value bootstrapping on time-limit truncation (not on early termination); value targets are
TD(λ) returns. Advantages are normalized and clipped to ±4 (NormAdvClip). Deviation: Adam instead of SGD
with momentum (decision D5). A quadratic penalty keeps the action mean inside [-1, 1] (MimicKit).

Optional adaptive actor lr (rsl_rl): before each minibatch step the exact KL between the rollout policy
and the current one is computed; lr is divided by 1.5 if KL > 2·kl_target and multiplied by 1.5 if
KL < kl_target / 2. With a fixed σ the KL is Σ (μ_old - μ)² / (2σ²).
"""
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
from torch import nn


@dataclass
class PPOConfig:
    num_envs: int = 16
    steps_per_env: int = 256
    gamma: float = 0.95
    lam: float = 0.95
    clip_ratio: float = 0.2
    adv_clip: float = 4.0
    epochs: int = 2
    minibatch_size: int = 512
    actor_lr: float = 2e-5
    critic_lr: float = 2e-4
    action_std: float = 0.05
    hidden: tuple = (1024, 512)
    init_output_scale: float = 0.01
    action_bound_weight: float = 10.0
    max_grad_norm: float = 1.0
    normalizer_samples: int = 1_000_000
    kl_target: float | None = None
    """None: fixed actor lr. Otherwise the actor lr adapts per minibatch to keep KL(π_old ‖ π) near this value."""
    actor_lr_min: float = 1e-6
    actor_lr_max: float = 1e-4

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown ppo config keys: {sorted(unknown)}")
        d = dict(d)
        if "hidden" in d:
            d["hidden"] = tuple(d["hidden"])
        return cls(**d)

    def to_dict(self):
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).to(self.mean.dtype)
        n = x.shape[0]
        batch_mean, batch_var = x.mean(0), x.var(0, unbiased=False)
        total = self.count + n
        delta = batch_mean - self.mean
        w = float(n / total)
        self.mean += delta * w
        self.var = self.var * (1 - w) + batch_var * w + delta**2 * w * (1 - w)
        self.count.copy_(total)

    def forward(self, x):
        return ((x - self.mean) / self.var.sqrt().clamp_min(1e-2)).clamp(-self.clip, self.clip)


def mlp(inp, hidden, out):
    layers, last = [], inp
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ReLU()]
        last = h
    layers.append(nn.Linear(last, out))
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: PPOConfig):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.actor = mlp(obs_dim, cfg.hidden, act_dim)
        self.critic = mlp(obs_dim, cfg.hidden, 1)
        nn.init.uniform_(self.actor[-1].weight, -cfg.init_output_scale, cfg.init_output_scale)
        nn.init.zeros_(self.actor[-1].bias)
        self.register_buffer("log_std", torch.full((act_dim,), float(np.log(cfg.action_std))))

    def forward(self, obs):
        x = self.obs_norm(obs)
        return self.actor(x), self.critic(x).squeeze(-1)

    def log_prob(self, mean, action):
        std = self.log_std.exp()
        return (-0.5 * ((action - mean) / std) ** 2 - self.log_std - 0.5 * np.log(2 * np.pi)).sum(-1)

    def kl(self, mean_old, mean):
        """KL(N(μ_old, σ²) ‖ N(μ, σ²)) per sample; σ is shared, so only the means matter."""
        return (0.5 * ((mean_old - mean) / self.log_std.exp()) ** 2).sum(-1)


class RolloutBuffer:
    def __init__(self, steps, num_envs, obs_dim, act_dim):
        shape = (steps, num_envs)
        self.obs = np.zeros(shape + (obs_dim,), np.float32)
        self.actions = np.zeros(shape + (act_dim,), np.float32)
        self.logp = np.zeros(shape, np.float32)
        self.values = np.zeros(shape, np.float32)
        self.rewards = np.zeros(shape, np.float32)
        self.terminated = np.zeros(shape, bool)
        self.truncated = np.zeros(shape, bool)
        self.final_values = np.zeros(shape, np.float32)

    def advantages(self, last_values, gamma, lam):
        """GAE(λ). next value: V(s_{t+1}); V(final obs) at truncation; 0 at termination."""
        steps = len(self.rewards)
        next_values = np.concatenate([self.values[1:], last_values[None]], 0)
        next_values = np.where(self.truncated, self.final_values, next_values)
        next_values = np.where(self.terminated, 0.0, next_values)
        done = self.terminated | self.truncated
        adv = np.zeros_like(self.rewards)
        running = np.zeros_like(last_values)
        for t in reversed(range(steps)):
            delta = self.rewards[t] + gamma * next_values[t] - self.values[t]
            running = delta + gamma * lam * (~done[t]) * running
            adv[t] = running
        return adv, adv + self.values


class PPO:
    def __init__(self, cfg: PPOConfig, obs_dim, act_dim, device):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = ActorCritic(obs_dim, act_dim, cfg).to(self.device)
        self.actor_opt = torch.optim.Adam(self.model.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.model.critic.parameters(), lr=cfg.critic_lr)

    def _tensor(self, x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        mean, value = self.model(self._tensor(obs))
        action = mean if deterministic else mean + self.model.log_std.exp() * torch.randn_like(mean)
        logp = self.model.log_prob(mean, action)
        return action.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()

    @torch.no_grad()
    def value(self, obs):
        return self.model(self._tensor(obs))[1].cpu().numpy()

    def normalizer_frozen(self):
        return float(self.model.obs_norm.count) >= self.cfg.normalizer_samples

    def update_normalizer(self, obs):
        if not self.normalizer_frozen():
            self.model.obs_norm.update(self._tensor(obs))

    def update(self, buf: RolloutBuffer, last_values):
        cfg = self.cfg
        adv, returns = buf.advantages(last_values, cfg.gamma, cfg.lam)
        n = adv.size
        obs = self._tensor(buf.obs.reshape(n, -1))
        actions = self._tensor(buf.actions.reshape(n, -1))
        old_logp = self._tensor(buf.logp.reshape(n))
        returns_t = self._tensor(returns.reshape(n))
        adv_t = self._tensor(adv.reshape(n))
        adv_t = ((adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)).clamp(-cfg.adv_clip, cfg.adv_clip)

        if cfg.kl_target is not None:
            with torch.no_grad():
                old_mean = torch.cat([self.model(chunk)[0] for chunk in obs.split(8192)])

        stats = {"actor_loss": [], "critic_loss": [], "bound_loss": [], "clip_frac": [], "approx_kl": []}
        for _ in range(cfg.epochs):
            for idx in torch.randperm(n, device=self.device).split(cfg.minibatch_size):
                mean, value = self.model(obs[idx])
                if cfg.kl_target is not None:
                    self._adapt_actor_lr(self.model.kl(old_mean[idx], mean.detach()).mean().item())
                logp = self.model.log_prob(mean, actions[idx])
                ratio = (logp - old_logp[idx]).exp()
                surrogate = torch.min(ratio * adv_t[idx],
                                      ratio.clamp(1 - cfg.clip_ratio, 1 + cfg.clip_ratio) * adv_t[idx])
                bound = (mean.abs() - 1.0).clamp_min(0.0).pow(2).sum(-1).mean()
                actor_loss = -surrogate.mean() + cfg.action_bound_weight * bound
                critic_loss = 0.5 * (value - returns_t[idx]).pow(2).mean()

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (actor_loss + critic_loss).backward()
                nn.utils.clip_grad_norm_(self.model.actor.parameters(), cfg.max_grad_norm)
                nn.utils.clip_grad_norm_(self.model.critic.parameters(), cfg.max_grad_norm)
                self.actor_opt.step()
                self.critic_opt.step()

                with torch.no_grad():
                    stats["actor_loss"].append(actor_loss.item())
                    stats["critic_loss"].append(critic_loss.item())
                    stats["bound_loss"].append(bound.item())
                    stats["clip_frac"].append(((ratio - 1).abs() > cfg.clip_ratio).float().mean().item())
                    stats["approx_kl"].append((old_logp[idx] - logp).mean().item())
        out = {k: float(np.mean(v)) for k, v in stats.items()}
        out.update(value_mean=float(buf.values.mean()), return_mean=float(returns.mean()), adv_std=float(adv.std()),
                   actor_lr=self.actor_lr)
        return out

    @property
    def actor_lr(self):
        return self.actor_opt.param_groups[0]["lr"]

    def _adapt_actor_lr(self, kl):
        cfg, lr = self.cfg, self.actor_lr
        if kl > 2.0 * cfg.kl_target:
            lr /= 1.5
        elif kl < 0.5 * cfg.kl_target:
            lr *= 1.5
        lr = min(max(lr, cfg.actor_lr_min), cfg.actor_lr_max)
        for group in self.actor_opt.param_groups:
            group["lr"] = lr

    def state_dict(self):
        return {"model": self.model.state_dict(), "actor_opt": self.actor_opt.state_dict(),
                "critic_opt": self.critic_opt.state_dict()}

    def load_state_dict(self, state, optimizers=True):
        self.model.load_state_dict(state["model"])
        if optimizers:
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
