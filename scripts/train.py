"""Train a DeepMimic policy with PPO.

./run.sh python scripts/train.py --config configs/backflip.yaml [--name NAME] [--resume runs/X/checkpoints/latest.pt]

Writes runs/<name>-<timestamp>/: config.yaml (resolved), git.txt (commit + dirty files), tensorboard
events, checkpoints/{latest,iter_XXXXXX}.pt (state dicts only; load with torch.load(weights_only=True)).

An optional `curriculum:` section anneals the episode time limit (deepmimic/curriculum.py). Its origin is
the sample count where it started; it is stored in checkpoints, and resuming a checkpoint without one
starts the curriculum at the resumed sample count.
"""
import argparse
import functools
import subprocess
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from deepmimic.curriculum import EpisodeCurriculum
from deepmimic.env import DeepMimicEnv, EnvConfig
from deepmimic.ppo import PPO, PPOConfig, RolloutBuffer

REPO = Path(__file__).resolve().parents[1]
REWARD_KEYS = ("r_pose", "r_vel", "r_ee", "r_com", "r_root")


def load_config(path):
    raw = yaml.safe_load(Path(path).read_text())
    env_cfg = EnvConfig.from_dict(raw.get("env", {}))
    ppo_cfg = PPOConfig.from_dict(raw.get("ppo", {}))
    run = {"seed": int(raw.get("seed", 0)), "total_samples": int(float(raw.get("total_samples", 1e8))),
           "checkpoint_every": int(raw.get("checkpoint_every", 100))}
    curriculum = None
    if raw.get("curriculum") is not None:
        curriculum = EpisodeCurriculum.from_dict({"end_seconds": env_cfg.episode_seconds, **raw["curriculum"]})
    return run, env_cfg, ppo_cfg, curriculum


def git_info():
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return f"commit: {git('rev-parse', 'HEAD')}\nstatus:\n{git('status', '--short')}\n"


def make_envs(env_cfg, n):
    fns = [functools.partial(DeepMimicEnv, env_cfg) for _ in range(n)]
    return gym.vector.AsyncVectorEnv(fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


class EpisodeStats:
    def __init__(self, n):
        self.ret, self.len = np.zeros(n), np.zeros(n, int)
        self.done_ret, self.done_len, self.falls = [], [], 0

    def step(self, rewards, terminated, truncated):
        self.ret += rewards
        self.len += 1
        for i in np.flatnonzero(terminated | truncated):
            self.done_ret.append(self.ret[i])
            self.done_len.append(self.len[i])
            self.falls += int(terminated[i])
            self.ret[i], self.len[i] = 0.0, 0

    def pop(self):
        out = {"episodes": len(self.done_len), "falls": self.falls}
        if self.done_len:
            out.update(ep_return=float(np.mean(self.done_ret)), ep_len=float(np.mean(self.done_len)))
        self.done_ret, self.done_len, self.falls = [], [], 0
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--total-samples", type=float, default=None)
    args = parser.parse_args()

    run_cfg, env_cfg, ppo_cfg, curriculum = load_config(args.config)
    if args.total_samples:
        run_cfg["total_samples"] = int(args.total_samples)
    name = args.name or Path(args.config).stem
    run_dir = REPO / "runs" / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    (run_dir / "checkpoints").mkdir(parents=True)
    resolved = {**run_cfg, "env": {**EnvConfig().__dict__, **env_cfg.__dict__}, "ppo": ppo_cfg.to_dict()}
    resolved["env"]["et_exclude_bodies"] = list(env_cfg.et_exclude_bodies)
    if curriculum:
        resolved["curriculum"] = curriculum.to_dict()
    (run_dir / "config.yaml").write_text(yaml.safe_dump(resolved, sort_keys=False))
    (run_dir / "git.txt").write_text(git_info())

    np.random.seed(run_cfg["seed"])
    torch.manual_seed(run_cfg["seed"])
    envs = make_envs(env_cfg, ppo_cfg.num_envs)
    obs, _ = envs.reset(seed=run_cfg["seed"])
    obs_dim, act_dim = envs.single_observation_space.shape[0], envs.single_action_space.shape[0]
    agent = PPO(ppo_cfg, obs_dim, act_dim, args.device)

    samples, iteration = 0, 0
    if args.resume:
        state = torch.load(args.resume, map_location=args.device, weights_only=True)
        agent.load_state_dict(state)
        samples, iteration = int(state["samples"]), int(state["iteration"])
        curriculum_origin = int(state.get("curriculum_origin", samples))
        print(f"resumed from {args.resume}: iteration {iteration}, {samples:,} samples")
    else:
        curriculum_origin = 0

    episode_limit = env_cfg.episode_seconds

    def update_episode_limit():
        nonlocal episode_limit
        if curriculum is None:
            return
        seconds = round(curriculum.seconds(samples - curriculum_origin) * env_cfg.policy_freq) / env_cfg.policy_freq
        if seconds != episode_limit:
            envs.call("set_episode_seconds", seconds)
            episode_limit = seconds

    update_episode_limit()

    writer = SummaryWriter(str(run_dir))
    T, N = ppo_cfg.steps_per_env, ppo_cfg.num_envs
    buf = RolloutBuffer(T, N, obs_dim, act_dim)
    episodes = EpisodeStats(N)
    print(f"run: {run_dir}\nenv: {env_cfg}\nppo: {ppo_cfg}\ndevice: {args.device}, obs {obs_dim}, act {act_dim}")

    def save(path):
        torch.save({**agent.state_dict(), "samples": samples, "iteration": iteration,
                    "curriculum_origin": curriculum_origin, "obs_dim": obs_dim, "act_dim": act_dim}, path)

    start = time.time()
    while samples < run_cfg["total_samples"]:
        t0 = time.time()
        term_sums = {k: 0.0 for k in REWARD_KEYS}
        for t in range(T):
            action, logp, value = agent.act(obs)
            next_obs, reward, terminated, truncated, info = envs.step(action)
            buf.obs[t], buf.actions[t], buf.logp[t], buf.values[t] = obs, action, logp, value
            buf.rewards[t], buf.terminated[t], buf.truncated[t] = reward, terminated, truncated
            buf.final_values[t] = 0.0
            if truncated.any():
                idx = np.flatnonzero(truncated)
                buf.final_values[t, idx] = agent.value(np.stack(info["final_obs"][idx]))
            for k in REWARD_KEYS:
                valid = info[f"_{k}"]
                term_sums[k] += float(np.mean(info[k][valid])) if valid.any() else 0.0
            episodes.step(reward, terminated, truncated)
            obs = next_obs
        rollout_time = time.time() - t0

        t1 = time.time()
        stats = agent.update(buf, agent.value(obs))
        agent.update_normalizer(buf.obs)
        update_time = time.time() - t1

        samples += T * N
        iteration += 1
        ep = episodes.pop()
        log = {"reward/step_mean": float(buf.rewards.mean()),
               **{f"reward/{k}": v / T for k, v in term_sums.items()},
               **{f"train/{k}": v for k, v in stats.items()},
               "perf/samples_per_s": T * N / (time.time() - t0),
               "perf/rollout_s": rollout_time, "perf/update_s": update_time,
               "episode/falls_per_episode": ep["falls"] / max(ep["episodes"], 1),
               "episode/limit_s": episode_limit}
        if "ep_len" in ep:
            log["episode/length_s"] = ep["ep_len"] / env_cfg.policy_freq
            log["episode/return"] = ep["ep_return"]
        for k, v in log.items():
            writer.add_scalar(k, v, samples)

        update_episode_limit()

        if iteration % 10 == 0 or iteration == 1:
            hours = (time.time() - start) / 3600
            print(f"it {iteration:6d} | {samples / 1e6:7.2f}M | {hours:5.2f} h | "
                  f"{log['perf/samples_per_s']:6.0f} sps | r/step {log['reward/step_mean']:.3f} | "
                  f"ep {log.get('episode/length_s', float('nan')):5.2f} s | "
                  f"kl {stats['approx_kl']:.4f} clip {stats['clip_frac']:.3f} lr {stats['actor_lr']:.1e} | "
                  f"V {stats['value_mean']:.2f} closs {stats['critic_loss']:.3f}", flush=True)
        if iteration % run_cfg["checkpoint_every"] == 0:
            save(run_dir / "checkpoints" / f"iter_{iteration:06d}.pt")
        if iteration % 10 == 0 or samples >= run_cfg["total_samples"]:
            save(run_dir / "checkpoints" / "latest.pt")

    envs.close()
    writer.close()
    print(f"done: {samples:,} samples, {run_dir}")


if __name__ == "__main__":
    main()
