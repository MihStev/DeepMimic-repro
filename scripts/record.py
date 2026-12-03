"""Record a policy rollout at a high frame rate for videos (states between policy steps included).

./run.sh python scripts/record.py --run runs/<run> [--ckpt latest] [--seconds 10] [--hz 60] [--phase 0 | --seed 1]
    --out debug/videos/<name>

Writes <out>_sim.npz and <out>_ref.npz (qpos, fps) for `simtool render --video --video-fps <hz>`.
The policy, physics and reward are exactly those of scripts/eval.py (deterministic action, same env);
only more physics substeps are recorded. --hz must divide the 600 Hz simulation rate.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from deepmimic.env import DeepMimicEnv, EnvConfig
from deepmimic.ppo import PPO, PPOConfig


def load_policy(run, ckpt, episode_seconds=None):
    run = Path(run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    env_cfg = dict(cfg["env"])
    if episode_seconds is not None:
        env_cfg["episode_seconds"] = episode_seconds
    env = DeepMimicEnv(EnvConfig.from_dict(env_cfg))
    state = torch.load(run / "checkpoints" / f"{ckpt}.pt", map_location="cpu", weights_only=True)
    agent = PPO(PPOConfig.from_dict(cfg["ppo"]), state["obs_dim"], state["act_dim"], "cpu")
    agent.load_state_dict(state, optimizers=False)
    return env, agent, int(state["samples"])


class SubstepRecorder:
    """Wraps env.pd.apply (called before every physics substep) to record qpos every `every` substeps."""

    def __init__(self, env, every):
        self.env, self.every, self.count = env, every, 0
        self.times, self.qpos = [], []
        self._apply = env.pd.apply
        env.pd.apply = self

    def __call__(self, data):
        if self.count % self.every == 0:
            self.times.append(self.env.time + self.count / (self.env.substeps * self.env.config.policy_freq))
            self.qpos.append(data.qpos.copy())
        self.count += 1
        self._apply(data)

    def new_step(self):
        self.count = 0

    def detach(self):
        self.env.pd.apply = self._apply


def record(env, agent, hz, options=None, seed=None):
    substeps_per_frame = env.substeps * env.config.policy_freq // hz
    rec = SubstepRecorder(env, substeps_per_frame)
    obs, _ = env.reset(seed=seed, options=options)
    ref_qpos, rewards, fallen_at = [], [], None
    for i in range(env.max_steps):
        prev_shift, start = env.ref_shift.copy(), len(rec.times)
        rec.new_step()
        action, _, _ = agent.act(obs[None], deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action[0])
        rewards.append(reward)
        for t in rec.times[start:]:
            ref = env.clip.sample(t)
            ref.qpos[:2] += env.ref_shift if ref.cycle == env._ref_cycle else prev_shift
            ref_qpos.append(ref.qpos)
        if terminated:
            fallen_at = (i + 1) / env.config.policy_freq
            break
        if truncated:
            break
    rec.detach()
    rec.times.append(env.time)
    rec.qpos.append(env.data.qpos.copy())
    ref_qpos.append(env.reference(env.time).qpos)
    nr = float(np.sum(rewards)) / env.max_steps
    return np.array(rec.qpos), np.array(ref_qpos), nr, fallen_at


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--hz", type=int, default=60)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--phase", type=float, default=None, help="start time in the clip [s] (default 0)")
    start.add_argument("--seed", type=int, default=None, help="random start phase (RSI) with this seed")
    parser.add_argument("--out", required=True, help="output prefix, e.g. debug/videos/final")
    args = parser.parse_args()

    env, agent, samples = load_policy(args.run, args.ckpt, args.seconds)
    sim_rate = env.substeps * env.config.policy_freq
    if sim_rate % args.hz:
        raise SystemExit(f"--hz {args.hz} must divide the simulation rate {sim_rate}")
    options = None if args.seed is not None else {"time": args.phase or 0.0}
    sim, ref, nr, fallen_at = record(env, agent, args.hz, options=options, seed=args.seed)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f"{out}_sim.npz", qpos=sim, fps=args.hz)
    np.savez(f"{out}_ref.npz", qpos=ref, fps=args.hz)
    print(f"{Path(args.run).name} @ {args.ckpt} ({samples:,} samples): NR {nr:.3f}, "
          + (f"fell at {fallen_at:.2f} s" if fallen_at else f"no fall in {args.seconds:g} s")
          + f" | {len(sim)} frames @ {args.hz} Hz -> {out}_sim.npz, {out}_ref.npz")


if __name__ == "__main__":
    main()
