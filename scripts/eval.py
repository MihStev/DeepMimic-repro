"""Evaluate a trained policy: normalized return (NR), time to fall, a recorded rollout next to the reference.

./run.sh python scripts/eval.py --run runs/<run> [--ckpt latest] [--episodes 16] [--seconds 10]

NR as in the paper: return divided by the maximum possible return of the same horizon (reward ≤ 1 per
step); a fall ends the episode, so the remaining steps count as 0. Episodes start at a random phase
(RSI) and use the mean action. One extra episode from φ = 0 is recorded to
debug/<run>_sim.npz and debug/<run>_ref.npz for `simtool render --traj ... --ref ...`.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from deepmimic.env import DeepMimicEnv, EnvConfig
from deepmimic.ppo import PPO, PPOConfig

REPO = Path(__file__).resolve().parents[1]


def rollout(env, agent, steps, options=None, record=False):
    obs, info = env.reset(options=options)
    rewards, qpos, ref_qpos, fallen_at = [], [env.data.qpos.copy()], [env.clip.sample(info["time"]).qpos], None
    for i in range(steps):
        action, _, _ = agent.act(obs[None], deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(action[0])
        rewards.append(reward)
        if record:
            qpos.append(env.data.qpos.copy())
            ref_qpos.append(env.clip.sample(env.time).qpos)
        if terminated:
            fallen_at = (i + 1) / env.config.policy_freq
            break
        if truncated:
            break
    return np.array(rewards), fallen_at, np.array(qpos), np.array(ref_qpos)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    run = Path(args.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    env_cfg = EnvConfig.from_dict({**cfg["env"], "episode_seconds": args.seconds})
    env = DeepMimicEnv(env_cfg)
    env.reset(seed=args.seed)
    state = torch.load(run / "checkpoints" / f"{args.ckpt}.pt", map_location="cpu", weights_only=True)
    agent = PPO(PPOConfig.from_dict(cfg["ppo"]), state["obs_dim"], state["act_dim"], "cpu")
    agent.load_state_dict(state, optimizers=False)
    steps = env.max_steps

    nr, falls, fall_times = [], 0, []
    for _ in range(args.episodes):
        rewards, fallen_at, _, _ = rollout(env, agent, steps)
        nr.append(rewards.sum() / steps)
        if fallen_at is not None:
            falls += 1
            fall_times.append(fallen_at)
    print(f"{run.name} @ {args.ckpt} ({int(state['samples']):,} samples), {args.episodes} episodes of {args.seconds:g} s, RSI:")
    print(f"  NR {np.mean(nr):.3f} ± {np.std(nr):.3f} | falls {falls}/{args.episodes}"
          + (f" | mean time to fall {np.mean(fall_times):.2f} s" if fall_times else ""))

    rewards, fallen_at, qpos, ref_qpos = rollout(env, agent, steps, options={"time": 0.0}, record=True)
    print(f"  from phase 0: NR {rewards.sum() / steps:.3f}, "
          + (f"fell at {fallen_at:.2f} s" if fallen_at else f"no fall in {args.seconds:g} s"))
    out = REPO / "debug"
    out.mkdir(exist_ok=True)
    fps = env_cfg.policy_freq
    np.savez(out / f"{run.name}_sim.npz", qpos=qpos, fps=fps)
    np.savez(out / f"{run.name}_ref.npz", qpos=ref_qpos, fps=fps)
    print(f"  saved debug/{run.name}_sim.npz and debug/{run.name}_ref.npz")
    print(f"  ./run.sh python tools/simtool.py render --model assets/humanoid3d.xml --traj debug/{run.name}_sim.npz "
          f"--ref debug/{run.name}_ref.npz --video --out debug/{run.name}.mp4")


if __name__ == "__main__":
    main()
