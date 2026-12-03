"""Large evaluation of checkpoints: one CSV row per episode, summary with confidence intervals.

./run.sh python scripts/eval_suite.py --run runs/<run> [--ckpts latest iter_012000 ... | --every 4]
    [--seeds 1 2 3] [--episodes 10] [--seconds 20] [--workers 14] [--tag final]

Writes runs/<run>/eval/<tag>.csv and prints, per checkpoint:
  NR (normalized return, as scripts/eval.py) with a bootstrap 95% CI over episodes,
  fall rate and flip success rate with Wilson 95% CIs, mean time to fall, mean reward terms.
Episodes start at a random phase (RSI, seeded per seed) with the deterministic action; with --phase0
one extra episode per checkpoint starts at phase 0 (deterministic, so a single episode suffices).

Flip success, counted per complete reference cycle inside the episode: the root turns about its
lateral axis by at least 80% of the reference's turn in that cycle (same direction) and the character
does not fall before the cycle ends. A fall ends the episode, so its cycle counts as a failure.
"""
import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

TERMS = ("pose", "vel", "ee", "com", "root")
FLIP_FRACTION = 0.8


def lateral_turn(q_prev, q):
    from deepmimic.rotations import quat_conj, quat_mul, quat_to_expmap

    return float(quat_to_expmap(quat_mul(quat_conj(q_prev), q))[1])


def reference_turn_per_cycle(env, steps_per_cycle):
    clip, total = env.clip, 0.0
    q_prev = clip.sample(0.0).qpos[3:7]
    for i in range(1, steps_per_cycle + 1):
        q = clip.sample(i * env.dt).qpos[3:7]
        total += lateral_turn(q_prev, q)
        q_prev = q
    return total


def run_episode(env, agent, options, ref_turn):
    obs, info = env.reset(options=options)
    t0, duration = info["time"], env.clip.duration
    cycle, turn, q_prev = int(np.floor(t0 / duration + 1e-9)), 0.0, env.data.qpos[3:7].copy()
    full_cycle = np.isclose(t0 % duration, 0.0) or np.isclose(t0 % duration, duration)
    flips_done = flips_ok = 0
    rewards, terms, fall_time = [], {k: [] for k in TERMS}, None
    for i in range(env.max_steps):
        action, _, _ = agent.act(obs[None], deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action[0])
        q = env.data.qpos[3:7].copy()
        turn += lateral_turn(q_prev, q)
        q_prev = q
        rewards.append(reward)
        if not terminated:
            for k in TERMS:
                terms[k].append(info[f"r_{k}"])
        if terminated:
            fall_time = env.time - t0
            if full_cycle:
                flips_done += 1
            break
        new_cycle = int(np.floor(env.time / duration + 1e-9))
        if new_cycle != cycle:
            if full_cycle:
                flips_done += 1
                flips_ok += int(np.sign(turn) == np.sign(ref_turn) and abs(turn) >= FLIP_FRACTION * abs(ref_turn))
            cycle, turn, full_cycle = new_cycle, 0.0, True
        if truncated:
            break
    row = {"start": t0, "nr": float(np.sum(rewards)) / env.max_steps, "fell": int(fall_time is not None),
           "fall_time": fall_time if fall_time is not None else "", "flips": flips_done, "flips_ok": flips_ok}
    row.update({f"r_{k}": float(np.mean(v)) if v else "" for k, v in terms.items()})
    return row


def evaluate(task):
    run, ckpt, seed, episodes, seconds, phase0 = task
    import torch

    torch.set_num_threads(1)
    from record import load_policy

    env, agent, samples = load_policy(run, ckpt, seconds)
    env.reset(seed=seed)
    ref_turn = reference_turn_per_cycle(env, int(round(env.clip.duration / env.dt)))
    rows = []
    for e in range(episodes):
        rows.append({"mode": "rsi", "episode": e, **run_episode(env, agent, None, ref_turn)})
    if phase0:
        rows.append({"mode": "phase0", "episode": 0, **run_episode(env, agent, {"time": 0.0}, ref_turn)})
    for r in rows:
        r.update(run=Path(run).name, ckpt=ckpt, samples=samples, seed=seed, seconds=seconds)
    return rows


def bootstrap_ci(x, n=2000, rng=np.random.default_rng(0)):
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(rows):
    out = []
    for ckpt in dict.fromkeys(r["ckpt"] for r in rows):
        rs = [r for r in rows if r["ckpt"] == ckpt and r["mode"] == "rsi"]
        p0 = [r for r in rows if r["ckpt"] == ckpt and r["mode"] == "phase0"]
        nr = np.array([r["nr"] for r in rs])
        falls = sum(r["fell"] for r in rs)
        flips, ok = sum(r["flips"] for r in rs), sum(r["flips_ok"] for r in rs)
        lo, hi = bootstrap_ci(nr)
        s = {"ckpt": ckpt, "samples": rs[0]["samples"], "episodes": len(rs), "nr": nr.mean(), "nr_lo": lo,
             "nr_hi": hi, "nr_std": nr.std(), "fall_rate": falls / len(rs), "flips": flips,
             "flip_rate": ok / flips if flips else float("nan"),
             "fall_time": np.mean([r["fall_time"] for r in rs if r["fell"]]) if falls else float("nan"),
             "nr_phase0": np.mean([r["nr"] for r in p0]) if p0 else float("nan")}
        s["fall_lo"], s["fall_hi"] = wilson_ci(falls, len(rs))
        s["flip_lo"], s["flip_hi"] = wilson_ci(ok, flips)
        for k in TERMS:
            vals = [r[f"r_{k}"] for r in rs if r[f"r_{k}"] != ""]
            s[f"r_{k}"] = float(np.mean(vals)) if vals else float("nan")
        out.append(s)
    return sorted(out, key=lambda s: s["samples"])


def print_summary(summary, seconds):
    print(f"{'checkpoint':>14} {'samples':>8} {'eps':>4} | NR ({seconds:g} s) [95% CI]   | falls [95% CI]    "
          f"| flip success [95% CI] | phase0 | pose  vel   ee    com   root")
    for s in summary:
        print(f"{s['ckpt']:>14} {s['samples'] / 1e6:7.1f}M {s['episodes']:4d} | "
              f"{s['nr']:.3f} [{s['nr_lo']:.3f}, {s['nr_hi']:.3f}] | "
              f"{s['fall_rate']:5.1%} [{s['fall_lo']:.0%}, {s['fall_hi']:.0%}] | "
              f"{s['flip_rate']:6.1%} [{s['flip_lo']:.0%}, {s['flip_hi']:.0%}] ({s['flips']:4d}) | "
              f"{s['nr_phase0']:.3f}  | " + " ".join(f"{s[f'r_{k}']:.3f}" for k in TERMS))


def select_checkpoints(run, ckpts, every):
    if ckpts:
        return ckpts
    names = sorted(p.stem for p in (Path(run) / "checkpoints").glob("iter_*.pt"))
    return names[every - 1::every] + ["latest"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpts", nargs="*", default=None)
    parser.add_argument("--every", type=int, default=4, help="without --ckpts: every n-th iter_* checkpoint + latest")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--episodes", type=int, default=10, help="RSI episodes per seed and checkpoint")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--phase0", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--tag", default="eval")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ckpts = select_checkpoints(args.run, args.ckpts, args.every)
    tasks = [(args.run, c, s, args.episodes, args.seconds, args.phase0 and s == args.seeds[0])
             for c in ckpts for s in args.seeds]
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(evaluate, tasks), 1):
            rows.extend(result)
            print(f"\r{i}/{len(tasks)} tasks", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    out = Path(args.run) / "eval" / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', args.tag)}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["run", "ckpt", "samples", "seed", "mode", "episode", "seconds", "start", "nr", "fell", "fall_time",
              "flips", "flips_ok"] + [f"r_{k}" for k in TERMS]
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{Path(args.run).name}: {len(rows)} episodes -> {out}")
    print_summary(summarize(rows), args.seconds)


if __name__ == "__main__":
    main()
