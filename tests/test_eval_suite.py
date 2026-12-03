"""Checks the statistics and the flip counter of scripts/eval_suite.py. Run: ./run.sh python tests/test_eval_suite.py"""
import sys
from pathlib import Path

import numpy as np

from _runner import run
from deepmimic.env import DeepMimicEnv, EnvConfig
from deepmimic.rotations import quat_from_expmap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_suite import bootstrap_ci, lateral_turn, reference_turn_per_cycle, summarize, wilson_ci  # noqa: E402


def test_wilson_interval_known_values():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = wilson_ci(5, 10)
    assert abs(lo - 0.2366) < 1e-3 and abs(hi - 0.7634) < 1e-3


def test_bootstrap_interval_brackets_the_mean():
    x = np.random.default_rng(1).normal(0.7, 0.1, 200)
    lo, hi = bootstrap_ci(x)
    assert lo < x.mean() < hi and hi - lo < 0.05


def test_lateral_turn_is_local_pitch():
    yaw = quat_from_expmap(np.array([0.0, 0.0, 1.2]))
    pitch = quat_from_expmap(np.array([0.0, -0.3, 0.0]))
    assert abs(lateral_turn(yaw, _mul(yaw, pitch)) + 0.3) < 1e-9


def test_reference_backflip_turns_once_per_cycle():
    env = DeepMimicEnv(EnvConfig(clip="backflip"))
    turn = np.degrees(reference_turn_per_cycle(env, int(round(env.clip.duration / env.dt))))
    assert -400 < turn < -320


def test_summary_counts():
    rows = [dict(ckpt="a", samples=1, mode="rsi", nr=0.5, fell=1, fall_time=2.0, flips=2, flips_ok=1,
                 r_pose=0.8, r_vel="", r_ee=0.5, r_com=0.5, r_root=0.5),
            dict(ckpt="a", samples=1, mode="rsi", nr=0.7, fell=0, fall_time="", flips=3, flips_ok=3,
                 r_pose=0.6, r_vel=0.2, r_ee=0.5, r_com=0.5, r_root=0.5)]
    s = summarize(rows)[0]
    assert abs(s["nr"] - 0.6) < 1e-12 and s["fall_rate"] == 0.5 and abs(s["flip_rate"] - 0.8) < 1e-12
    assert s["fall_time"] == 2.0 and abs(s["r_pose"] - 0.7) < 1e-12 and abs(s["r_vel"] - 0.2) < 1e-12


def _mul(a, b):
    from deepmimic.rotations import quat_mul

    return quat_mul(a, b)


if __name__ == "__main__":
    run(globals())
