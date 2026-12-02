"""Checks the episode length curriculum. Run: ./run.sh python tests/test_curriculum.py"""
import functools
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

from _runner import run
from deepmimic.curriculum import EpisodeCurriculum
from deepmimic.env import DeepMimicEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def test_schedule_matches_original():
    c = EpisodeCurriculum()
    assert c.seconds(0) == 0.5
    assert c.seconds(32e6) == 20.0
    assert c.seconds(100e6) == 20.0
    assert np.isclose(c.seconds(16e6), 0.5 + 19.5 / 16)
    assert np.isclose(c.seconds(24e6), 0.5 + 19.5 * 0.75 ** 4)
    assert np.all(np.diff([c.seconds(s) for s in np.linspace(0, 32e6, 50)]) > 0)


def test_config_end_defaults_to_episode_seconds():
    _, env_cfg, _, curriculum = load_config(REPO / "configs" / "backflip_curriculum.yaml")
    assert curriculum.end_seconds == env_cfg.episode_seconds == 20.0
    assert curriculum.start_seconds == 0.5 and curriculum.anneal_samples == 32e6
    assert load_config(REPO / "configs" / "backflip.yaml")[3] is None


def test_env_truncates_at_new_limit():
    env = DeepMimicEnv({"clip": "walk", "early_termination": False})
    env.set_episode_seconds(0.5)
    env.reset(seed=0, options={"time": 0.0})
    for step in range(1, 16):
        *_, truncated, _ = env.step(env.reference_action())
        assert truncated == (step == 15), step
    env.set_episode_seconds(1e-3)
    assert env.max_steps == 1


def test_vector_env_call_reaches_workers():
    fns = [functools.partial(DeepMimicEnv, {"clip": "walk"}) for _ in range(2)]
    envs = gym.vector.AsyncVectorEnv(fns, context="spawn", autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    try:
        envs.call("set_episode_seconds", 1.0)
        assert list(envs.get_attr("max_steps")) == [30, 30]
    finally:
        envs.close()


if __name__ == "__main__":
    run(globals())
