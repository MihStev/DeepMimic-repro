"""Live demo: a trained policy controls the character in the MuJoCo viewer, in real time.

./run.sh python scripts/play.py --run runs/<run> [--ckpt latest] [--speed 1.0] [--seconds 30] [--rsi] [--no-ghost]

The reference motion is drawn as a transparent ghost next to the character (--ghost-offset, metres
along x). A fall (early termination, as in training) or the time limit restarts the episode.

Keys:   Enter      restart from phase 0          Page Down  restart from a random phase
        Space      pause / resume                Up / Down  speed x2 / x0.5
Mouse:  left drag rotate, right drag move, scroll zoom.
        Push the character: double-click a body to select it, then Ctrl + right drag (Ctrl + left drag
        applies a torque). Release to let go.

--headless runs one episode without a window and prints the normalized return (for checks).
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record import load_policy  # noqa: E402

KEY_ENTER, KEY_SPACE, KEY_PAGE_DOWN, KEY_UP, KEY_DOWN = 257, 32, 267, 265, 264
GHOST_RGBA = (0.35, 0.65, 1.0, 0.35)
DISPLAY_HZ = 60


def add_ghost(scene, model, ghost_data, opt, pert, offset):
    """Append the geoms of ghost_data (bodies only, no floor) to scene, shifted by offset and tinted."""
    start = scene.ngeom
    mujoco.mjv_addGeoms(model, ghost_data, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scene)
    for i in range(start, scene.ngeom):
        scene.geoms[i].pos[:] += offset
        scene.geoms[i].rgba[:] = GHOST_RGBA


class Controls:
    def __init__(self, speed):
        self.speed, self.paused, self.restart = speed, False, None

    def on_key(self, key):
        if key == KEY_ENTER:
            self.restart = "phase0"
        elif key == KEY_PAGE_DOWN:
            self.restart = "random"
        elif key == KEY_SPACE:
            self.paused = not self.paused
        elif key == KEY_UP:
            self.speed = min(self.speed * 2.0, 4.0)
        elif key == KEY_DOWN:
            self.speed = max(self.speed / 2.0, 0.125)


class LiveDisplay:
    """Hooks env.pd.apply (called before every physics substep) to draw and pace the viewer at DISPLAY_HZ."""

    def __init__(self, env, viewer, controls, ghost, ghost_offset):
        self.env, self.viewer, self.controls = env, viewer, controls
        sim_hz = env.substeps * env.config.policy_freq
        self.every, self.sim_dt = sim_hz // DISPLAY_HZ, 1.0 / sim_hz
        self.ghost = mujoco.MjData(env.model) if ghost else None
        self.offset = np.array([ghost_offset, 0.0, 0.0])
        self.opt, self.pert = mujoco.MjvOption(), mujoco.MjvPerturb()
        self.count, self.clock = 0, None
        self._apply = env.pd.apply
        env.pd.apply = self

    def __call__(self, data):
        self._apply(data)
        if self.count % self.every == 0:
            self.draw(self.env.time + (self.count % self.env.substeps) * self.sim_dt)
            self.pace(self.every * self.sim_dt)
        self.count += 1

    def draw(self, t):
        with self.viewer.lock():
            self.viewer.user_scn.ngeom = 0
            if self.ghost is not None:
                self.ghost.qpos[:] = self.env.reference(t).qpos
                mujoco.mj_kinematics(self.env.model, self.ghost)
                add_ghost(self.viewer.user_scn, self.env.model, self.ghost, self.opt, self.pert, self.offset)
        self.viewer.sync()

    def pace(self, sim_seconds):
        now = time.perf_counter()
        self.clock = now if self.clock is None else self.clock + sim_seconds / self.controls.speed
        if self.clock > now:
            time.sleep(self.clock - now)
        else:
            self.clock = now

    def hold(self, seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end and self.viewer.is_running():
            self.viewer.sync()
            time.sleep(1.0 / DISPLAY_HZ)
        self.clock = None


def reset(env, mode, rng):
    t0 = float(rng.uniform(0.0, env.clip.duration)) if mode == "random" else 0.0
    obs, _ = env.reset(options={"time": t0})
    return obs


def run_episode(env, agent, obs):
    """One policy step; returns (obs, reward, done, fallen)."""
    action, _, _ = agent.act(obs[None], deterministic=True)
    obs, reward, terminated, truncated, _ = env.step(action[0])
    return obs, reward, terminated or truncated, terminated


def headless(env, agent):
    obs, rewards = reset(env, "phase0", None), []
    while True:
        obs, reward, done, fallen = run_episode(env, agent, obs)
        rewards.append(reward)
        if done:
            break
    print(f"headless: {len(rewards)} steps, NR {np.sum(rewards) / env.max_steps:.3f}"
          + (f", fell at {env.time:.2f} s" if fallen else ", no fall"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (0.25 = slow motion)")
    parser.add_argument("--seconds", type=float, default=30.0, help="episode length before an automatic restart")
    parser.add_argument("--rsi", action="store_true", help="start every episode at a random phase")
    parser.add_argument("--no-ghost", action="store_true", help="hide the reference ghost")
    parser.add_argument("--ghost-offset", type=float, default=1.5)
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()

    env, agent, samples = load_policy(args.run, args.ckpt, args.seconds)
    print(f"{Path(args.run).name} @ {args.ckpt} ({samples:,} samples)")
    if args.headless:
        headless(env, agent)
        return

    import mujoco.viewer

    controls = Controls(args.speed)
    rng = np.random.default_rng()
    mode = "random" if args.rsi else "phase0"
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=controls.on_key,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        viewer.cam.trackbodyid = int(env.model.jnt_bodyid[0])
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 5.0, 90.0, -10.0
        display = LiveDisplay(env, viewer, controls, not args.no_ghost, args.ghost_offset)
        obs = reset(env, mode, rng)
        while viewer.is_running():
            if controls.restart:
                obs, controls.restart = reset(env, controls.restart, rng), None
                display.clock = None
            if controls.paused:
                display.hold(0.05)
                continue
            obs, _, done, fallen = run_episode(env, agent, obs)
            if done:
                display.hold(1.5 if fallen else 0.5)
                obs = reset(env, mode, rng)


if __name__ == "__main__":
    main()
