"""DeepMimic imitation environment (gymnasium.Env).

reset: reference state initialization (RSI, φ0 ~ U[0, 1)) or φ0 = 0; the character is lifted if the
       reference pose penetrates the floor.
step:  normalized action a ∈ [-1, 1]^28 -> PD targets mid + half·a (half-ranges from the source model),
       20 PD substeps at 600 Hz (policy at 30 Hz), then reward against the reference at the new time.
       Early termination: floor contact of any body except the feet (original --fall_contact_bodies);
       the reward of the terminating step is 0, as in cSceneImitate::CalcReward.
       At every new cycle of the reference its root is moved horizontally onto the character's root
       (original --sync_char_root_pos, cSceneImitate::SyncKinCharNewCycle); otherwise the drift of
       the character accumulates, the root reward goes to 0 and returns depend on unobserved drift.
"""
from dataclasses import asdict, dataclass, fields

import gymnasium as gym
import mujoco
import numpy as np

from deepmimic.character import OUTPUT_XML, SIM_FREQ, action_bounds, qpos_to_dof
from deepmimic.motion import KinematicsProbe, MotionClip, clip_path
from deepmimic.mjutil import body_ids
from deepmimic.obs import ObservationBuilder
from deepmimic.pd import PDController
from deepmimic.reward import PRESETS, ImitationReward

FALL_CHECK_EVERY = 5
"""Substeps between floor contact checks (120 Hz); a fall contact lasts far longer than 8 ms."""


@dataclass
class EnvConfig:
    clip: str = "walk"
    reward: str = "original"
    rsi: bool = True
    early_termination: bool = True
    et_exclude_bodies: tuple = ("right_foot", "left_foot")
    episode_seconds: float = 20.0
    policy_freq: int = 30
    kp_scale: float = 1.0
    sync_root_pos: bool = True

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown env config keys: {sorted(unknown)}")
        d = dict(d)
        if "et_exclude_bodies" in d:
            d["et_exclude_bodies"] = tuple(d["et_exclude_bodies"])
        return cls(**d)


class DeepMimicEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: EnvConfig | dict | None = None, model_path=OUTPUT_XML):
        if not isinstance(config, EnvConfig):
            config = EnvConfig.from_dict(config or {})
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.clip = MotionClip(self.model, clip_path(config.clip))
        self.pd = PDController(self.model, kp_scale=config.kp_scale)
        self.reward_fn = ImitationReward(self.model, PRESETS[config.reward])
        self.probe = KinematicsProbe(self.model)
        self.obs_builder = ObservationBuilder(self.model)
        self.joints = self.pd.joints

        if SIM_FREQ % config.policy_freq or (SIM_FREQ // config.policy_freq) % FALL_CHECK_EVERY:
            raise ValueError(f"policy_freq {config.policy_freq}: substeps must divide {SIM_FREQ} and be a "
                             f"multiple of {FALL_CHECK_EVERY}")
        self.substeps = SIM_FREQ // config.policy_freq
        self.dt = 1.0 / config.policy_freq
        self.set_episode_seconds(config.episode_seconds)

        low, high = action_bounds(self.model, self.joints)
        self.action_mid, self.action_half = 0.5 * (high + low), 0.5 * (high - low)
        n = len(low)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.obs_builder.size,), np.float32)

        self.floor_geom = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        safe = set(body_ids(self.model, list(config.et_exclude_bodies)).tolist()) | {0}
        self.fall_geom = np.array([int(b) not in safe for b in self.model.geom_bodyid])
        self.time = 0.0
        self.steps = 0
        self.ref_shift = np.zeros(2)
        self._ref_cycle = 0

    def reference(self, t):
        """Reference state at time t, shifted by the current root sync offset."""
        ref = self.clip.sample(t)
        ref.qpos[:2] += self.ref_shift
        return ref

    def _advance_reference(self):
        """Reference at the current time; on a new cycle its root is first synced to the character's root."""
        ref = self.clip.sample(self.time)
        if self.config.sync_root_pos and ref.cycle != self._ref_cycle:
            self.ref_shift = self.data.qpos[:2] - ref.qpos[:2]
        self._ref_cycle = ref.cycle
        ref.qpos[:2] += self.ref_shift
        return ref

    def set_episode_seconds(self, seconds):
        """Time limit (truncation); applies to the running episode too. Used by the episode curriculum."""
        self.max_steps = max(1, int(round(seconds * self.config.policy_freq)))

    def dof_to_action(self, dof):
        return (np.asarray(dof) - self.action_mid) / self.action_half

    def action_to_dof(self, action):
        return self.action_mid + self.action_half * np.clip(action, -1.0, 1.0)

    def reference_action(self, t=None):
        """Normalized action whose PD targets equal the reference pose at time t (default: next step)."""
        t = self.time + self.dt if t is None else t
        return self.dof_to_action(qpos_to_dof(self.joints, self.clip.sample(t).qpos))

    def _floor_contacts(self):
        c = self.data.contact
        n = self.data.ncon
        if n == 0:
            return np.zeros(0, dtype=int), np.zeros(0)
        g1, g2 = c.geom1[:n], c.geom2[:n]
        other = np.where(g1 == self.floor_geom, g2, np.where(g2 == self.floor_geom, g1, -1))
        mask = other >= 0
        return other[mask], c.dist[:n][mask]

    def _fallen(self):
        geoms, _ = self._floor_contacts()
        return bool(np.any(self.fall_geom[geoms]))

    def _lift_out_of_floor(self):
        mujoco.mj_forward(self.model, self.data)
        _, dist = self._floor_contacts()
        if dist.size and dist.min() < 0.0:
            self.data.qpos[2] -= dist.min()
            mujoco.mj_forward(self.model, self.data)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "time" in options:
            t0 = float(options["time"])
        elif self.config.rsi:
            t0 = float(self.np_random.uniform(0.0, self.clip.duration))
        else:
            t0 = 0.0
        ref = self.clip.sample(t0)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = ref.qpos
        self.data.qvel[:] = ref.qvel
        self._lift_out_of_floor()
        self.pd.set_target(qpos_to_dof(self.joints, ref.qpos))
        self.time, self.steps = t0, 0
        self.ref_shift = np.zeros(2)
        self._ref_cycle = ref.cycle
        self.probe(self.data)
        return self.obs_builder(self.data, ref.phase), {"phase": ref.phase, "time": t0}

    def step(self, action):
        self.pd.set_target(self.action_to_dof(action))
        fallen = False
        for i in range(self.substeps):
            self.pd.apply(self.data)
            mujoco.mj_step(self.model, self.data)
            if self.config.early_termination and not fallen and (i + 1) % FALL_CHECK_EVERY == 0:
                fallen = self._fallen()
        self.time += self.dt
        self.steps += 1

        ref = self._advance_reference()
        kin = self.probe(self.data)
        ref_kin = self.clip.kinematics(ref.qpos, ref.qvel)
        terms = self.reward_fn(self.data.qpos, self.data.qvel, kin, ref, ref_kin)
        obs = self.obs_builder(self.data, ref.phase)

        unstable = not (np.all(np.isfinite(obs)) and np.all(np.isfinite(self.data.qacc)))
        terminated = fallen or unstable
        if unstable:
            obs = np.zeros_like(obs)
        reward = 0.0 if terminated else terms.total
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {f"r_{k}": v for k, v in terms.as_dict().items()}
        info.update(phase=ref.phase, fallen=fallen, unstable=unstable)
        return obs, reward, terminated, truncated, info

    def config_dict(self):
        return asdict(self.config)
