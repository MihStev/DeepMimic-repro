# DeepMimic in MuJoCo (MVA Robotics)

Reimplementation of *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based
Character Skills* (Peng et al., SIGGRAPH 2018) with MuJoCo and PyTorch. Goal: a simulated
humanoid learns a **backflip** by imitating a motion-capture clip, with reference state
initialization (RSI) and early termination (ET).

- Paper summary and deviations of our implementation: [docs/paper_summary.md](docs/paper_summary.md)
- Plan, design decisions, existing implementations, data analysis: [docs/plan.md](docs/plan.md)

(`docs/` and `CLAUDE.md` are working notes in Serbian; code and this README are in English.)

## Setup (Ubuntu / WSL2)

```bash
git clone https://github.com/MihStev/DeepMimic-repro.git ~/deepmimic && cd ~/deepmimic
conda env create -f environment.yml
chmod +x run.sh scripts/*.sh
./scripts/setup_data.sh
```

**MimicKit data must be downloaded manually.** The link is in the
[MimicKit README](https://github.com/xbpeng/MimicKit#installation), step "Download assets and motion data".
Unzip `MimicKit_Data.zip` so that `third_party/MimicKit_Data/motions/humanoid/humanoid_backflip.pkl` exists:
```bash
unzip -q /mnt/c/Users/<windows-user>/Downloads/MimicKit_Data.zip -d third_party/
```

Check (should print `True` and the MuJoCo version):
```bash
./run.sh python -c "import torch, mujoco; print(torch.cuda.is_available(), mujoco.__version__)"
```

All Python commands go through `./run.sh`, which activates the `deepmimic` conda environment and
puts the repo root on `PYTHONPATH`.

## Layout

| Path | Contents |
|---|---|
| `deepmimic/` | Implementation: model, PD control, reference motion, (reward, environment, PPO: in progress) |
| `assets/humanoid3d.xml` | Generated MJCF model (do not edit by hand; built by `deepmimic/character.py`) |
| `configs/` | YAML experiment configs |
| `scripts/` | Entry points: data setup, checks, training, evaluation |
| `tests/` | Unit tests |
| `tools/simtool.py` | Inspect, render and manipulate MuJoCo scenes (debugging) |
| `docs/` | Paper summary, plan (Serbian) |
| `third_party/` | Original data (not in git) |
| `runs/` | Training results (not in git) |
| `debug/` | Images, videos and trajectories from checks and `simtool` (not in git) |

## Data and licenses

| Source | What we use | License |
|---|---|---|
| [xbpeng/MimicKit](https://github.com/xbpeng/MimicKit) data archive | MJCF model of the DeepMimic humanoid (`assets/humanoid/humanoid.xml`) and motion clips (`motions/humanoid/*.pkl`) | Apache 2.0 (`motions/humanoid/sie` is CC BY-NC, not used) |
| [xbpeng/DeepMimic](https://github.com/xbpeng/DeepMimic) | original skeleton, clips, PD gains and PPO hyperparameters (reference only) | MIT |

Known data quirks (handled or documented):
- `humanoid_walk.pkl` has NaN in all three neck dofs; the loader replaces them with 0 and warns.
- Wrap clips do not close perfectly: backflip last vs. first frame differs by 6° (left ankle),
  run by 22° (right shoulder). This shows up as a small pose jump at the cycle boundary.
- Reference feet penetrate the floor by up to 2–6 cm in some frames (walk ≈ 1–2 cm throughout).
- `.pkl`/`.pt` files are pickles and can execute code when loaded; clips are loaded with a
  restricted unpickler that only allows numpy types.

## Implementation

### P1: humanoid model and PD control

| File | Purpose |
|---|---|
| `deepmimic/character.py` | MimicKit `humanoid.xml` → `assets/humanoid3d.xml`: hinge triplets become `ball` joints (damping = kd), motors with torque limits, kp stored in `<custom>`, floor, light, 600 Hz `implicitfast`, 'stand' keyframe. Also `actuated_joints()`, `stand_dof()`, `dof_to_qpos()`, `qpos_to_dof()` |
| `deepmimic/pd.py` | `PDController`: `set_target(dof28)` once per policy step, `apply(data)` before every `mj_step` |
| `deepmimic/rotations.py` | quaternions `(w,x,y,z)`, exp-maps, slerp; vectorized |
| `deepmimic/mjutil.py` | shared MuJoCo helpers |
| `scripts/check_character.py` | builds the model, checks structure, standing test with/without PD, throughput |
| `tests/test_rotations.py` | rotations against MuJoCo reference functions |

```bash
./run.sh python -m deepmimic.character            # (re)build assets/humanoid3d.xml
./run.sh python scripts/check_character.py        # P1 check
./run.sh python tests/test_rotations.py           # rotation and heading tests
./run.sh python tools/simtool.py view --model assets/humanoid3d.xml --pd   # PD holds 'stand'; Ctrl + right-drag pushes a body
```

### P2: reference motion

| File | Purpose |
|---|---|
| `deepmimic/motion.py` | `MotionClip(model, path)`: safe `.pkl` loading, conversion to our qpos, `sample(t)` → `RefState(qpos, qvel, phase, cycle)` (slerp, wrap cycles with root offset, velocity = exact derivative of the interpolation), `kinematics(qpos)` → end effectors, CoM, body poses; `trajectory(seconds, fps)`; `clip_path("backflip")` |
| `scripts/check_motion.py` | per clip: cycle closure, boundary continuity, qpos/qvel consistency, floor penetration; exports `debug/<clip>_ref.npz` |

```bash
./run.sh python scripts/check_motion.py backflip walk run
./run.sh python tools/simtool.py view --model assets/humanoid3d.xml --traj debug/backflip_ref.npz
./run.sh python tools/simtool.py render --model assets/humanoid3d.xml --traj debug/backflip_ref.npz --video --out debug/backflip.mp4
```

### P3: imitation reward (in progress, written by us)

| File | Purpose |
|---|---|
| `deepmimic/reward.py` | `ImitationReward(model, config)`: pose, velocity, end effector, CoM and root terms. Presets `PAPER` (Eq. 5-9 of the paper) and `ORIGINAL` (`SceneImitate.cpp` of the original code); comparison in `docs/plan.md` |
| `deepmimic/motion.py` | `KinematicsProbe(model)(data)` → `Kinematics` (end effectors, CoM, CoM velocity) for simulated states |
| `tests/test_reward.py` | acceptance tests: identity gives 1, single-joint errors, world vs. heading frame, speed |
| `tests/test_kinematics.py` | CoM velocity against finite differences, end effector layout |

```bash
./run.sh python tests/test_reward.py       # OK / TODO / FAIL per test
./run.sh python tests/test_kinematics.py
```

## Tools

### `tools/simtool.py`: inspect and debug simulations

| Command | What it does |
|---|---|
| `./run.sh python tools/simtool.py info --model <xml>` | masses, height, joints, actuators |
| `./run.sh python tools/simtool.py render --model <xml> --traj <npz> --out debug/x.png` | frame grid (PNG) |
| `./run.sh python tools/simtool.py render --model <xml> --traj <npz> --video --out debug/x.mp4` | video |
| `./run.sh python tools/simtool.py render ... --ref <npz>` | simulation on the left, reference on the right |
| `./run.sh python tools/simtool.py scene --model <xml> --seconds 2 --out debug/s.npz` | simulate from a given state; `--set joint=v`, `--push body:fx,fy,fz:t0:dt`, `--lift h`, `--hold` (position actuators only) |
| `./run.sh python tools/simtool.py view --model <xml> [--traj <npz> \| --pd]` | interactive window; physics (`Space` pauses, `Ctrl` + right-drag pushes), trajectory playback, or PD holding 'stand' |

A trajectory (`.npz`) holds `qpos (T, nq)`, optional `qvel (T, nv)` and `fps`.
Models with a keyframe start from keyframe 0.

## Status

| Package | State |
|---|---|
| Environment, data, debug tools | ✅ |
| MimicKit data downloaded and analyzed; decisions D0 and D1 (a) | ✅ |
| P1 humanoid model (`ball` joints + PD) | ✅ stands under PD; ~1050 policy steps/s per process |
| P2 reference motion | ✅ backflip/walk/run sampled, cycles continuous, qpos/qvel consistent |
| P3 reward and observation | ⏳ `reward.py` done (13/13 tests, written by Claude at the user's request); `obs.py` still open |
| P4 environment | — |
| P5 PPO | — |
| P6 training (walk → backflip) | — |
| P7 evaluation, poster | — |
