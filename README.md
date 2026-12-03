# DeepMimic in MuJoCo (MVA Robotics)

Reimplementation of *DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based
Character Skills* (Peng et al., SIGGRAPH 2018) with MuJoCo and PyTorch. Goal: a simulated
humanoid learns a **backflip** by imitating a motion-capture clip, with reference state
initialization (RSI) and early termination (ET).

- Paper summary and deviations of our implementation: [docs/paper_summary.md](docs/paper_summary.md)
- Plan, design decisions, existing implementations, data analysis: [docs/plan.md](docs/plan.md)

(`docs/` and `CLAUDE.md` are working notes in Serbian; code and this README are in English.)

Authors: Mihajlo Stevanović, Đorđe Sabatuš.

## Results

![Learned backflip (left) next to the reference motion (right)](docs/figures/backflip.gif)

Final policies, deterministic actions, 20 s episodes started at a random reference phase (RSI),
200 episodes per run (5 seeds x 40); `scripts/eval_suite.py`. A flip counts as successful when
the root turns by at least 80% of the reference's turn within a reference cycle (1.75 s) without a fall.

| Run | Changes | NR [95% CI] | Falls | Successful flips | NR from phase 0 |
|---|---|---|---|---|---|
| 1 (100M) | baseline, damping not torque-limited | 0.348 [0.320, 0.372] | 23.0% | 0% | 0.487 |
| 2 (62M) | + total torque limit, episode length curriculum | 0.593 [0.568, 0.614] | 7.0% | 0% | 0.640 |
| **3 (100M)** | + adaptive actor learning rate (KL target), reference root sync | **0.762** [0.728, 0.790] | 8.0% | **99.6%** (1933 cycles) | 0.833 |

Paper: backflip NR 0.729 (its evaluation protocol is not fully specified, so the numbers are only
roughly comparable). Run 2 reaches NR 0.59 without a single flip, the same point the paper makes in
its RSI ablation: return alone is not a sufficient metric. 12 of run 3's 16 falls start inside two
narrow phase windows (takeoff and landing) from which the reference actions do not recover either;
excluding episodes with a fall, NR is 0.826.

![Learning curves: normalized return and flip success rate vs. training samples](docs/figures/learning_curve.png)

Run 3 makes its first flips at 11.5M samples and flips in ~100% of cycles from 16M on; runs 1 and 2
never flip. Root pitch and height of the final policy against the reference:

![Root pitch and height of rollouts vs. the reference](docs/figures/flip_pitch_height.png)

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
| `docs/` | Paper summary, plan (Serbian); `docs/figures/`: README figures (copied from `debug/poster/`) |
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
| `deepmimic/character.py` | MimicKit `humanoid.xml` → `assets/humanoid3d.xml`: hinge triplets become `ball` joints (damping = kd), unlimited motors, kp and torque limits stored in `<custom>`, floor, light, 600 Hz `implicitfast`, 'stand' keyframe. Also `actuated_joints()`, `stand_dof()`, `dof_to_qpos()`, `qpos_to_dof()` |
| `deepmimic/pd.py` | `PDController`: `set_target(dof28)` once per policy step, `apply(data)` before every `mj_step`; the total PD torque (kp and kd terms) is clamped to the joint's limit, as the original stable PD |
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

### P3–P5: reward, observation, environment, PPO

| File | Purpose |
|---|---|
| `deepmimic/reward.py` | `ImitationReward(model, config)`: pose, velocity, end effector, CoM and root terms. Presets `PAPER` (Eq. 5-9 of the paper) and `ORIGINAL` (`SceneImitate.cpp` of the original code, used for training); comparison in `docs/plan.md` |
| `deepmimic/obs.py` | `ObservationBuilder`: the original state (227 numbers) in the root's heading frame |
| `deepmimic/env.py` | `DeepMimicEnv(EnvConfig)`: gymnasium env; RSI, 20 PD substeps (600 Hz, policy 30 Hz), ET on floor contact of any body except the feet, normalized actions in [-1, 1]; the reference root is moved onto the character at every new cycle (`sync_root_pos`, as the original) |
| `deepmimic/ppo.py` | `PPO`: fixed σ = 0.05, actor/critic MLP 1024-512, GAE(λ), clipped objective, running observation normalization, Adam; optional adaptive actor lr (`kl_target`) |
| `deepmimic/motion.py` | `KinematicsProbe(model)(data)` → `Kinematics` (end effectors, CoM, CoM velocity) for simulated states |
| `scripts/train.py` | training with `AsyncVectorEnv`; writes `runs/<name>-<time>/` (config, git state, tensorboard, checkpoints) |
| `scripts/eval.py` | NR, falls, time to fall; records a rollout next to the reference for `simtool render` |
| `scripts/eval_suite.py` | large evaluation in parallel: CSV per episode (NR, falls, flip success per cycle, reward terms), summary with bootstrap / Wilson 95% CIs |
| `scripts/plot_learning_curve.py` | NR and flip success rate vs. samples from `eval_suite.py` CSVs (poster figure) |
| `scripts/record.py` | same rollout as `eval.py`, recorded between policy steps (e.g. 60 or 200 Hz) for smooth videos |
| `scripts/play.py` | live demo: the policy runs in the MuJoCo viewer in real time, reference as a transparent ghost; push the character with the mouse |
| `deepmimic/curriculum.py` | `EpisodeCurriculum`: the original episode length curriculum, limit 0.5 s → 20 s as (samples / 32M)^4; enabled by a `curriculum:` section in the config |
| `configs/walk.yaml`, `configs/backflip.yaml`, `configs/backflip_curriculum.yaml`, `configs/backflip_adaptive.yaml` | experiment configs (every parameter is here) |
| `tests/test_reward.py`, `test_env.py`, `test_ppo.py`, `test_kinematics.py`, `test_curriculum.py`, `test_record.py`, `test_eval_suite.py` | acceptance tests |

```bash
./run.sh python tests/test_reward.py && ./run.sh python tests/test_env.py && ./run.sh python tests/test_ppo.py

# training (always in tmux; ~3.2k samples/s on 8 cores, ~12M samples per hour)
tmux new -s backflip "cd ~/deepmimic && ./run.sh python -W ignore scripts/train.py --config configs/backflip.yaml 2>&1 | tee runs/backflip.log"
tmux attach -t backflip          # watch; detach with Ctrl+b then d
tail -f runs/backflip.log        # or just follow the log
./run.sh tensorboard --logdir runs   # http://localhost:6006

# Weights & Biases: stream a run's tensorboard scalars live (separate process, training untouched)
./run.sh wandb login                 # once; paste your own API key from https://wandb.ai/authorize
tmux new -d -s wandb "cd ~/deepmimic && ./run.sh python -W ignore tools/wandb_sync.py --run runs/<run>"
./run.sh python tools/wandb_sync.py --run runs/<run> --once   # one-off sync, e.g. after training
./run.sh python scripts/train.py --config configs/backflip.yaml --resume runs/<run>/checkpoints/latest.pt

# episode length curriculum (original DeepMimic): new run, or resume a run trained without it
# (the curriculum then starts at the resumed sample count; its origin is stored in checkpoints)
tmux new -s backflip_cur "cd ~/deepmimic && ./run.sh python -W ignore scripts/train.py --config configs/backflip_curriculum.yaml 2>&1 | tee runs/backflip_cur.log"
./run.sh python scripts/train.py --config configs/backflip_curriculum.yaml --resume runs/<run>/checkpoints/latest.pt

# curriculum + adaptive actor lr (KL target 0.01): current backflip run
tmux new -d -s backflip_kl "cd ~/deepmimic && ./run.sh python -W ignore scripts/train.py --config configs/backflip_adaptive.yaml 2>&1 | tee runs/backflip_kl.log"

# poster figure: root pitch and height of rollouts vs. the reference (npz files from eval.py)
./run.sh python scripts/plot_flip.py --ref debug/<run>_ref.npz --traj "run 2=debug/<run>_sim.npz" --out debug/poster/flip_pitch_height.png

# evaluation and video (sim left, reference right)
./run.sh python scripts/eval.py --run runs/<run> --episodes 16 --seconds 10
./run.sh python tools/simtool.py render --model assets/humanoid3d.xml --traj debug/<run>_sim.npz --ref debug/<run>_ref.npz --video --out debug/<run>.mp4

# large evaluation: final policy (5 seeds x 40 episodes of 20 s) and learning curve (every 2nd checkpoint)
./run.sh python scripts/eval_suite.py --run runs/<run> --ckpts latest --seeds 1 2 3 4 5 --episodes 40 --phase0 --tag final
./run.sh python scripts/eval_suite.py --run runs/<run> --every 2 --seeds 1 2 3 --episodes 10 --phase0 --tag curve
./run.sh python scripts/plot_learning_curve.py --curve "run 3=runs/<run>/eval/curve.csv" --out debug/poster/learning_curve.png

# smooth video: record at 60 Hz, render 960x720 per panel at 60 fps
./run.sh python scripts/record.py --run runs/<run> --seconds 10 --hz 60 --out debug/videos/final
./run.sh python tools/simtool.py render --model assets/humanoid3d.xml --traj debug/videos/final_sim.npz --ref debug/videos/final_ref.npz --video --video-fps 60 --width 960 --height 720 --out debug/videos/final.mp4

# live demo (window via WSLg); keys: Enter restart, Page Down random phase, Space pause, Up/Down speed
./run.sh python scripts/play.py --run runs/backflip_adaptive-20261202-153144
./run.sh python scripts/play.py --run runs/backflip_adaptive-20261202-153144 --speed 0.25   # slow motion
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
| P3 reward and observation | ✅ 13/13 reward tests; observation invariant to floor translation and heading |
| P4 environment | ✅ 11/11 tests; ~845 policy steps/s per process; reference actions alone track walk ~0.9 s |
| P5 PPO | ✅ 4/4 tests (GAE against a naive implementation, normalizer, log-probability, update direction) |
| P6 training (walk → backflip) | ✅ run 3 (`runs/backflip_adaptive-20261202-153144`, 100M): full backflip, NR 0.82 (10 s) / 0.79 (20 s). Earlier: run 1 (no curriculum, kp-only torque limit): 100M samples, NR 0.54, skips the flip. Run 2: curriculum + total torque limit (`configs/backflip_curriculum.yaml`), stopped at 62M: NR 0.60, jumps and lands but the takeoff is too weak to flip. Run 3: + adaptive actor lr (`configs/backflip_adaptive.yaml`) |
| P7 evaluation, poster | ⏳ demo video `debug/videos/backflip_demo_hd.mp4` (1920x720, 60 fps), live demo `scripts/play.py`; large evaluation: run 3 NR 0.762 [0.728, 0.790] at 20 s, 99.6% successful flips (runs 1–2: 0%), see [Results](#results). Next for the report: more training seeds, RSI/ET ablations |
