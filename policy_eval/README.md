# policy_eval — hands-on evaluation of EngineAI open-source T800 controllers in MuJoCo

Evaluation from 2026-12-01 (SGT): can the policies EngineAI has released for the T800 control it in our MuJoCo sim on a CPU-only machine, and how well?
Notion: "Hands-on evaluation in MuJoCo (Dec 1, 2026)" section of the T800 ticket (Katena Notion).

## What's here
| File | What it does |
|---|---|
| `scripts/common.py` | MuJoCo harness: loads `sim/t800/xml/scene.xml` (SDK `serial_t800.xml`), applies joint PD at the sim rate (dt 0.002) with torque clipped to the motor limits, offscreen EGL rendering, MNN/ONNX policy wrappers |
| `scripts/walk_sdk_mnn.py` | Python port of the SDK `src/runner/rl_walking_example` controller. MNN policy, 1083 inputs (72 x 15-step history + 3 command), 22 actions, 100 Hz. Scripted gamepad: stand, 0.5 m/s forward, turn, stop. Optional `--push` (m/s added to base y-velocity at t=17 s) |
| `scripts/amp_walk.py` | rl_lab AMP velocity policy (ONNX, 1128 inputs, 23 actions, 100 Hz). Input layout follows the SDK `src/runner/rl_lab` controller. `--run` picks the checkpoint; optional `--push` (t=16 s) |
| `scripts/dance_tracking.py` | Python port of the SDK `src/runner/rl_dance_example` + `wbt_obs_registry` (whole-body motion tracking, 134 inputs, 25 actions, 50 Hz). `--variant sdk_mnn` or `rllab_onnx`; `--npz` for a custom reference; `--mode pd_replay` drives the reference with PD only (no policy) |
| `scripts/gmr_retarget.py` | Headless GMR (EngineAI fork) LAFAN1 BVH -> T800 retargeting, kinematic playback render, quality metrics |
| `scripts/pd_stand_baseline.py` | Baseline: hold the standing pose with PD only, no policy |
| `scripts/gmr_to_tracking_npz.py` | Converts GMR output (30 fps) to the 50 Hz tracking reference format used by `dance_tracking.py` |
| `results_metrics/` | Metrics JSON from the 2026-12-01 runs (no videos or logs) |
| `NOTES.md` | Setup notes |

Nothing third-party is vendored here: no policies, robot models, meshes or mocap. `setup.sh` fetches them from upstream. `.gitignore` keeps the fetched `repos/`, `venv/`, `data/`, `sim/` and `results/` out of git. A fresh `./setup.sh` on 2026-12-01 reproduced the walk, AMP, dance and GMR numbers exactly.

## Setup (Linux x86_64, Python 3.10+, no GPU needed)
```bash
cd policy_eval
./setup.sh                 # clones the EngineAI SDK, rl_lab and GMR into repos/, builds sim/, makes venv/, downloads LAFAN1 into data/
. venv/bin/activate
export MUJOCO_GL=egl       # headless; use osmesa if EGL isn't available, or unset on a desktop
```
Outputs (mp4, frame strip, metrics/log JSON) go to `results/`. `--render 0` skips video. Set `T800_EVAL_ROOT` to use a different root.

## Reproduce each run
```bash
# 0. No-policy baseline: PD stand falls at ~1.36 s
python scripts/pd_stand_baseline.py
# 1. SDK walk policy + push sweep
python scripts/walk_sdk_mnn.py
for p in 0.5 1.0 1.5 2.0 2.5 3.0; do python scripts/walk_sdk_mnn.py --render 0 --push $p --tag walk_sdk_t800_push$p; done
# 2. rl_lab AMP walk (both checkpoints) + push sweep
python scripts/amp_walk.py --run 2026-09-18_12-15-11
python scripts/amp_walk.py --run 2026-09-14_20-18-10 --render 0
for p in 1.0 1.5 2.0; do python scripts/amp_walk.py --render 0 --push $p; done
# 3. Dance tracking: SDK MNN, rl_lab ONNX, stand-start, and the no-policy PD replay baseline
python scripts/dance_tracking.py --variant sdk_mnn
python scripts/dance_tracking.py --variant rllab_onnx
python scripts/dance_tracking.py --variant sdk_mnn --init stand --render 0
python scripts/dance_tracking.py --variant rllab_onnx --mode pd_replay --tag track_builtin_dance_pd_replay --render 0
# 4. GMR retargeting of LAFAN1 clips (20 s each)
python scripts/gmr_retarget.py --bvh data/lafan1/walk1_subject1.bvh  --start 300 --frames 600
python scripts/gmr_retarget.py --bvh data/lafan1/dance1_subject1.bvh --start 600 --frames 600
python scripts/gmr_retarget.py --bvh data/lafan1/fight1_subject2.bvh --start 300 --frames 600
# 5. Physics playback of a retargeted clip: dance tracking policy (fails, ~4.7 s) and PD replay (fails, ~1.7 s)
python scripts/gmr_to_tracking_npz.py results/gmr_t800_walk1_subject1_300_600.pkl results/gmr_walk1_ref50.npz
python scripts/dance_tracking.py --variant rllab_onnx --npz results/gmr_walk1_ref50.npz --mode policy    --tag track_gmr_walk1_policy
python scripts/dance_tracking.py --variant rllab_onnx --npz results/gmr_walk1_ref50.npz --mode pd_replay --tag track_gmr_walk1_pd_replay
```

## Caveats
- Sim only. No motor delay, joint friction or the real robot's parallel-ankle model. The policies were trained with actuator delay (rl_lab AMP: 2–8 steps), so expect them to behave better in this sim than on hardware.
- These are Python ports of the SDK C++ controllers, with the input/output layouts copied from the SDK and rl_lab source. The compiled SDK program (Docker + ROS 2 Humble) was not run.
- `ik_error_mean` in the GMR metrics is GMR's own task-error norm (position and rotation mixed, no unit). Compare it across clips only.

## Third-party licenses
- EngineAI `engineai_robotics_native_sdk`, `engineai_rl_lab`: BSD-3-Clause. Policies and models are fetched from upstream, not copied here.
- EngineAI GMR fork: MIT.
- LAFAN1 (Ubisoft): license not checked. Don't redistribute the clips or derived motions until it has been.
- `engineai_robotics_description`: no license file, so don't copy its files into this repo.
