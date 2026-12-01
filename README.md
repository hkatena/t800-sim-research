# T800 Simulation Research

Shared repository for EngineAI T800 simulation research tasks:

- `mujoco_motion/`: T800 MuJoCo simulation runner (`run_t800_mujoco.py`) with `--udp-port 9002` teleop support (base pinned gantry-style for upper-body teleop).
- `pico_sonic_teleop/`: Pico XR mock/replay streamer + **upper-body kinematic pose retargeting bridge** (`pose_retarget_bridge.py`), E2E test (`test_e2e.py`), and hardware handover guide (`HANDOVER_SETUP_GUIDE.md`).

## Important Note on SONIC
`pose_retarget_bridge.py` is **not** running NVIDIA SONIC. It is a lightweight upper-body kinematic pose retargeting + joint-limit clamping + EMA smoothing bridge.
- **Tested:** Mock Pico 6-DoF stream -> UDP:9001 -> `pose_retarget_bridge.py` -> UDP:9002 -> `run_t800_mujoco.py` (live MuJoCo offscreen render with `MUJOCO_GL=egl` or `osmesa`).
- **Not yet integrated:** NVIDIA SONIC whole-body balance/locomotion policy inference.

## Quick Start (No Hardware)
```bash
git clone https://github.com/hkatena/t800-sim-research.git
git clone --depth 1 https://github.com/engineai-robotics/GMR.git /tmp/GMR
cd t800-sim-research
MUJOCO_GL=egl python3 mujoco_motion/run_t800_mujoco.py --xml /tmp/GMR/assets/engineai_t800/t800_mocap.xml --udp-port 9002 --render --duration 4.0 &
python3 pico_sonic_teleop/pose_retarget_bridge.py --duration 40 &
python3 pico_sonic_teleop/mock_pico_streamer.py --duration 35
```

## Policy Evaluation
- `policy_eval/`: Hands-on evaluation of EngineAI's open-source T800 controllers in MuJoCo (SDK walk + dance tracking, `rl_lab` AMP + tracking ONNX, GMR retargeting). See [`policy_eval/README.md`](policy_eval/README.md) and the [Notion writeup](https://app.notion.com/p/425166f8dc788108a296e8c75987f2c7) ("Hands-on evaluation in MuJoCo (Dec 1, 2026)" inside the "Open source models & frameworks" toggle).
