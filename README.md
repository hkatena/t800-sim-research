# T800 Simulation Research

Shared repository for EngineAI T800 simulation research tasks:

- `mujoco_motion/`: Standalone T800 MuJoCo simulation runner (`run_t800_mujoco.py`), with optional `--udp-port 9002` to receive retargeted joint commands.
- `pico_sonic_teleop/`: Pico XR mock/replay streamer + **upper-body kinematic pose retargeting bridge** (`pose_retarget_bridge.py`), E2E test (`test_e2e.py`), and hardware handover guide (`HANDOVER_SETUP_GUIDE.md`).

## Important Note on SONIC
`pose_retarget_bridge.py` is **not** running NVIDIA SONIC. It is a lightweight upper-body kinematic pose retargeting + joint-limit clamping + EMA smoothing bridge.
- **Tested:** Mock Pico 6-DoF stream -> UDP:9001 -> upper-body retargeting -> UDP:9002 -> headless receiver (116/116 frames, 59.2 Hz, 0.86 ms avg latency).
- **Not yet integrated:** NVIDIA SONIC whole-body balance/locomotion policy inference and live MuJoCo rendering (requires workstation with `mujoco` + T800 XML model).

## Quick Start (No Hardware)
```bash
cd pico_sonic_teleop
python3 test_e2e.py
```
