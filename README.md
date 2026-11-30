# T800 Simulation Research

Shared repository for EngineAI T800 simulation research tasks:

- `mujoco_motion/`: Standalone T800 MuJoCo simulation runner (`run_t800_mujoco.py`).
- `pico_sonic_teleop/`: Pico XR + SONIC retargeting bridge -> T800 simulation pipeline, E2E mock/replay test (`test_e2e.py`), and hardware handover guide (`HANDOVER_SETUP_GUIDE.md`).

## Quick Start (No Hardware)
```bash
cd pico_sonic_teleop
python3 test_e2e.py
```
