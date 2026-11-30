# Pico + Upper-Body Pose Retargeting -> T800 Simulation Handover & Setup Guide

This guide is for connecting a **Pico VR headset & controllers** into the **upper-body kinematic pose retargeting bridge** (`pose_retarget_bridge.py`, **NOT** NVIDIA SONIC) and **T800 MuJoCo simulation**.

## 1. Architecture Overview
1. **Pico Hardware Streamer** (or `mock_pico_streamer.py`, 60–90 Hz) -> sends 6-DoF poses over **UDP:9001** (JSON).
2. **Upper-Body Pose Retargeting Bridge** (`pose_retarget_bridge.py`) -> maps 6-DoF head/hand poses to 7 T800 upper-body joint targets (`left_shoulder_pitch`, `left_shoulder_roll`, `left_elbow_pitch`, `right_shoulder_pitch`, `right_shoulder_roll`, `right_elbow_pitch`, `waist_yaw`) with joint-limit clamping & EMA smoothing, and forwards commands over **UDP:9002**.
3. **T800 MuJoCo Simulation** (`mujoco_motion/run_t800_mujoco.py`) -> maps those 7 joints to T800 actuators (`motor_J13_SHOULDER_PITCH_L`, `J14`, `J16`, `J18`, `J19`, `J21`, `J12_TORSO_YAW`) with the floating base pinned gantry-style.

## 2. Workstation Prerequisites
```bash
pip install mujoco numpy scipy imageio[ffmpeg]
```
For headless offscreen rendering, set `MUJOCO_GL=egl` (or `MUJOCO_GL=osmesa` if `libosmesa6` is installed).

## 3. Step 1: Verify Without Hardware (Mock Replay -> MuJoCo)
```bash
git clone https://github.com/hkatena/t800-sim-research.git
git clone --depth 1 https://github.com/engineai-robotics/GMR.git /tmp/GMR
cd t800-sim-research
MUJOCO_GL=egl python3 mujoco_motion/run_t800_mujoco.py --xml /tmp/GMR/assets/engineai_t800/t800_mocap.xml --udp-port 9002 --render --duration 4.0 &
python3 pico_sonic_teleop/pose_retarget_bridge.py --duration 40 &
python3 pico_sonic_teleop/mock_pico_streamer.py --duration 35
```

## 4. Step 2: Connect Live Pico Hardware
1. Put the **Pico headset** and **workstation** on the **same 5 GHz Wi-Fi / LAN** (or USB-C + `adb reverse tcp:9001 tcp:9001`).
2. Allow **UDP 9001** inbound on the workstation firewall.
3. Start MuJoCo and the retargeting bridge:
   ```bash
   cd t800-sim-research
   MUJOCO_GL=egl python3 mujoco_motion/run_t800_mujoco.py --xml /tmp/GMR/assets/engineai_t800/t800_mocap.xml --udp-port 9002 --duration 3600 &
   python3 pico_sonic_teleop/pose_retarget_bridge.py --in-host 0.0.0.0 --in-port 9001 --out-host 127.0.0.1 --out-port 9002 --duration 3600
   ```
4. Point the Pico streamer (XRoboToolkit / OpenXR / WebXR) to `<WORKSTATION_IP>:9001` matching the JSON schema in `mock_pico_streamer.py`.

## 5. Calibration & Safety Checklist
- **T-Pose / Neutral Check:** Stand in a neutral pose before enabling actuator control so initial shoulder/elbow offsets match.
- **Joint Limits:** `pose_retarget_bridge.py` clamps the 7 mapped upper-body joints (`JOINT_LIMITS`; no shoulder-yaw or elbow-yaw entries).
- **Latency:** Keep end-to-end latency under **20 ms** on LAN; if jittery, lower `alpha` in `retarget_pico_to_t800`.
