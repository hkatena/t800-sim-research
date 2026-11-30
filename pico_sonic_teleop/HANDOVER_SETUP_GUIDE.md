# Pico + SONIC -> T800 Simulation Handover & Setup Guide

This guide is for the colleague with the physical **Pico VR headset & controllers** to connect live hardware into the **SONIC retargeting bridge** and **T800 MuJoCo simulation**.

## 1. Architecture Overview
1. **Pico Hardware Streamer** (Headset + L/R Controllers, 60–90 Hz) -> sends 6-DoF poses over **UDP:9001** (JSON).
2. **SONIC Retargeting Bridge** (`sonic_retarget_bridge.py`) -> maps 6-DoF head/hand poses to T800 joint targets with joint-limit clamping & EMA smoothing, and forwards commands over **UDP:9002**.
3. **T800 Simulation Receiver** (`run_t800_mujoco.py` or `mock_t800_sim_receiver.py`) -> applies joint targets to the T800 MuJoCo model in real time.

## 2. Workstation Prerequisites
Install Python 3.10+ and the simulation dependencies:
```bash
pip install mujoco numpy scipy imageio[ffmpeg]
```

## 3. Step 1: Verify Without Hardware (Mock Replay)
Run the included end-to-end mock test to confirm ports and retargeting work on your machine:
```bash
cd pico_sonic_teleop
python3 test_e2e.py
```
Expected: ~110–120 frames sent/received at ~60 Hz with < 2 ms local latency.

## 4. Step 2: Connect Live Pico Hardware
1. Put the **Pico headset** and **workstation** on the **same 5 GHz Wi-Fi / LAN** (or use USB-C + `adb reverse tcp:9001 tcp:9001`).
2. Ensure firewall allows **UDP 9001** inbound on the workstation.
3. On the workstation, start the SONIC retargeting bridge:
   ```bash
   python3 sonic_retarget_bridge.py --in-host 0.0.0.0 --in-port 9001 --out-host 127.0.0.1 --out-port 9002 --duration 3600
   ```
4. On the Pico streamer app (e.g., XRoboToolkit / OpenXR / WebXR streamer), set the target IP to `<WORKSTATION_IP>` and port `9001`, matching the JSON schema in `mock_pico_streamer.py`:
   - `head.pos` / `head.quat`
   - `left_controller.pos` / `left_controller.quat` / `trigger` / `grip`
   - `right_controller.pos` / `right_controller.quat` / `trigger` / `grip`

## 5. Step 3: Connect to T800 MuJoCo Simulation
1. First verify telemetry with the headless receiver:
   ```bash
   python3 mock_t800_sim_receiver.py --port 9002 --duration 60
   ```
2. Once packets are flowing at 60+ Hz, point your MuJoCo loop (e.g., `run_t800_mujoco.py`) to listen on **UDP 9002** and write `cmd["joints"]` into `data.ctrl` for the matching T800 actuators.

## 6. Calibration & Safety Checklist
- **T-Pose / Neutral Check:** Stand in a neutral pose before enabling actuator control so initial shoulder/elbow offsets match.
- **Joint Limits:** `sonic_retarget_bridge.py` clamps all upper-body joints to safe T800 limits (`JOINT_LIMITS`).
- **Latency:** Keep end-to-end latency under **20 ms** on LAN; if jittery, increase EMA smoothing (`alpha` in `retarget_pico_to_t800`, lower = smoother).
