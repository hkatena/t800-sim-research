# T800 open-source models/frameworks: applicability + MuJoCo runs (2026-12-01 SGT)
Box: 8 vCPU Xeon, 15 GB RAM (~3 GB free), no GPU (/dev/dri absent, no nvidia-smi), Debian 13, no Docker, no ROS. mujoco 4.0.1, MUJOCO_GL=egl (software, ~24 ms/frame 640x480).
Sim model: engineai_robotics_native_sdk assets/resource/robot/t800/xml/serial_t800.xml (copied to sim/t800/xml + ground, scene.xml), dt 0.002, PD at sim rate, torque clipped to motor ctrlrange.
Policies run with Python re-implementations of the SDK C++ runners (obs layouts copied from source):
- scripts/walk_sdk_mnn.py  <- src/runner/rl_walking_example (MNN, 1083 obs = 72x15 hist + 3 cmd, 22 act, 100 Hz)
- scripts/dance_tracking.py <- src/runner/rl_dance_example + wbt_obs_registry (MNN/ONNX, 134 obs, 25 act, 50 Hz)
- scripts/amp_walk.py <- src/runner/rl_lab layout + rl_lab amp_env_cfg (ONNX, 1128 obs, 23 act, 100 Hz)
- scripts/gmr_retarget.py (GMR LAFAN1 BVH -> T800, headless) ; scripts/gmr_to_tracking_npz.py
Fixes needed on box: MNN wheel needs `patchelf --clear-execstack _mnncengine*.so` (glibc refuses exec stack); GMR imports torch (CPU wheel installed), smplx skipped (BVH path only).
Results: results/*_metrics.json, *.mp4, *_frames.png. Push = velocity added to world-y base velocity.
