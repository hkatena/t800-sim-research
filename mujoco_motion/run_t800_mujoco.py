#!/usr/bin/env python3
"""
EngineAI T800 MuJoCo Simulation Runner & Renderer
--------------------------------------------------
Usage:
    python run_t800_mujoco.py [--render] [--duration 5.0]

Requirements:
    pip install mujoco imageio[ffmpeg] numpy
"""

import os
import sys
import argparse
import numpy as np

# Use OSMesa for headless CPU environments, or default for interactive GUI
if "DISPLAY" not in os.environ and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

import mujoco

def run_simulation(xml_path, duration=5.0, render_video=True, output_path="t800_simulation.mp4"):
    if not os.path.exists(xml_path):
        print(f"Error: Model file not found at {xml_path}")
        sys.exit(1)

    print(f"Loading T800 model from {xml_path}...")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Initial standing position
    data.qpos[2] = 1.05

    fps = 20
    dt = model.opt.timestep
    steps_per_frame = int(round(1.0 / (fps * dt)))
    total_frames = int(fps * duration)

    renderer = None
    frames = []
    if render_video:
        import imageio
        renderer = mujoco.Renderer(model, height=480, width=640)
        camera = mujoco.MjvCamera()
        camera.azimuth = 140
        camera.elevation = -15
        camera.distance = 2.6
        camera.lookat = np.array([0.0, 0.0, 0.85])

    # PD standing controller gains
    kp = 180.0
    kd = 8.0
    q_target = np.zeros(model.nu)

    print(f"Starting simulation: {duration}s ({int(duration/dt)} steps)...")
    for f in range(total_frames):
        for _ in range(steps_per_frame):
            for i in range(model.nu):
                joint_id = model.actuator_trnid[i, 0]
                qpos_adr = model.jnt_qposadr[joint_id]
                qvel_adr = model.jnt_dofadr[joint_id]
                q = data.qpos[qpos_adr]
                qdot = data.qvel[qvel_adr]
                data.ctrl[i] = kp * (q_target[i] - q) - kd * qdot
            mujoco.mj_step(model, data)

        if render_video:
            camera.azimuth = 135 + (f / total_frames) * 30.0
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render())

    if render_video:
        import imageio
        print(f"Saving simulation video to {output_path}...")
        writer = imageio.get_writer(output_path, fps=fps, codec="libx264", quality=8)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        print(f"Done! Video saved ({os.path.getsize(output_path)} bytes).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default="/tmp/GMR/assets/engineai_t800/t800_mocap.xml", help="Path to t800_mocap.xml")
    parser.add_argument("--duration", type=float, default=3.5, help="Simulation duration in seconds")
    parser.add_argument("--output", default="t800_simulation.mp4", help="Output MP4 path")
    args = parser.parse_args()

    run_simulation(args.xml, duration=args.duration, render_video=True, output_path=args.output)
