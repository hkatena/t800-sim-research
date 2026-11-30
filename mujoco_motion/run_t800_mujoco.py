#!/usr/bin/env python3
"""
EngineAI T800 MuJoCo Simulation Runner & Renderer
Supports standalone PD standing or live UDP:9002 teleop from pose_retarget_bridge.py.
"""
import argparse
import json
import os
import socket
import sys
import numpy as np

if "DISPLAY" not in os.environ and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "osmesa"

import mujoco


def run_simulation(xml_path, duration=4.0, render_video=True, output_path="t800_pico_teleop.mp4", udp_port=None):
    if not os.path.exists(xml_path):
        print(f"Error: Model file not found at {xml_path}")
        sys.exit(1)

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    data.qpos[2] = 1.05

    sock = None
    if udp_port is not None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", udp_port))
        sock.setblocking(False)

    # Map actuator/joint names for upper-body teleop
    actuator_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act_{i}" for i in range(model.nu)]
    q_target = np.zeros(model.nu)

    fps = 20
    dt = model.opt.timestep
    steps_per_frame = max(1, int(round(1.0 / (fps * dt))))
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

    kp, kd = 180.0, 8.0
    rx_count = 0

    for _ in range(total_frames):
        if sock is not None:
            while True:
                try:
                    raw, _ = sock.recvfrom(4096)
                    cmd = json.loads(raw.decode("utf-8"))
                    joints = cmd.get("joints", {})
                    for i, name in enumerate(actuator_names):
                        for k, v in joints.items():
                            if k in name:
                                q_target[i] = v
                    rx_count += 1
                except BlockingIOError:
                    break

        for _ in range(steps_per_frame):
            for i in range(model.nu):
                j_id = model.actuator_trnid[i, 0]
                qpos_adr = model.jnt_qposadr[j_id]
                dof_adr = model.jnt_dofadr[j_id]
                data.ctrl[i] = kp * (q_target[i] - data.qpos[qpos_adr]) - kd * data.qvel[dof_adr]
            mujoco.mj_step(model, data)

        if render_video:
            renderer.update_scene(data, camera=camera)
            frames.append(renderer.render())

    if render_video and frames:
        import imageio
        imageio.mimsave(output_path, frames, fps=fps)
        print(f"[run_t800_mujoco] Saved {len(frames)} frames to {output_path} (UDP cmds applied: {rx_count})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--xml", default="/tmp/GMR/assets/engineai_t800/t800_mocap.xml")
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", default="t800_pico_teleop.mp4")
    parser.add_argument("--udp-port", type=int, default=None)
    args = parser.parse_args()
    run_simulation(args.xml, args.duration, args.render, args.output, args.udp_port)


if __name__ == "__main__":
    main()
