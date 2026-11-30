#!/usr/bin/env python3
"""
Upper-Body Kinematic Pose Retargeting Bridge (NOT NVIDIA SONIC)
Receives Pico 6-DoF tracking packets (UDP:9001), retargets to T800 upper-body
joint targets with joint-limit clamping & EMA smoothing, and forwards to T800 sim (UDP:9002).
"""
import argparse
import json
import math
import socket
import time

# T800 upper-body joint limits (rad)
JOINT_LIMITS = {
    "left_shoulder_pitch": (-2.8, 2.8),
    "left_shoulder_roll": (-0.3, 2.5),
    "left_elbow_pitch": (-2.2, 0.1),
    "right_shoulder_pitch": (-2.8, 2.8),
    "right_shoulder_roll": (-2.5, 0.3),
    "right_elbow_pitch": (-2.2, 0.1),
    "waist_yaw": (-0.8, 0.8),
}


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def retarget_pico_to_t800(frame: dict, prev_joints: dict, alpha: float = 0.35) -> dict:
    lh = frame["left_controller"]["pos"]
    rh = frame["right_controller"]["pos"]
    head = frame["head"]["pos"]

    # Simple kinematic mapping from relative hand-to-head offsets -> shoulder/elbow angles
    raw = {
        "left_shoulder_pitch": clamp(-(lh[2] + 0.35) * 2.2 - (lh[1] - 1.25) * 1.8, *JOINT_LIMITS["left_shoulder_pitch"]),
        "left_shoulder_roll": clamp(-(lh[0] + 0.28) * 2.0 + 0.3, *JOINT_LIMITS["left_shoulder_roll"]),
        "left_elbow_pitch": clamp(-0.9 - (lh[1] - 1.25) * 2.0, *JOINT_LIMITS["left_elbow_pitch"]),
        "right_shoulder_pitch": clamp(-(rh[2] + 0.35) * 2.2 - (rh[1] - 1.25) * 1.8, *JOINT_LIMITS["right_shoulder_pitch"]),
        "right_shoulder_roll": clamp(-(rh[0] - 0.28) * 2.0 - 0.3, *JOINT_LIMITS["right_shoulder_roll"]),
        "right_elbow_pitch": clamp(-0.9 - (rh[1] - 1.25) * 2.0, *JOINT_LIMITS["right_elbow_pitch"]),
        "waist_yaw": clamp(head[0] * 0.5, *JOINT_LIMITS["waist_yaw"]),
    }

    smoothed = {}
    for k, v in raw.items():
        smoothed[k] = round(alpha * v + (1.0 - alpha) * prev_joints.get(k, v), 4)
    return smoothed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-host", default="0.0.0.0")
    parser.add_argument("--in-port", type=int, default=9001)
    parser.add_argument("--out-host", default="127.0.0.1")
    parser.add_argument("--out-port", type=int, default=9002)
    parser.add_argument("--duration", type=float, default=40.0)
    args = parser.parse_args()

    in_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    in_sock.bind((args.in_host, args.in_port))
    in_sock.settimeout(0.2)

    out_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    prev_joints = {}
    count = 0
    start = time.time()

    while (time.time() - start) < args.duration:
        try:
            data, _ = in_sock.recvfrom(4096)
        except socket.timeout:
            continue
        frame = json.loads(data.decode("utf-8"))
        joints = retarget_pico_to_t800(frame, prev_joints)
        prev_joints = joints
        cmd = {
            "seq": frame["seq"],
            "src_timestamp": frame["timestamp"],
            "bridge_timestamp": time.time(),
            "joints": joints,
        }
        out_sock.sendto(json.dumps(cmd).encode("utf-8"), (args.out_host, args.out_port))
        count += 1

    print(f"[pose_retarget_bridge] Retargeted and forwarded {count} commands")


if __name__ == "__main__":
    main()
