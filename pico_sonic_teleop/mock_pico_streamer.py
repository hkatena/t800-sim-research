#!/usr/bin/env python3
"""
Mock Pico XR Tracking Signal Streamer / Replayer
Simulates Pico 4 / Pico 4 Ultra 6-DoF headset + L/R controller poses at 60 Hz over UDP.
"""
import argparse
import json
import math
import socket
import time


def generate_pico_frame(t: float, seq: int) -> dict:
    # Simulate smooth upper-body teleoperation:
    # - Head: slight look-around
    # - Left/Right hands: reaching / waving / boxing-like trajectory
    return {
        "seq": seq,
        "timestamp": time.time(),
        "device": "pico_mock_4_ultra",
        "head": {
            "pos": [0.0, 1.65 + 0.02 * math.sin(t * 1.5), 0.0],
            "quat": [0.0, 0.0, 0.0, 1.0],
        },
        "left_controller": {
            "pos": [
                -0.28 + 0.05 * math.cos(t * 2.0),
                1.25 + 0.15 * math.sin(t * 2.0),
                -0.35 - 0.10 * math.sin(t * 1.0),
            ],
            "quat": [0.0, 0.0, 0.0, 1.0],
            "trigger": round(0.5 + 0.5 * math.sin(t * 2.0), 3),
            "grip": 1.0,
        },
        "right_controller": {
            "pos": [
                0.28 + 0.05 * math.sin(t * 2.0),
                1.25 + 0.15 * math.cos(t * 2.0),
                -0.35 - 0.10 * math.cos(t * 1.0),
            ],
            "quat": [0.0, 0.0, 0.0, 1.0],
            "trigger": round(0.5 + 0.5 * math.cos(t * 2.0), 3),
            "grip": 1.0,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--hz", type=float, default=60.0)
    parser.add_argument("--duration", type=float, default=35.0)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dt = 1.0 / args.hz
    start = time.time()
    seq = 0

    while (time.time() - start) < args.duration:
        t = time.time() - start
        frame = generate_pico_frame(t, seq)
        sock.sendto(json.dumps(frame).encode("utf-8"), (args.host, args.port))
        seq += 1
        time.sleep(dt)

    print(f"[mock_pico_streamer] Sent {seq} frames to {args.host}:{args.port} at ~{args.hz} Hz")


if __name__ == "__main__":
    main()
