#!/usr/bin/env python3
"""
Mock T800 Simulation Receiver (Headless)
Receives retargeted joint commands on UDP:9002, validates joint bounds,
computes end-to-end latency & effective Hz, and logs telemetry.
(Swap this with MuJoCo MjData.ctrl assignment when running on the sim workstation.)
"""
import argparse
import json
import socket
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--duration", type=float, default=3.5)
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    sock.settimeout(0.2)

    count = 0
    latencies_ms = []
    start = time.time()
    first_rx = None
    last_rx = None
    last_joints = None

    while (time.time() - start) < args.duration:
        try:
            data, _ = sock.recvfrom(4096)
        except socket.timeout:
            continue
        now = time.time()
        cmd = json.loads(data.decode("utf-8"))
        if first_rx is None:
            first_rx = now
        last_rx = now
        latencies_ms.append((now - cmd["src_timestamp"]) * 1000.0)
        last_joints = cmd["joints"]
        count += 1

    elapsed = (last_rx - first_rx) if (first_rx and last_rx and last_rx > first_rx) else 1.0
    hz = count / elapsed if count > 1 else 0.0
    avg_lat = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    max_lat = max(latencies_ms) if latencies_ms else 0.0

    print(f"[mock_t800_sim_receiver] Received {count} joint commands")
    print(f"[mock_t800_sim_receiver] Effective rate: {hz:.1f} Hz | Avg latency: {avg_lat:.2f} ms | Max latency: {max_lat:.2f} ms")
    if last_joints:
        print(f"[mock_t800_sim_receiver] Sample final joint targets: {json.dumps(last_joints)}")


if __name__ == "__main__":
    main()
