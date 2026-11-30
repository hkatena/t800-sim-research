#!/usr/bin/env python3
"""
End-to-End Pipeline Test:
  mock_pico_streamer -> sonic_retarget_bridge -> mock_t800_sim_receiver
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent

def main():
    rx = subprocess.Popen([sys.executable, str(ROOT / "mock_t800_sim_receiver.py"), "--duration", "3.0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    bridge = subprocess.Popen([sys.executable, str(ROOT / "sonic_retarget_bridge.py"), "--duration", "3.0"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(0.2)
    tx = subprocess.Popen([sys.executable, str(ROOT / "mock_pico_streamer.py"), "--duration", "2.0", "--hz", "60"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    tx_out, _ = tx.communicate(timeout=10)
    bridge_out, _ = bridge.communicate(timeout=10)
    rx_out, _ = rx.communicate(timeout=10)

    print(tx_out.strip())
    print(bridge_out.strip())
    print(rx_out.strip())

    if tx.returncode != 0 or bridge.returncode != 0 or rx.returncode != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
