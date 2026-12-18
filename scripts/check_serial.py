"""Hardware smoke test: open the ESP32 port and parse one DATA line.

Usage: python scripts/check_serial.py [--port /dev/cu.usbserial-0001]
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import serial  # noqa: E402

from rpm.config import BAUD_RATE, SERIAL_PORT  # noqa: E402
from rpm.protocol import EXPECTED_PARTS, parse_line  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", default=SERIAL_PORT)
    p.add_argument("--timeout", type=float, default=20)
    args = p.parse_args()

    print(f"Opening {args.port} at {BAUD_RATE} baud...")
    with serial.Serial(args.port, BAUD_RATE, timeout=1) as ser:
        time.sleep(2)
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            line = ser.readline().decode("utf-8", errors="ignore").strip()
            rec = parse_line(line)
            if rec:
                print("RAW:", line)
                for k, v in rec.items():
                    print(f"  {k:15s} = {v}")
                print(f"PARSING TEST: SUCCESS ({EXPECTED_PARTS}-field format)")
                sys.exit(0)
            if line.startswith("DATA,") and not line.startswith("DATA,timestamp"):
                print(f"Unexpected format ({len(line.split(','))} fields): {line}")
    print("PARSING TEST: FAILED - no valid DATA line received")
    sys.exit(1)
