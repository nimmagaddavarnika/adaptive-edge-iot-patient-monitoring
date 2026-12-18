"""Project-wide settings. Override the serial port with RPM_SERIAL_PORT."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

SERIAL_PORT = os.environ.get("RPM_SERIAL_PORT", "/dev/cu.usbserial-0001")
BAUD_RATE = 115200

# Analysis window for ECG / motion features.
WINDOW_SECONDS = 10.0
