"""Data sources: live ESP32 over serial, replay of a recorded CSV, or the simulator.

Every source exposes read() -> list[record dict] returning whatever is new since the
last call, so the dashboard and the headless monitor treat them identically.
"""

import time
from pathlib import Path

import pandas as pd

from .protocol import FIELD_NAMES, parse_line
from .simulator import Simulator, Scenario


class SerialSource:
    def __init__(self, port: str, baud: int = 115200):
        import serial  # imported lazily so the simulator works without pyserial
        self.ser = serial.Serial(port, baud, timeout=0.05)
        time.sleep(2)  # ESP32 resets when the port opens

    def read(self, max_lines: int = 2000) -> list[dict]:
        out = []
        while self.ser.in_waiting and len(out) < max_lines:
            rec = parse_line(self.ser.readline().decode("utf-8", errors="ignore"))
            if rec:
                out.append(rec)
        return out

    def close(self):
        self.ser.close()


class ReplaySource:
    """Replays a CSV recorded by scripts/record_session.py at real-time speed.

    Older logs with fewer columns (e.g. data/ecg_log.csv: timestamp_ms, ecg_raw,
    ecg_leads_off) are accepted; missing fields get neutral defaults.
    """

    DEFAULTS = {name: 0 for name in FIELD_NAMES} | {"az": 16384}

    def __init__(self, path: str | Path, speed: float = 1.0):
        df = pd.read_csv(path).rename(columns={"timestamp_ms": "timestamp"})
        if "ecg_smoothed" not in df.columns and "ecg_raw" in df.columns:
            df["ecg_smoothed"] = df["ecg_raw"]
        for col, default in self.DEFAULTS.items():
            if col not in df.columns:
                df[col] = default
        self.records = df.to_dict("records")
        self.speed = speed
        self.i = 0
        self.t0_wall = time.time()
        self.t0_data = self.records[0]["timestamp"] if self.records else 0

    def read(self) -> list[dict]:
        if self.i >= len(self.records):  # loop the recording
            self.i, self.t0_wall = 0, time.time()
        now_data = self.t0_data + (time.time() - self.t0_wall) * 1000 * self.speed
        out = []
        while self.i < len(self.records) and self.records[self.i]["timestamp"] <= now_data:
            out.append(self.records[self.i])
            self.i += 1
        return out

    def close(self):
        pass


class SimulatedSource:
    def __init__(self, scenario: Scenario, fs: float = 50.0, seed: int | None = None):
        self.sim = Simulator(scenario, fs=fs, seed=seed)
        self.fs = fs
        self.last_wall = time.time() - 8.0  # pre-fill one analysis window

    def set_scenario(self, scenario: Scenario):
        self.sim.set_scenario(scenario)

    def read(self) -> list[dict]:
        now = time.time()
        n = int((now - self.last_wall) * self.fs)
        if n <= 0:
            return []
        self.last_wall += n / self.fs
        return self.sim.records(min(n, int(30 * self.fs)))

    def close(self):
        pass
