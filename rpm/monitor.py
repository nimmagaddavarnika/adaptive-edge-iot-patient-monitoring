"""End-to-end monitor: sensor records -> activity + ECG features -> AI + rules -> explained alert.

Headless use:  python -m rpm.monitor --scenario "Heart attack: ST elevation (STEMI-like)"
"""

import argparse
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alerts import AlertEngine, Decision
from .config import WINDOW_SECONDS
from .context import Activity, classify_activity
from .ecg import EcgAnalysis
from .ecg_features import analyze_window
from .explain import Explainer, narrative
from .model import load_ecg_model


class AdaptiveBaseline:
    """Personal resting heart rate, learned only from calm, clean, normal windows."""

    def __init__(self, hr: float = 72.0, alpha: float = 0.05):
        self.hr, self.alpha, self.updates = hr, alpha, 0

    def update(self, hr, activity: Activity, quality: float, level: str):
        if hr and level == "NORMAL" and activity.state == "RESTING" and quality >= 0.6:
            self.hr += self.alpha * (hr - self.hr)
            self.updates += 1


@dataclass
class Assessment:
    activity: Activity
    rhythm: EcgAnalysis
    ecg_features: dict | None
    hr: float | None
    spo2: float | None
    probabilities: np.ndarray | None   # None when shape analysis was not possible
    label_idx: int | None
    label: str | None
    shap: pd.DataFrame | None
    reasons: list
    decision: Decision
    baseline_hr: float


class Monitor:
    def __init__(self, bundle: dict | None = None, baseline_hr: float = 72.0, buffer_seconds: float = 30.0):
        self.bundle = bundle or load_ecg_model()
        self.explainer = Explainer(self.bundle)
        self.records = deque(maxlen=int(buffer_seconds * 60))  # ESP32 sends <= ~50 Hz
        self.baseline = AdaptiveBaseline(baseline_hr)
        self.alerts = AlertEngine()
        self.history = deque(maxlen=600)

    def reset(self):
        self.records.clear()
        self.alerts.reset()
        self.history.clear()

    def ingest(self, records: list[dict]):
        for r in records:
            if self.records and r["timestamp"] < self.records[-1]["timestamp"] - 1000:
                self.reset()  # device rebooted / replay looped
            self.records.append(r)

    def window(self) -> list[dict]:
        if not self.records:
            return []
        end = self.records[-1]["timestamp"]
        return [r for r in self.records if r["timestamp"] >= end - WINDOW_SECONDS * 1000]

    def assess(self, spo2: float | None = None, update_baseline: bool = True) -> Assessment | None:
        win = self.window()
        if len(win) < 50:
            return None
        activity = classify_activity(win)
        feats, rhythm = analyze_window([r["timestamp"] for r in win], [r["ecg_raw"] for r in win],
                                       [r["ecg_leads_off"] for r in win])
        if spo2 is None:
            vals = [r["spo2"] for r in win if "spo2" in r]
            spo2 = float(np.mean(vals)) if vals else None

        last = win[-1]
        if rhythm.heart_rate_bpm is not None and rhythm.signal_quality >= 0.5:
            hr = rhythm.heart_rate_bpm
        elif last.get("finger") and last.get("avg_bpm", 0) > 0:
            hr = float(last["avg_bpm"])          # PPG fallback when ECG is unusable
        else:
            hr = None

        probs = idx = label = shap_df = None
        reasons = []
        if feats is not None and rhythm.signal_quality >= 0.4 and activity.shape_analysis_ok:
            row = pd.DataFrame([feats])[self.bundle["features"]]
            probs = self.bundle["model"].predict_proba(row)[0]
            idx = int(np.argmax(probs))
            label = self.bundle["classes"][idx]
            shap_df = self.explainer.shap_contributions(row, idx)
            reasons = narrative(shap_df, label)

        decision = self.alerts.decide(activity=activity, ecg_features=feats, rhythm=rhythm, probs=probs,
                                      classes=self.bundle["classes"], hr=hr, spo2=spo2)
        if update_baseline:
            self.baseline.update(hr, activity, rhythm.signal_quality, decision.level)
        self.history.append({"t": last["timestamp"] / 1000, "hr": hr,
                             "mi_prob": float(probs[1]) if probs is not None else None,
                             "level": decision.level})
        return Assessment(activity, rhythm, feats, hr, spo2, probs, idx, label, shap_df, reasons,
                          decision, self.baseline.hr)


def main():
    from .simulator import SCENARIOS
    from .sources import ReplaySource, SerialSource, SimulatedSource

    p = argparse.ArgumentParser(description="Headless cardiac monitor")
    p.add_argument("--source", choices=["sim", "serial", "replay"], default="sim")
    p.add_argument("--scenario", default="Normal (resting)", choices=list(SCENARIOS))
    p.add_argument("--port", default=None)
    p.add_argument("--csv", default="data/ecg_log.csv")
    p.add_argument("--spo2", type=float, default=None, help="manual SpO2 for live hardware")
    p.add_argument("--seconds", type=float, default=20)
    args = p.parse_args()

    if args.source == "sim":
        src = SimulatedSource(SCENARIOS[args.scenario], seed=0)
    elif args.source == "serial":
        from .config import SERIAL_PORT
        src = SerialSource(args.port or SERIAL_PORT)
    else:
        src = ReplaySource(args.csv)

    mon = Monitor()
    t_end = time.time() + args.seconds
    while time.time() < t_end:
        mon.ingest(src.read())
        a = mon.assess(spo2=args.spo2)
        if a:
            ai = f"AI: {a.label} ({a.probabilities.max():.2f})" if a.label else "AI: paused"
            print(f"[{a.decision.level:16s}] {a.activity.state:17s} HR={a.hr or 0:.0f} {ai}")
            for x in a.decision.findings:
                print(f"     - [{x.source}] {x.text}")
        time.sleep(2)
    src.close()


if __name__ == "__main__":
    main()
