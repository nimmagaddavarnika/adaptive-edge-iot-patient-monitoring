"""Loading the ECG classifier.

The real model is trained on PTB-XL by scripts/train_ptbxl.py. If it has not been
trained yet, a small DEMO model is built from simulator heartbeats so the dashboard and
tests still run — it is clearly labelled as synthetic everywhere it is shown.
"""

from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .config import MODEL_DIR
from .ecg_features import FEATURE_NAMES, ecg_feature_vector
from .ptbxl import CLASSES
from .simulator import SCENARIOS, Simulator

# The ESP32 samples the ECG at ~45-50 Hz, so prefer the model trained at that rate.
MODEL_CANDIDATES = [MODEL_DIR / "ecg_model_ptbxl_II_50hz.joblib", MODEL_DIR / "ecg_model_ptbxl_II_100hz.joblib"]

DEMO_CLASS_OF = {
    "Normal (resting)": 0, "Sleeping (lying down)": 0, "Walking": 0, "Exercise": 0,
    "Bradycardia": 0, "Tachycardia at rest": 0,
    "Old heart attack (Q waves, inverted T)": 1, "Heart attack: ST elevation (STEMI-like)": 1,
    "Ischemia: ST depression (NSTEMI-like)": 2,
    "Atrial-fibrillation-like rhythm": 3,
}


def build_demo_bundle(n_per_scenario: int = 60, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for name, label in DEMO_CLASS_OF.items():
        base = SCENARIOS[name]
        for _ in range(n_per_scenario):
            sc = replace(base, hr=base.hr * rng.uniform(0.85, 1.15), noise=rng.uniform(0.01, 0.06),
                         st=base.st * rng.uniform(0.6, 1.4), q_extra=base.q_extra * rng.uniform(0.6, 1.4),
                         t_scale=base.t_scale * rng.uniform(0.6, 1.4))
            sim = Simulator(sc, fs=50, seed=int(rng.integers(1 << 31)))
            sim.records(int(rng.integers(10, 60)))
            recs = sim.records(500)
            f = ecg_feature_vector([r["timestamp"] for r in recs], [r["ecg_raw"] for r in recs],
                                   [r["ecg_leads_off"] for r in recs])
            if f:
                rows.append(f)
                labels.append(label)
    X = pd.DataFrame(rows)[FEATURE_NAMES]
    model = RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight="balanced",
                                   random_state=seed, n_jobs=-1).fit(X, labels)
    return {"model": model, "features": FEATURE_NAMES, "classes": CLASSES, "metrics": None,
            "background": X.sample(min(300, len(X)), random_state=seed), "is_demo": True,
            "data_note": "DEMO model trained on simulated heartbeats — run scripts/train_ptbxl.py "
                         "to train on real ECGs."}


def load_ecg_model() -> dict:
    for path in MODEL_CANDIDATES:
        if path.exists():
            try:
                bundle = joblib.load(path)
            except Exception as exc:   # e.g. saved with another scikit-learn version
                print(f"[model] could not load {path.name} ({type(exc).__name__}); "
                      "re-run scripts/train_ptbxl.py. Using demo model instead.")
                continue
            if bundle.get("features") == FEATURE_NAMES:
                bundle.setdefault("is_demo", False)
                bundle["path"] = path.name
                return bundle
    return build_demo_bundle()
