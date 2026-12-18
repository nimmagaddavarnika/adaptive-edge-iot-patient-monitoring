"""Explainability for the ECG model: SHAP attributions, LIME, and plain-language reasons."""

import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from .ecg_features import FEATURE_LABELS


class Explainer:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.features = bundle["features"]
        self.classes = bundle["classes"]
        self.shap = shap.TreeExplainer(self.model)
        self._lime = None
        self._background = bundle["background"]

    def shap_contributions(self, row: pd.DataFrame, class_idx: int) -> pd.DataFrame:
        values = self.shap.shap_values(row)
        contrib = values[class_idx][0] if isinstance(values, list) else values[0, :, class_idx]
        df = pd.DataFrame({"feature": self.features,
                           "description": [FEATURE_LABELS[f] for f in self.features],
                           "value": row.iloc[0].values, "contribution": contrib})
        return df.reindex(df["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    def lime_weights(self, row: pd.DataFrame, class_idx: int, num_samples: int = 1500):
        if self._lime is None:
            self._lime = LimeTabularExplainer(self._background.values, feature_names=self.features,
                                              class_names=self.classes, mode="classification",
                                              discretize_continuous=True, random_state=0)
        exp = self._lime.explain_instance(
            row.iloc[0].values, lambda X: self.model.predict_proba(pd.DataFrame(X, columns=self.features)),
            num_features=len(self.features), labels=[class_idx], num_samples=num_samples)
        return exp.as_list(label=class_idx)


def _describe(feature: str, v: float) -> str:
    t = {
        "q_depth": lambda: f"Q wave depth is {v:.2f}× the R wave" + (
            " — a deep Q wave is a classic sign of a past heart attack." if v > 0.25 else " (normal)."),
        "t_amp": lambda: f"T wave is {'inverted' if v < 0 else 'upright'} ({v:+.2f}× R)" + (
            " — inverted T waves can mean ischemia or heart damage." if v < 0 else
            " — a flat T wave can accompany ischemia." if v < 0.1 else " (normal)."),
        "st_dev": lambda: f"ST segment is {v:+.2f}× R" + (
            " — elevated: the main ECG sign of an acute heart attack." if v >= 0.1 else
            " — depressed: possible ischemia." if v <= -0.1 else " (close to baseline)."),
        "st_j": lambda: f"ST level at the J point is {v:+.2f}× R.",
        "st_slope": lambda: f"ST slope is {v:+.2f}" + (" — down-sloping ST is typical of ischemia." if v < -0.1 else "."),
        "qrs_width_ms": lambda: f"QRS complex is {v:.0f} ms wide" + (
            " — wide QRS suggests a conduction problem or scarred heart muscle." if v > 120 else "."),
        "p_amp": lambda: f"P wave height {v:.2f}× R" + (
            " — absent P waves are typical of atrial fibrillation." if v < 0.05 else "."),
        "rr_irregularity": lambda: f"{v:.0%} of beats arrive irregularly" + (
            " — consistent with atrial fibrillation." if v >= 0.25 else "."),
        "hr": lambda: f"Heart rate {v:.0f} bpm.",
        "hrv_sdnn": lambda: f"Heart-rate variability (SDNN) {v:.0f} ms.",
        "hrv_rmssd": lambda: f"Heart-rate variability (RMSSD) {v:.0f} ms.",
        "s_depth": lambda: f"S wave depth {v:.2f}× R.",
        "beat_consistency": lambda: f"Beats look {'alike' if v > 0.9 else 'different from each other'} "
                                    f"(consistency {v:.2f}).",
        "signal_quality": lambda: f"Signal quality {v:.2f}.",
    }
    return t[feature]()


def narrative(shap_df: pd.DataFrame, class_name: str, n: int = 4) -> list[str]:
    out = []
    for _, r in shap_df.head(n).iterrows():
        towards = "towards" if r["contribution"] > 0 else "away from"
        out.append(f"{_describe(r['feature'], r['value'])} *(pushed the AI {towards} “{class_name}”.)*")
    return out
