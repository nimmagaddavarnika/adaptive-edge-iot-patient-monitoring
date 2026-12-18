"""Decision layer: combine the AI model, clinical rules and activity context.

Every finding records WHERE it came from — the AI model (learned from PTB-XL), a
clinical rule (guideline-style threshold), or context (activity / posture / SpO2) —
so the user can always see why an alert was raised.

Why a hybrid? PTB-XL's 'MI' recordings are mostly *established* infarcts (Q waves, T
inversion); only ~6 % show acute ST elevation. So the AI is good at "signs of heart
damage", and an explicit ST-elevation rule (inspired by STEMI criteria) covers "a heart
attack may be happening now". CRITICAL requires the pattern to persist (2 of 3 windows).
"""

from collections import deque
from dataclasses import dataclass, field

SEVERITY = {"NORMAL": 0, "ACTIVITY_RELATED": 1, "SIGNAL_CHECK": 2, "WARNING": 3, "CRITICAL": 4}

SAMPLING_POLICY = {
    "NORMAL": "Low-power: summarise every 10 s",
    "ACTIVITY_RELATED": "Normal: summarise every 5 s",
    "SIGNAL_CHECK": "Hold shape analysis — ask user to sit still / fix electrodes",
    "WARNING": "Increased: stream every 2 s, notify patient",
    "CRITICAL": "Continuous streaming + buzzer + notify caregiver / emergency contact",
}

ST_ELEVATION = 0.10    # ST level / R-wave height (~1 mm when R is 1 mV)
ST_DEPRESSION = -0.10
PROB_THRESHOLD = 0.55


@dataclass
class Finding:
    level: str
    source: str    # "AI model" | "Clinical rule" | "Context"
    text: str


@dataclass
class Decision:
    level: str
    sampling_policy: str
    findings: list = field(default_factory=list)


class AlertEngine:
    def __init__(self, persistence: int = 3, required: int = 2):
        self.st_history = deque(maxlen=persistence)
        self.required = required

    def reset(self):
        self.st_history.clear()

    def decide(self, *, activity, ecg_features, rhythm, probs, classes, hr, spo2) -> Decision:
        f = []
        q = rhythm.signal_quality

        # ---------- 1. Is the ECG usable?
        if ecg_features is None or q < 0.4:
            msg = (f"Moving too much for a clean ECG ({activity.state.lower()}). Sit still for a reading."
                   if not activity.shape_analysis_ok else
                   f"ECG signal unusable (quality {q:.2f}, {', '.join(rhythm.flags)}). Check electrode contact.")
            f.append(Finding("SIGNAL_CHECK", "Context", msg))
            self.st_history.append(False)
        elif not activity.shape_analysis_ok:
            f.append(Finding("ACTIVITY_RELATED", "Context",
                             "Vigorous activity — heartbeat-shape (ST/Q/T) analysis paused; rhythm still monitored."))
            self.st_history.append(False)
        else:
            # ---------- 2. Clinical rule: acute ST elevation, must persist
            st_up = ecg_features["st_j"] >= ST_ELEVATION and ecg_features["st_dev"] >= ST_ELEVATION
            self.st_history.append(st_up)
            if st_up:
                n = sum(self.st_history)
                if n >= self.required:
                    f.append(Finding("CRITICAL", "Clinical rule",
                                     f"ST elevation ({ecg_features['st_dev']:+.2f}× R) in {n} of the last "
                                     f"{len(self.st_history)} windows — a pattern that can accompany a heart attack. Seek urgent medical help."))
                else:
                    f.append(Finding("WARNING", "Clinical rule",
                                     f"ST elevation ({ecg_features['st_dev']:+.2f}× R) — confirming in next window."))
            if ecg_features["st_dev"] <= ST_DEPRESSION:
                f.append(Finding("WARNING", "Clinical rule",
                                 f"ST depression ({ecg_features['st_dev']:+.2f}× R) — possible reduced blood flow "
                                 "to the heart (ischemia)."))

            # ---------- 3. AI model (learned from real ECGs)
            if probs is not None:
                for k, text in [(1, "signs consistent with heart-muscle damage (heart attack, often a past one)"),
                                (2, "ST/T-wave changes consistent with ischemia"),
                                (3, "a rhythm consistent with atrial fibrillation / flutter")]:
                    if probs[k] >= PROB_THRESHOLD:
                        f.append(Finding("WARNING", "AI model", f"AI sees {text} (p={probs[k]:.2f})."))
                # Probability can be split between abnormal classes (e.g. MI vs ischemia look alike).
                if not any(x.source == "AI model" for x in f) and 1 - probs[0] >= 0.5:
                    top = 1 + int(probs[1:].argmax())
                    f.append(Finding("WARNING", "AI model",
                                     f"AI sees an abnormal heartbeat shape (p={1 - probs[0]:.2f}); most likely "
                                     f"{classes[top].lower()}."))

        # ---------- 4. Context: heart rate judged against current activity
        if hr is not None:
            lo, hi = activity.hr_range
            if hr > hi:
                f.append(Finding("WARNING", "Context",
                                 f"Heart rate {hr:.0f} bpm is high for {activity.state.lower()} (expected ≤{hi})."))
            elif hr < lo and activity.state in ("RESTING", "LYING STILL"):
                f.append(Finding("WARNING", "Context",
                                 f"Heart rate {hr:.0f} bpm is low for {activity.state.lower()} (expected ≥{lo})."))
        if spo2 is not None:
            if spo2 < 88:
                f.append(Finding("CRITICAL", "Context", f"Blood oxygen very low ({spo2:.0f}%)."))
            elif spo2 < 92:
                f.append(Finding("WARNING", "Context", f"Blood oxygen low ({spo2:.0f}%)."))

        if not any(SEVERITY[x.level] >= SEVERITY["WARNING"] for x in f) and \
                activity.state in ("LIGHT ACTIVITY", "VIGOROUS ACTIVITY") and \
                not any(x.level == "ACTIVITY_RELATED" for x in f):
            f.append(Finding("ACTIVITY_RELATED", "Context",
                             f"{activity.state.capitalize()} — heart rate {hr:.0f} bpm is normal for this."
                             if hr else f"{activity.state.capitalize()}."))
        if not f:
            f.append(Finding("NORMAL", "AI model" if probs is not None else "Context",
                             "Heartbeat shape, rhythm and heart rate look normal for current activity."))

        level = max((x.level for x in f), key=SEVERITY.get)
        f.sort(key=lambda x: -SEVERITY[x.level])
        return Decision(level, SAMPLING_POLICY[level], f)
