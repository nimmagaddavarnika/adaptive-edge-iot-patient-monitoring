"""Activity and posture from the MPU6050 — the 'rest mode' logic.

Two levels of detail:
  * `state`  (LYING STILL / RESTING / LIGHT / VIGOROUS) drives the alert rules, and
  * `label`  (sleeping / resting / walking / jogging / running / other movement) is the
             friendlier description shown on the dashboard. It combines movement size with
             the cadence (how many steps per second) of the movement.

The label thresholds are rules of thumb, NOT trained on labelled recordings yet. Record
your own activities (see README) and check them before trusting the labels.

Why it matters: the ECG changes with movement. Running raises heart rate for a normal
reason, and movement adds noise that can look like ST changes. So we:
  1. work out what the person is doing (lying still / resting / walking / vigorous),
  2. judge heart rate against what is normal FOR THAT ACTIVITY, and
  3. only trust heartbeat-SHAPE analysis (ST, Q, T waves) when the body is calm enough.
"""

from dataclasses import dataclass

import numpy as np

ACCEL_LSB_PER_G = 16384  # MPU6050 at +/-2 g

# Expected heart-rate range per activity (adult, bpm). Sleep/lying can normally dip to 40.
HR_RANGE = {"LYING STILL": (40, 95), "RESTING": (50, 100), "LIGHT ACTIVITY": (60, 135), "VIGOROUS ACTIVITY": (85, 190)}


@dataclass
class Activity:
    state: str
    intensity_g: float      # standard deviation of acceleration magnitude
    posture: str            # "lying" or "upright"
    hr_range: tuple
    shape_analysis_ok: bool  # calm enough to trust ST / Q / T measurements
    label: str = "resting"   # sleeping / resting / walking / jogging / running / other movement
    cadence_hz: float = 0.0  # dominant rhythm of the movement (0 if there is none)


def movement_cadence(times_ms, magnitude_g) -> tuple[float, float]:
    """Dominant movement frequency (Hz) and how much of the movement energy sits in it (0-1).

    The window is resampled to 50 Hz first, because the firmware's sampling is not perfectly even.
    Returns (0, 0) when there is too little data or no movement.
    """
    t = np.asarray(times_ms, dtype=float) / 1000.0
    m = np.asarray(magnitude_g, dtype=float)
    if len(t) < 50 or t[-1] - t[0] < 3.0:
        return 0.0, 0.0
    grid = np.arange(t[0], t[-1], 1 / 50.0)
    x = np.interp(grid, t, m)
    x = (x - x.mean()) * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x, n=1024)) ** 2
    freqs = np.fft.rfftfreq(1024, 1 / 50.0)
    band = (freqs >= 0.5) & (freqs <= 5.0)
    power = spec[band]
    total = power.sum()
    if total <= 1e-9:
        return 0.0, 0.0
    k = int(power.argmax())
    return float(freqs[band][k]), float(power[k] / total)


def activity_label(state: str, posture: str, intensity: float, cadence_hz: float, rhythm: float) -> str:
    """Friendly activity name from the alert state, movement size and movement rhythm."""
    if state == "LYING STILL":
        return "sleeping"
    if state == "RESTING":
        return "resting"
    rhythmic = rhythm >= 0.25 and 0.8 <= cadence_hz <= 4.5       # steps, not random arm waving
    if not rhythmic:
        return "other movement"
    if state == "LIGHT ACTIVITY":
        return "walking" if cadence_hz <= 2.5 else "other movement"
    if cadence_hz >= 2.9 or intensity >= 0.6:
        return "running"
    return "jogging" if cadence_hz >= 2.3 else "other movement"


def classify_activity(records) -> Activity:
    a = np.array([[r["ax"], r["ay"], r["az"]] for r in records], dtype=float) / ACCEL_LSB_PER_G
    if len(a) < 2:
        return Activity("RESTING", 0.0, "upright", HR_RANGE["RESTING"], True)
    gravity = a.mean(axis=0)
    # Device worn on the chest with z pointing up the body: z carries gravity when upright.
    posture = "lying" if abs(gravity[2]) < 0.5 * np.linalg.norm(gravity) else "upright"
    magnitude = np.linalg.norm(a, axis=1)
    intensity = float(np.std(magnitude))
    if intensity < 0.05:
        state = "LYING STILL" if posture == "lying" else "RESTING"
    elif intensity < 0.2:
        state = "LIGHT ACTIVITY"
    else:
        state = "VIGOROUS ACTIVITY"
    cadence, rhythm = movement_cadence([r["timestamp"] for r in records], magnitude)
    label = activity_label(state, posture, intensity, cadence, rhythm)
    return Activity(state, intensity, posture, HR_RANGE[state], intensity < 0.2, label, cadence)
