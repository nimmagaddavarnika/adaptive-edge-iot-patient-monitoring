"""ECG feature vector shared by real-data training (PTB-XL) and the live device.

Rhythm features come from rpm.ecg.analyze_ecg. Morphology features are measured on the
median heartbeat (all beats in the window aligned on their R peak and averaged), which
averages out noise. Every amplitude is divided by the R-wave height, so features do not
depend on electrode placement, amplifier gain or units.

Clinical meaning of the morphology features:
  q_depth        deep Q wave            -> sign of an old / established infarct
  st_j, st_dev   ST level after QRS     -> elevation = acute MI (STEMI), depression = ischemia
  st_slope       ST shape               -> down-sloping ST is typical of ischemia
  t_amp          T-wave height (signed) -> inverted T waves = ischemia / evolving MI
  qrs_width_ms   QRS duration           -> conduction problems (bundle branch block)
  p_amp          P-wave height          -> missing P waves = atrial fibrillation
"""

import numpy as np

from .ecg import _bandpass, analyze_ecg

# AD8232 gain ~100, ESP32 12-bit ADC over 3.3 V  ->  1 mV ~= 124 ADC counts
ADC_PER_MV = 4095 / 3.3 / 1000 * 100
GRID_MS = np.arange(-250, 505, 5)

FEATURE_NAMES = [
    "hr", "hrv_rmssd", "hrv_sdnn", "rr_irregularity",
    "p_amp", "q_depth", "s_depth", "qrs_width_ms",
    "st_j", "st_dev", "st_slope", "t_amp",
    "beat_consistency", "signal_quality",
]

FEATURE_LABELS = {
    "hr": "Heart rate (bpm)",
    "hrv_rmssd": "HRV – RMSSD (ms)",
    "hrv_sdnn": "HRV – SDNN (ms)",
    "rr_irregularity": "Beat-timing irregularity",
    "p_amp": "P-wave height",
    "q_depth": "Q-wave depth",
    "s_depth": "S-wave depth",
    "qrs_width_ms": "QRS width (ms)",
    "st_j": "ST level at J point",
    "st_dev": "ST level (J+60 ms)",
    "st_slope": "ST slope",
    "t_amp": "T-wave height (neg = inverted)",
    "beat_consistency": "Beat-shape consistency",
    "signal_quality": "Signal quality",
}


def mv_to_adc(mv):
    return np.clip(2048 + np.asarray(mv, dtype=float) * ADC_PER_MV, 0, 4095)


def _at(template, start_ms, end_ms, fn=np.mean):
    mask = (GRID_MS >= start_ms) & (GRID_MS <= end_ms)
    return float(fn(template[mask]))


def median_beat(times, signal, r_times):
    beats = [np.interp(t + GRID_MS, times, signal) for t in r_times
             if t + GRID_MS[0] >= times[0] and t + GRID_MS[-1] <= times[-1]]
    if len(beats) < 2:
        return None, None
    beats = np.array(beats)
    template = np.median(beats, axis=0)
    corr = np.nanmean([np.corrcoef(b, template)[0, 1] for b in beats if np.std(b) > 0])
    return template, float(corr)


def _qrs_width(beat):
    """Onset: last point before R back at the PR baseline. Offset: first point after the
    S wave back at the ST level (so a raised/lowered ST segment does not widen the QRS)."""
    r = int(np.where(GRID_MS == 0)[0][0])
    pre = np.where((np.abs(beat[:r]) < 0.1) & (GRID_MS[:r] >= -120))[0]
    onset = GRID_MS[pre[-1]] if len(pre) else -120
    s_window = (GRID_MS >= 0) & (GRID_MS <= 80)
    s_idx = int(np.where(s_window)[0][np.argmin(beat[s_window])])
    st_level = _at(beat, 100, 160)
    post = np.where((np.abs(beat - st_level) < 0.1) & (GRID_MS > GRID_MS[s_idx]) & (GRID_MS <= 200))[0]
    offset = GRID_MS[post[0]] if len(post) else 200
    return float(offset - onset)


def ecg_feature_vector(times_ms, adc, leads_off=None) -> dict | None:
    """Return the feature dict for one ECG window, or None if it is unusable."""
    return analyze_window(times_ms, adc, leads_off)[0]


def analyze_window(times_ms, adc, leads_off=None):
    """Return (feature dict or None, rhythm EcgAnalysis)."""
    times = np.asarray(times_ms, dtype=float)
    adc = np.asarray(adc, dtype=float)
    leads_off = np.zeros(len(adc), bool) if leads_off is None else np.asarray(leads_off, bool)

    rhythm = analyze_ecg(times, adc, leads_off)
    if rhythm.heart_rate_bpm is None or len(rhythm.r_peak_times_ms) < 3:
        return None, rhythm

    keep = ~leads_off
    t, x = times[keep], adc[keep]
    fs = rhythm.sample_rate_hz
    # 0.5 Hz high-pass keeps the ST segment; low-pass limited by sampling rate.
    clean = _bandpass(x, fs, 0.5, 40.0)
    template, consistency = median_beat(t, clean, np.asarray(rhythm.r_peak_times_ms))
    if template is None:
        return None, rhythm

    baseline = _at(template, -120, -60)          # PR segment
    template = template - baseline
    r_amp = template[GRID_MS == 0][0]
    if abs(r_amp) < 1e-6:
        return None, rhythm
    sign = np.sign(r_amp)
    beat = template / abs(r_amp) * sign           # R = +1 after normalisation

    qrs_width = _qrs_width(beat)
    t_seg = beat[(GRID_MS >= 200) & (GRID_MS <= 450)]

    return {
        "hr": rhythm.heart_rate_bpm,
        "hrv_rmssd": rhythm.rmssd_ms or 0.0,
        "hrv_sdnn": rhythm.sdnn_ms or 0.0,
        "rr_irregularity": rhythm.rr_irregularity or 0.0,
        "p_amp": _at(beat, -250, -80, np.max),
        "q_depth": -_at(beat, -60, -10, np.min),
        "s_depth": -_at(beat, 10, 80, np.min),
        "qrs_width_ms": qrs_width,
        "st_j": _at(beat, 60, 80),
        "st_dev": _at(beat, 100, 160),
        "st_slope": _at(beat, 140, 160) - _at(beat, 60, 80),
        "t_amp": float(t_seg[np.argmax(np.abs(t_seg))]),
        "beat_consistency": consistency,
        "signal_quality": rhythm.signal_quality,
    }, rhythm
