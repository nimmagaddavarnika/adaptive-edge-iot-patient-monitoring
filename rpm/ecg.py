"""Single-lead ECG analysis for the AD8232 stream.

Pan-Tompkins style R-peak detection, R-R interval / HRV metrics, rhythm flags and a
beat-averaged ST-segment deviation estimate. The ESP32 samples the ECG inline in its
main loop (~40-50 Hz, not a fixed timer), so the sample rate is measured from the
timestamps rather than assumed.

Limitations (deliberate, documented): a single chest lead at ~45 Hz cannot localise
an infarct the way a 12-lead ECG does, and ST measurement at this rate is coarse.
The ST feature is a screening signal for the risk model, not a diagnosis.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

ADC_MAX = 4095
RR_MIN_MS, RR_MAX_MS = 250, 2000


@dataclass
class EcgAnalysis:
    sample_rate_hz: float = 0.0
    r_peak_times_ms: list = field(default_factory=list)
    rr_intervals_ms: list = field(default_factory=list)
    heart_rate_bpm: float | None = None
    rmssd_ms: float | None = None
    sdnn_ms: float | None = None
    rr_irregularity: float | None = None
    st_deviation: float | None = None
    signal_quality: float = 0.0
    flags: list = field(default_factory=list)


def _bandpass(x, fs, low, high, order=2):
    nyq = fs / 2
    high = min(high, nyq * 0.9)
    if high <= low:
        return x - np.mean(x)
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x)


def _mean_in(times, values, start, end):
    mask = (times >= start) & (times <= end)
    return float(np.mean(values[mask])) if mask.any() else None


def _beat_consistency(times, signal, r_times):
    """Mean correlation of each beat (-200..+350 ms around R) with the average beat."""
    grid = np.linspace(-200, 350, 23)
    beats = [np.interp(t + grid, times, signal) for t in r_times
             if t + grid[0] >= times[0] and t + grid[-1] <= times[-1]]
    if len(beats) < 3:
        return None
    beats = np.array(beats)
    template = beats.mean(axis=0)
    corrs = [np.corrcoef(b, template)[0, 1] for b in beats if np.std(b) > 0]
    return float(np.nanmean(corrs)) if corrs else None


def analyze_ecg(times_ms, values, leads_off) -> EcgAnalysis:
    times = np.asarray(times_ms, dtype=float)
    raw = np.asarray(values, dtype=float)
    off = np.asarray(leads_off, dtype=bool)
    result = EcgAnalysis()

    if len(times) < 20:
        result.flags = ["INSUFFICIENT_DATA"]
        return result

    lead_on_frac = 1.0 - off.mean()
    if lead_on_frac < 0.6:
        result.signal_quality = round(lead_on_frac * 0.3, 2)
        result.flags = ["LEADS_OFF"]
        return result

    times, raw = times[~off], raw[~off]
    saturated_frac = np.mean((raw <= 5) | (raw >= ADC_MAX - 5))

    diffs = np.diff(times)
    diffs = diffs[diffs > 0]
    fs = 1000.0 / np.median(diffs) if len(diffs) else 0.0
    result.sample_rate_hz = round(fs, 1)
    if fs < 20 or len(raw) < 2 * fs:
        result.flags = ["INSUFFICIENT_DATA"]
        return result

    # --- Pan-Tompkins: band-pass -> derivative -> square -> moving-window integrate
    filtered = _bandpass(raw, fs, 5.0, 15.0)
    squared = np.diff(filtered, prepend=filtered[0]) ** 2
    win = max(1, int(0.15 * fs))
    integrated = np.convolve(squared, np.ones(win) / win, mode="same")
    threshold = 0.3 * np.percentile(integrated, 99)
    candidates, _ = find_peaks(integrated, height=threshold, distance=max(1, int(RR_MIN_MS / 1000 * fs)))

    # --- Refine each candidate to the true R location on the baseline-corrected signal
    detrended = _bandpass(raw, fs, 0.5, 20.0)
    search = max(1, int(0.12 * fs))
    r_idx = []
    for c in candidates:
        lo, hi = max(0, c - search), min(len(raw), c + search + 1)
        r_idx.append(lo + int(np.argmax(np.abs(detrended[lo:hi]))))
    r_idx = sorted(set(r_idx))
    r_times = times[r_idx]
    result.r_peak_times_ms = r_times.tolist()

    rr_all = np.diff(r_times)
    rr = rr_all[(rr_all > RR_MIN_MS) & (rr_all < RR_MAX_MS)]
    rr_plausible = len(rr) / len(rr_all) if len(rr_all) else 0.0
    result.rr_intervals_ms = rr.tolist()

    quality = lead_on_frac * (1 - saturated_frac) * (0.5 + 0.5 * rr_plausible)
    # Morphology consistency: real heartbeats look alike; motion noise does not.
    consistency = _beat_consistency(times, detrended, r_times)
    if consistency is not None:
        quality *= float(np.clip((consistency - 0.4) / 0.45, 0, 1))
    if len(rr) < 2:
        result.signal_quality = round(quality * 0.4, 2)
        result.flags = ["TOO_FEW_BEATS"]
        return result

    hr = 60000.0 / np.median(rr)
    sd = np.diff(rr)
    irregularity = float(np.mean(np.abs(sd) / rr[:-1] > 0.15)) if len(sd) else 0.0
    # Very irregular R-R with few plausible beats usually means noise, not arrhythmia.
    if rr_plausible < 0.7:
        quality *= 0.6

    result.heart_rate_bpm = round(float(hr), 1)
    result.rmssd_ms = round(float(np.sqrt(np.mean(sd ** 2))), 1) if len(sd) else 0.0
    result.sdnn_ms = round(float(np.std(rr)), 1)
    result.rr_irregularity = round(irregularity, 3)
    result.signal_quality = round(float(np.clip(quality, 0, 1)), 2)

    # --- ST deviation: (ST level - PR baseline) / R amplitude, median over beats.
    # PR baseline: 120-60 ms before R. ST: 100-160 ms after R (~J + 60 ms).
    st_values = []
    for t in r_times:
        base = _mean_in(times, raw, t - 120, t - 60)
        st = _mean_in(times, raw, t + 100, t + 160)
        r_val = raw[np.argmin(np.abs(times - t))]
        if base is None or st is None:
            continue
        amp = r_val - base
        if abs(amp) < 1e-6:
            continue
        st_values.append((st - base) / abs(amp))
    if st_values:
        result.st_deviation = round(float(np.median(st_values)), 3)

    flags = []
    if hr > 100:
        flags.append("TACHYCARDIA")
    elif hr < 50:
        flags.append("BRADYCARDIA")
    if irregularity >= 0.25:
        flags.append("IRREGULAR_RHYTHM")
    if len(rr) > 1 and rr[-1] > 1.8 * np.median(rr[:-1]):
        flags.append("POSSIBLE_PAUSE_OR_MISSED_BEAT")
    if result.st_deviation is not None:
        if result.st_deviation > 0.1:
            flags.append("ST_ELEVATION")
        elif result.st_deviation < -0.1:
            flags.append("ST_DEPRESSION")
    result.flags = flags or ["NORMAL_SINUS_PATTERN"]
    if result.signal_quality < 0.4:
        result.flags = ["POOR_SIGNAL_QUALITY"]  # rhythm/ST flags are unreliable on noise
    return result
