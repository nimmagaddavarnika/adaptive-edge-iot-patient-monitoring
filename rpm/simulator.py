"""Physiological signal simulator that speaks the exact ESP32 record format.

Lets the whole pipeline (dashboard, model training, tests) run without hardware, and
lets you demonstrate conditions you cannot safely produce on a volunteer — e.g. an
ST-elevation (heart-attack-like) ECG. The ECG is a sum-of-Gaussians PQRST model
(after McSharry et al., 2003) sampled at ~50 Hz and scaled to the AD8232/ESP32 12-bit ADC.
"""

from dataclasses import dataclass

import numpy as np

ACCEL_LSB_PER_G = 16384  # MPU6050 at +/-2 g


@dataclass(frozen=True)
class Scenario:
    name: str
    hr: float = 72              # mean heart rate (bpm)
    rr_jitter: float = 0.03     # normal beat-to-beat variability (fraction)
    af: float = 0.0             # extra random R-R irregularity (AF-like), fraction
    st: float = 0.0             # ST shift, fraction of R amplitude (+ elevation)
    spo2: float = 98.0
    motion: float = 0.02        # accel oscillation amplitude in g
    noise: float = 0.02         # ECG noise, fraction of R amplitude
    leads_off: bool = False
    q_extra: float = 0.0        # extra Q-wave depth (pathological Q = old infarct)
    t_scale: float = 1.0        # T-wave size; negative = inverted T (ischemia / old MI)
    lying: bool = False         # posture: gravity along the body's x axis
    cadence: float = 1.8        # rhythm of the body movement in Hz (steps per second)
    description: str = ""


SCENARIOS = {s.name: s for s in [
    Scenario("Normal (resting)", description="Healthy sinus rhythm at rest."),
    Scenario("Sleeping (lying down)", hr=58, lying=True, motion=0.01,
             description="Low heart rate while lying still — normal during sleep."),
    Scenario("Walking", hr=98, motion=0.15, noise=0.03,
             description="Moderate activity; ECG still analysable."),
    Scenario("Exercise", hr=128, motion=0.35, noise=0.05, spo2=97, cadence=2.6,
             description="High heart rate explained by physical activity — should NOT alarm."),
    Scenario("Jogging", hr=148, motion=0.6, noise=0.05, spo2=97, cadence=2.6,
             description="Easy jog: fast heart rate explained by movement — should NOT alarm."),
    Scenario("Running", hr=168, motion=1.0, noise=0.06, spo2=96, cadence=3.1,
             description="Hard run: very fast heart rate explained by movement — should NOT alarm."),
    Scenario("Atrial-fibrillation-like rhythm", hr=112, af=0.25, spo2=96,
             description="Irregularly irregular R-R intervals."),
    Scenario("Bradycardia", hr=42, description="Abnormally slow heart rate at rest."),
    Scenario("Tachycardia at rest", hr=138, description="Fast heart rate with no motion to explain it."),
    Scenario("Heart attack: ST elevation (STEMI-like)", hr=104, st=0.30, spo2=92,
             description="Raised ST segment, tachycardia and falling SpO2 — acute MI pattern."),
    Scenario("Old heart attack (Q waves, inverted T)", hr=76, q_extra=0.35, t_scale=-0.8,
             description="Signs of past heart-muscle damage — what most PTB-XL MI cases look like."),
    Scenario("Ischemia: ST depression (NSTEMI-like)", hr=96, st=-0.22, spo2=94,
             description="Depressed ST segment — possible myocardial ischemia."),
    Scenario("Motion artifact", hr=80, motion=0.55, noise=0.35,
             description="Noisy ECG from movement — system should ask for a better signal."),
    Scenario("Electrodes off", leads_off=True, description="ECG pads disconnected."),
]}


class Simulator:
    """Generates consecutive firmware-format records for a scenario."""

    def __init__(self, scenario: Scenario, fs: float = 50.0, seed: int | None = None, start_ms: int = 0):
        self.scenario = scenario
        self.fs = fs
        self.rng = np.random.default_rng(seed)
        self.t_ms = float(start_ms)
        self.beats = []          # R-peak times (ms)
        self.rr_history = []
        self._next_beat = self.t_ms + self.rng.uniform(0, 600)
        self._rates = []

    def set_scenario(self, scenario: Scenario):
        self.scenario = scenario

    # ---------- beat timing
    def _extend_beats(self, until_ms):
        s = self.scenario
        while self._next_beat <= until_ms + 1500:
            self.beats.append(self._next_beat)
            rr = 60000.0 / max(s.hr, 20)
            rr *= 1 + self.rng.normal(0, s.rr_jitter) + (self.rng.uniform(-s.af, s.af) if s.af else 0)
            rr = float(np.clip(rr, 280, 2500))
            self.rr_history.append(rr)
            self._next_beat += rr
        self.beats = [b for b in self.beats if b > until_ms - 5000]

    # ---------- PQRST waveform (unitless, R = 1)
    def _ecg_value(self, t):
        s = self.scenario
        v = 0.0
        for b in self.beats:
            d = (t - b) / 1000.0
            if d < -0.4 or d > 0.7:
                continue
            k = np.sqrt(60.0 / max(s.hr, 40))  # QT shortens with HR (Bazett-like)
            v += 0.15 * np.exp(-((d + 0.18 * k) ** 2) / (2 * 0.025 ** 2))   # P
            v += -(0.17 + s.q_extra) * np.exp(-((d + 0.035) ** 2) / (2 * 0.010 ** 2))    # Q
            v += 1.00 * np.exp(-(d ** 2) / (2 * 0.018 ** 2))               # R
            v += -0.25 * np.exp(-((d - 0.04) ** 2) / (2 * 0.012 ** 2))     # S
            v += 0.37 * s.t_scale * np.exp(-((d - 0.30 * k) ** 2) / (2 * 0.050 ** 2))  # T
            if s.st:  # ST plateau between J point and T wave
                v += s.st / (1 + np.exp(-(d - 0.05) / 0.008)) / (1 + np.exp((d - 0.24 * k) / 0.02))
        return v

    def records(self, n: int) -> list[dict]:
        s = self.scenario
        dt = 1000.0 / self.fs
        self._extend_beats(self.t_ms + n * dt)
        out = []
        for _ in range(n):
            self.t_ms += dt * (1 + self.rng.normal(0, 0.05))  # inline sampling jitter
            t = self.t_ms
            sec = t / 1000.0

            # ECG -> 12-bit ADC (baseline wander + mains + random noise)
            ecg = self._ecg_value(t)
            ecg += s.noise * self.rng.normal() + 0.08 * np.sin(2 * np.pi * 0.25 * sec)
            ecg += 0.02 * np.sin(2 * np.pi * 50 * sec)
            ecg += s.motion * 0.4 * np.sin(2 * np.pi * 2.0 * sec + 1) * (s.noise > 0.1)
            adc = int(np.clip(2048 + 700 * ecg, 0, 4095))
            if s.leads_off:
                adc = 4095 if self.rng.random() < 0.7 else int(self.rng.uniform(0, 4095))

            # Beats that have happened -> firmware-style PPG BPM / avg / HRV
            past = [b for b in self.beats if b <= t]
            n_past = len(past)
            if n_past >= 2 and (not self._rates or self._rates[-1][0] != past[-1]):
                inst = 60000.0 / (past[-1] - past[-2])
                self._rates.append((past[-1], inst))
                self._rates = self._rates[-10:]
            rates = [r for _, r in self._rates]
            bpm = rates[-1] if rates else 0.0
            avg = int(np.mean(rates[-4:])) if rates else 0
            ivals = np.diff([b for b, _ in self._rates]) if len(self._rates) > 2 else []
            hrv = float(np.sqrt(np.mean(np.diff(ivals) ** 2))) if len(ivals) >= 9 else 0.0

            phase = ((t - past[-1]) / (60000.0 / s.hr)) if past else 0.0
            ir = int(120000 + 1500 * np.exp(-((phase - 0.2) ** 2) / 0.01) + self.rng.normal(0, 80))

            g = s.motion * np.sin(2 * np.pi * s.cadence * sec)
            gx_, gz_ = (1.0, 0.05) if s.lying else (0.02, 1.0)  # where gravity points
            ax = int((gx_ + 0.6 * g + self.rng.normal(0, 0.01)) * ACCEL_LSB_PER_G)
            ay = int((0.03 + 0.8 * g + self.rng.normal(0, 0.01)) * ACCEL_LSB_PER_G)
            az = int((gz_ + g + self.rng.normal(0, 0.01)) * ACCEL_LSB_PER_G)
            gyro = [int(self.rng.normal(0, 50 + 3000 * s.motion)) for _ in range(3)]

            out.append({
                "timestamp": int(t), "finger": 1, "ir": ir, "bpm": round(bpm, 2), "avg_bpm": avg,
                "ax": ax, "ay": ay, "az": az, "gx": gyro[0], "gy": gyro[1], "gz": gyro[2],
                "ecg_leads_off": int(s.leads_off), "ecg_raw": adc, "ecg_smoothed": adc,
                "buzzer": int(bpm > 120 or 0 < bpm < 45), "hrv": round(hrv, 2),
                # Not in the firmware protocol: the MAX30102 red channel isn't streamed yet,
                # so SpO2 comes from the simulator (or a manual value for live hardware).
                "spo2": round(float(np.clip(s.spo2 + self.rng.normal(0, 0.4), 70, 100)), 1),
            })
        return out
