# Adaptive Edge-IoT Patient Monitoring

**Explainable, motion-aware cardiac monitoring prototype** · ESP32 · ECG + PPG + IMU · PTB-XL · SHAP/LIME · Streamlit

A low-cost wearable (ESP32 + single-lead ECG + PPG + motion sensor) that watches for
heart-attack warning patterns and dangerous rhythms, **knows what the wearer is doing**
so exercise and movement noise do not cause false alarms, and **explains every alert**.

> **Academic research prototype — not a medical device.** A single-lead ECG cannot
> diagnose a heart attack; that needs a 12-lead ECG, troponin blood tests and a clinician.

## Results on real ECGs (PTB-XL)

The AI is trained on [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/), a public set of
21,799 real ECGs labelled by cardiologists. It uses **one lead only** (what the wearable sees)
and is tested on **1,838 recordings from patients it never saw during training**.

| Task (lead II, 100 Hz) | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Heart attack (MI) vs normal | 0.894 | 73.9% | 88.6% |
| Any abnormality vs normal | 0.891 | 85.4% | 72.7% |
| Atrial fibrillation / flutter vs rest | 0.955 | – | – |

At the ESP32's ~50 Hz rate the heart-attack AUC is 0.883, so a cheap sampling rate is
almost as good. Full report, charts and the lead/sampling-rate comparison are in
[reports/ptbxl/RESULTS.md](reports/ptbxl/RESULTS.md).

## How it decides: three components, one decision

```
 ESP32 ──serial──► rpm/sources.py  (live serial · CSV replay · simulator)
                        │  10-second windows
        ┌───────────────┼──────────────────────────┐
        ▼               ▼                          ▼
 rpm/context.py    rpm/ecg_features.py        SpO2 / PPG
 activity +        R-peaks, rhythm, median
 posture (MPU6050) heartbeat: Q, ST, T, QRS…
        │               │
        │       rpm/model.py  AI model (PTB-XL) ──► rpm/explain.py  SHAP · LIME · plain text
        │               │
        └──────► rpm/alerts.py ◄── clinical rules (ST elevation / depression, SpO2)
                        │  level + findings, each tagged AI model / Clinical rule / Context
                        ▼
                     app.py  Streamlit dashboard
```

1. **Context (MPU6050).** Classifies *lying still / resting / light / vigorous activity*.
   Heart rate is judged against what is normal for that activity, and heartbeat-shape
   analysis is paused during vigorous movement, when noise can imitate ST changes.
2. **AI model.** A Random Forest on 14 measurements of the median heartbeat (Q-wave depth,
   T-wave direction, QRS width, ST level, P wave, HRV, rhythm irregularity…). It outputs
   *normal / heart attack / ischemia / atrial fibrillation*.
3. **Clinical rules.** Only about 6% of PTB-XL's heart-attack recordings show *acute* ST
   elevation; most are past infarcts (Q waves, inverted T). So a heart attack happening
   now is caught by an explicit ST-elevation rule, inspired by STEMI criteria, that must
   persist in 2 of 3 windows before raising CRITICAL.

| Level | Example trigger | Edge policy |
|---|---|---|
| `NORMAL` | everything normal for the current activity | summarise every 10 s |
| `ACTIVITY_RELATED` | 130 bpm while running | summarise every 5 s |
| `SIGNAL_CHECK` | electrodes off, too much movement | ask to sit still / fix electrodes |
| `WARNING` | AF, ischemia, signs of past MI, HR abnormal for activity, SpO2 < 92% | stream every 2 s |
| `CRITICAL` | persistent ST elevation, SpO2 < 88% | continuous stream, buzzer, notify caregiver |

## Activity recognition

The MPU6050 gives six activity labels: **sleeping, resting, walking, jogging, running, other movement**.
They come from movement size plus *cadence* (steps per second, found with an FFT). The thresholds are
rules of thumb checked on the simulator, **not trained on labelled recordings yet**. Record your own
walking/jogging/running with `scripts/record_session.py` and check the labels before trusting them.
The heart-rate range judged "normal" depends on this activity.

## Explainability

- **Every alert line is tagged** with its source: AI model, clinical rule or context.
- **SHAP** shows which heartbeat measurements pushed the AI towards or away from its answer.
  Across the test set, the heart-attack prediction is driven mostly by QRS width, Q-wave
  depth and T-wave inversion, the same signs cardiologists use.
- **LIME** (optional) fits a simple local model around the current reading.
- **Plain-language reasons**, for example: "Q wave depth is 0.31× the R wave — a deep Q wave
  is a classic sign of a past heart attack."
- **Patient risk factors** are shown as context and never presented as the cause.

## Project layout

```
app.py                       Streamlit dashboard (simulator / live ESP32 / replay)
firmware/combined_sensor/combined_sensor.ino ESP32 firmware (MAX30102 + MPU6050 + AD8232 + buzzer)
rpm/ecg.py                   R-peak detection, rhythm, HRV, signal quality
rpm/ecg_features.py          median-beat morphology features (shared by training & device)
rpm/context.py               activity & posture from the accelerometer ("rest mode")
rpm/ptbxl.py                 PTB-XL loader and label mapping
rpm/model.py                 model loading (+ demo model if PTB-XL was never trained)
rpm/alerts.py                hybrid decision layer: AI + clinical rules + context
rpm/explain.py               SHAP, LIME, plain-language reasons
rpm/monitor.py               end-to-end pipeline, also a headless CLI
rpm/simulator.py             12 physiological scenarios in the exact firmware format
scripts/train_ptbxl.py       train + evaluate on PTB-XL, write reports/ptbxl/
scripts/check_serial.py      hardware smoke test
scripts/record_session.py    record a live session to CSV for replay
reports/ptbxl/               results, confusion matrix, ROC, SHAP charts
tests/                       pytest suite
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train on real ECGs (one-time; ~1.8 GB download from PhysioNet)
curl -L -o ptbxl.zip https://physionet.org/static/published-projects/ptb-xl/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip
unzip -q ptbxl.zip -d data/ && rm ptbxl.zip
python scripts/train_ptbxl.py --compare          # report model (100 Hz) + comparison table
python scripts/train_ptbxl.py --fs 50 --no-report # device model (ESP32 rate), used by the app

streamlit run app.py                   # open http://localhost:8501
pytest                                 # run the test suite (does not need PTB-XL)
```

Without the PTB-XL model the app still runs on a clearly labelled demo model.

No hardware? Choose **Simulator** in the sidebar and pick a scenario: normal, sleeping,
walking, exercise, AF-like rhythm, bradycardia, tachycardia, *heart attack: ST elevation*,
*old heart attack*, *ischemia: ST depression*, motion artifact or electrodes off.

With hardware: flash `firmware/combined_sensor/combined_sensor.ino` (Arduino IDE + ESP32 core,
SparkFun MAX3010x and MPU6050 libraries), then:

```bash
python scripts/check_serial.py --port /dev/cu.usbserial-0001
export RPM_SERIAL_PORT=/dev/cu.usbserial-0001
streamlit run app.py                   # choose "Live ESP32"
```

There is also a headless monitor: `python -m rpm.monitor --scenario "Heart attack: ST elevation (STEMI-like)"`.

## Hardware

| Component | Role |
|---|---|
| ESP32 Dev Module | Edge processor |
| MAX30102 | PPG and heart rate (SpO2 planned) |
| MPU6050 | 6-axis motion and activity context |
| AD8232 | Single-lead ECG |
| Active buzzer | Physical alerting |

## Engineering decisions and known limitations

- **Hospital ECGs vs wearable ECGs.** PTB-XL was recorded with clinical equipment at rest.
  The wearable signal is noisier, so performance on the device must be validated
  separately (see roadmap).
- **Acute vs past heart attack.** PTB-XL mostly contains established infarcts, so acute
  ST elevation is handled by a rule rather than learned. That rule is tested on simulated
  signals only.
- **Electrode placement.** Place the electrodes in the lead II position (right shoulder,
  left lower ribs). Lead II scored best on PTB-XL.
- **Single lead at about 45 Hz.** The ESP32 samples the ECG inline in its loop. The sample
  rate is measured from timestamps, not assumed. ST measurement at this rate is coarse,
  and one lead cannot locate an infarct.
- **SpO2** is not computed on the device yet, because the red channel is not streamed.
  It comes from the simulator, or is entered manually for live and replayed data.
- AD8232 on a breadboard picks up about 50 Hz mains noise. The firmware applies a moving
  average, and the analysis uses band-pass filtering plus a beat-shape consistency check.
- Instant BPM values outside 20–255 BPM are rejected on the device.

## Roadmap

- [x] Train and validate on real labelled ECG (PTB-XL), single lead, patient-wise split
- [ ] Robustness: add real motion noise (MIT-BIH Noise Stress Test) and measure accuracy vs noise
- [ ] Acute ST episodes: validate the ST rule on the European ST-T database
- [ ] Real-world test: false alarms per hour while resting, walking, running, sleeping
- [ ] Stream the MAX30102 red channel and compute SpO2 on the ESP32
- [ ] Timer-driven 250 Hz ECG sampling on the ESP32 for proper ST analysis
- [ ] 1D-CNN on raw waveforms, explained with Grad-CAM
- [ ] Run the decision logic on the ESP32 (TinyML) and send only summaries

## Screenshots

All screenshots below were taken with the dashboard's built-in **Simulator** (no patient data),
so the signals and alerts show how the system behaves, not clinical results.

### Live monitor

**Resting, everything normal**
![Live monitor, resting](images/01-live-monitor-normal.jpg)

**Running: heart rate is judged against the activity, so there is no false alarm**
![Live monitor, running](images/02-live-monitor-running.jpg)

**Simulated ST-elevation pattern: the clinical rule raises a CRITICAL alert**
![Live monitor, ST elevation alert](images/03-live-monitor-st-elevation-alert.jpg)

### Signals and trends

**ECG with detected heartbeats, PPG, motion and the AI assessment**
![ECG, PPG, motion and SHAP](images/04-ecg-ppg-motion-and-shap.jpg)

**While running, heartbeat-shape analysis is paused because movement noise can imitate ST changes**
![Running signals and trend](images/05-running-signals-and-trend.jpg)

### Explainability

**SHAP: which measurements pushed the AI towards its answer**
![SHAP explanation](images/06-normal-shap-explanation.jpg)

**LIME: a simple local model around one reading, plus the heart-rate and probability trend**
![LIME explanation and trend](images/07-lime-explanation-and-trend.jpg)

### How it decides and how well it works

**The three components behind each decision, and what the device can and cannot see**
![How it decides](images/08-how-it-decides.jpg)

**Model card: results on real ECGs from PTB-XL (50 Hz device model)**
![Model card](images/09-model-card.jpg)
