"""Adaptive Edge-IoT RPM — explainable, motion-aware cardiac monitoring dashboard (research prototype).

Run:  streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

from rpm.config import DATA_DIR, ROOT, SERIAL_PORT
from rpm.ecg_features import FEATURE_LABELS
from rpm.model import load_ecg_model
from rpm.monitor import Monitor
from rpm.simulator import SCENARIOS
from rpm.sources import ReplaySource, SerialSource, SimulatedSource

st.set_page_config(page_title="Cardiac risk monitor", page_icon=":material/cardiology:", layout="wide")

CLASS_COLORS = ["#2e7d32", "#c62828", "#ef6c00", "#6a1b9a"]
SOURCE_BADGE = {"AI model": ":blue-badge[AI model]", "Clinical rule": ":orange-badge[Clinical rule]",
                "Context": ":gray-badge[Context]"}
LEVEL_STYLE = {
    "CRITICAL": (st.error, ":material/emergency:"),
    "WARNING": (st.warning, ":material/warning:"),
    "SIGNAL_CHECK": (st.info, ":material/sensors_off:"),
    "ACTIVITY_RELATED": (st.info, ":material/directions_run:"),
    "NORMAL": (st.success, ":material/check_circle:"),
}


@st.cache_resource(show_spinner="Loading the ECG model...")
def get_bundle():
    return load_ecg_model()


bundle = get_bundle()
if "monitor" not in st.session_state:
    st.session_state.monitor = Monitor(bundle)
    st.session_state.source = None
    st.session_state.source_key = None
monitor: Monitor = st.session_state.monitor

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header(":material/sensors: Data source")
    mode = st.segmented_control("Source", ["Simulator", "Live ESP32", "Replay CSV"], default="Simulator",
                                key="mode") or "Simulator"
    manual_spo2 = None
    if mode == "Simulator":
        scenario_name = st.selectbox("Scenario", list(SCENARIOS), key="scenario")
        st.caption(SCENARIOS[scenario_name].description)
        key = ("sim",)
    elif mode == "Live ESP32":
        port = st.text_input("Serial port", SERIAL_PORT)
        key = ("serial", port)
    else:
        csvs = sorted(p.name for p in DATA_DIR.glob("*.csv") if not p.name.startswith("ptbxl_")) or ["ecg_log.csv"]
        csv_name = st.selectbox("Recording", csvs)
        key = ("replay", csv_name)
    if mode != "Simulator":
        if st.toggle("Enter SpO2 manually", value=False,
                     help="The firmware does not stream the MAX30102 red channel yet, so there is no "
                          "measured SpO2. Off = SpO2 is ignored by the alert rules."):
            manual_spo2 = st.slider("SpO2 (%)", 80.0, 100.0, 97.0, 0.5)
    show_lime = st.toggle("Compute LIME explanation", value=False, help="Slower; recomputed every refresh.")

    st.header(":material/person: Patient risk factors")
    st.caption("Context only — not model inputs and never presented as the cause of a reading.")
    age = st.number_input("Age", 1, 120, 55)
    factors = st.pills("Known risk factors", ["Smoking", "Hypertension", "Diabetes", "High cholesterol",
                                               "Obesity", "Physical inactivity", "Family history"],
                       selection_mode="multi")

# ------------------------------------------------------------------ source lifecycle
if st.session_state.source_key != key:
    if st.session_state.source:
        st.session_state.source.close()
    st.session_state.source = None
    monitor.reset()
    try:
        if key[0] == "sim":
            st.session_state.source = SimulatedSource(SCENARIOS[scenario_name])
        elif key[0] == "serial":
            st.session_state.source = SerialSource(key[1])
        else:
            st.session_state.source = ReplaySource(DATA_DIR / key[1])
        st.session_state.source_key = key
    except Exception as e:  # noqa: BLE001 - surface any connection problem to the user
        st.session_state.source_key = None
        st.sidebar.error(f"Could not open source: {e}")
if mode == "Simulator" and st.session_state.source:
    st.session_state.source.set_scenario(SCENARIOS[scenario_name])

# ------------------------------------------------------------------ header
st.title(":material/ecg_heart: Explainable, motion-aware cardiac monitor")
st.caption("ESP32 + AD8232 ECG + MAX30102 PPG + MPU6050 motion · AI trained on real ECGs (PTB-XL) + clinical rules "
           "+ activity context · **Academic prototype — not a medical device. In an emergency call your local "
           "emergency number.**")
if bundle.get("is_demo"):
    st.warning(bundle["data_note"], icon=":material/science:")

live_tab, how_tab, patient_tab, model_tab = st.tabs([
    ":material/monitor_heart: Live monitor", ":material/lightbulb: How it decides",
    ":material/person: Patient context", ":material/model_training: Model card"])


@st.fragment(run_every=1.0)
def live_panel():
    src = st.session_state.source
    if src is None:
        st.info("Choose a working data source in the sidebar.")
        return
    try:
        monitor.ingest(src.read())
    except Exception as e:  # noqa: BLE001
        st.error(f"Lost connection to data source: {e}")
        return
    a = monitor.assess(spo2=manual_spo2)
    if a is None:
        st.info("Collecting signal... (need a few seconds of data)")
        return

    d = a.decision
    show, icon = LEVEL_STYLE[d.level]
    show(f"**{d.level.replace('_', ' ')}**  \n"
         + "  \n".join(f"{SOURCE_BADGE[x.source]} {x.text}" for x in d.findings)
         + f"  \n*Edge policy:* {d.sampling_policy}", icon=icon)
    if d.level == "CRITICAL":
        st.error("If the person has chest pain/pressure, breathlessness, sweating, nausea or pain spreading to "
                 "the arm, jaw or back, **call emergency services now**. Do not wait for the device.",
                 icon=":material/call:")

    f = a.ecg_features or {}
    act = a.activity
    with st.container(horizontal=True):
        st.metric("Heart rate", f"{a.hr:.0f} bpm" if a.hr else "--",
                  f"normal for activity: {act.hr_range[0]}–{act.hr_range[1]}", delta_color="off", border=True)
        st.metric("Activity", act.label.title(), f"posture: {act.posture} · cadence {act.cadence_hz:.1f} Hz", delta_color="off", border=True)
        st.metric("SpO2", f"{a.spo2:.1f} %" if a.spo2 else "--", border=True)
        st.metric("ST level", f"{f['st_dev']:+.2f}" if f else "--", help="Relative to R-wave height. "
                  "≥ +0.10 elevation (acute MI sign), ≤ −0.10 depression (ischemia).", border=True)
        st.metric("Q-wave depth", f"{f['q_depth']:.2f}" if f else "--", help="> 0.25 suggests old MI.", border=True)
        st.metric("T wave", f"{f['t_amp']:+.2f}" if f else "--", help="Negative = inverted.", border=True)
        st.metric("Rhythm irregularity", f"{a.rhythm.rr_irregularity or 0:.0%}", border=True)
        st.metric("Signal quality", f"{a.rhythm.signal_quality:.2f}", border=True)

    win = monitor.window()
    t0 = win[-1]["timestamp"]
    sig = pd.DataFrame({"t": [(r["timestamp"] - t0) / 1000 for r in win], "ECG": [r["ecg_raw"] for r in win],
                        "PPG": [r["ir"] for r in win],
                        "accel": [(r["ax"] ** 2 + r["ay"] ** 2 + r["az"] ** 2) ** 0.5 / 16384 for r in win]})
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.markdown(f"**ECG (AD8232)** · {a.rhythm.sample_rate_hz:.0f} Hz · flags: `{', '.join(a.rhythm.flags)}`")
            peaks = pd.DataFrame({"t": [(t - t0) / 1000 for t in a.rhythm.r_peak_times_ms]})
            peaks["ECG"] = [sig["ECG"].iloc[(sig["t"] - t).abs().argmin()] for t in peaks["t"]]
            line = alt.Chart(sig).mark_line(strokeWidth=1.2).encode(
                x=alt.X("t", title="seconds"), y=alt.Y("ECG", title="ADC", scale=alt.Scale(zero=False)))
            dots = alt.Chart(peaks).mark_point(color="#e4572e", filled=True, size=40).encode(x="t", y="ECG")
            st.altair_chart((line + dots).properties(height=230))
            st.caption("Red dots = detected heartbeats (R-peaks, Pan-Tompkins).")
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**PPG (MAX30102 IR)**")
            st.line_chart(sig, x="t", y="PPG", height=150)
        with c2, st.container(border=True):
            st.markdown("**Motion (|accel|, g)**")
            st.line_chart(sig, x="t", y="accel", height=150)

    with right:
        with st.container(border=True):
            st.markdown("**AI heartbeat-shape assessment** (trained on real ECGs)")
            if a.probabilities is None:
                st.info("Paused — the AI only reads heartbeat shape when the signal is clean and the person is "
                        "not moving vigorously.", icon=":material/pause_circle:")
            else:
                classes = bundle["classes"]
                probs = pd.DataFrame({"class": classes, "probability": a.probabilities})
                st.altair_chart(alt.Chart(probs).mark_bar().encode(
                    x=alt.X("probability", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("class", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
                    color=alt.Color("class", legend=None, scale=alt.Scale(domain=classes, range=CLASS_COLORS)),
                ).properties(height=160))
        if a.shap is not None:
            with st.container(border=True):
                st.markdown(f"**Why does the AI say “{a.label}”?** (SHAP)")
                shap_df = a.shap.head(8).assign(direction=lambda x: x["contribution"].gt(0).map(
                    {True: "towards", False: "away from"}))
                st.altair_chart(alt.Chart(shap_df).mark_bar().encode(
                    x=alt.X("contribution", title="SHAP contribution"),
                    y=alt.Y("description", sort=None, title=None, axis=alt.Axis(labelLimit=220)),
                    color=alt.Color("direction", scale=alt.Scale(domain=["towards", "away from"],
                                                                 range=["#c62828", "#1565c0"]),
                                    legend=alt.Legend(orient="bottom", title=f"pushes the AI … “{a.label}”")),
                    tooltip=["description", alt.Tooltip("value", format=".2f"),
                             alt.Tooltip("contribution", format=".3f")],
                ).properties(height=240))
                for line in a.reasons:
                    st.markdown(f"- {line}")

    if show_lime and a.ecg_features and a.probabilities is not None:
        with st.container(border=True):
            st.markdown("**LIME local explanation** — a simple model fitted around this one reading")
            weights = monitor.explainer.lime_weights(pd.DataFrame([a.ecg_features])[bundle["features"]],
                                                     a.label_idx)
            st.dataframe(pd.DataFrame(weights, columns=["condition", "weight"]).assign(
                effect=lambda x: x["weight"].gt(0).map({True: "supports", False: "opposes"})), hide_index=True)

    hist = pd.DataFrame(monitor.history).dropna(subset=["hr"])
    if len(hist) > 2:
        with st.container(border=True):
            st.markdown("**Trend** — heart rate and AI heart-attack probability")
            hist["t"] -= hist["t"].iloc[-1]
            base = alt.Chart(hist).encode(x=alt.X("t", title="seconds ago"))
            st.altair_chart(alt.layer(
                base.mark_line(color="#1565c0").encode(y=alt.Y("hr", title="HR (bpm)")),
                base.mark_line(color="#c62828", strokeDash=[4, 3]).encode(
                    y=alt.Y("mi_prob", title="MI probability", scale=alt.Scale(domain=[0, 1]))),
            ).resolve_scale(y="independent").properties(height=180))


with live_tab:
    live_panel()

with how_tab:
    st.subheader("Three components, one decision")
    st.markdown(
        "Every 10 seconds the monitor combines three independent sources. Each alert line says which "
        "one raised it.\n\n"
        f"1. {SOURCE_BADGE['Context']} **Activity and posture (MPU6050).** Classifies lying still / resting / "
        "light / vigorous activity. Heart rate is judged against what is normal *for that activity* "
        "(130 bpm while running is fine, while lying down it is not). Heartbeat-*shape* analysis is paused during "
        "vigorous movement, because movement noise can imitate ST changes.\n"
        f"2. {SOURCE_BADGE['AI model']} **AI model trained on 18,000+ real ECGs (PTB-XL).** Reads 14 measurements "
        "of the average heartbeat — Q-wave depth, T-wave direction, QRS width, ST level, rhythm — and gives "
        "probabilities for *normal*, *heart attack*, *ischemia* and *atrial fibrillation*. SHAP shows which "
        "measurements drove each prediction.\n"
        f"3. {SOURCE_BADGE['Clinical rule']} **Clinical rules.** PTB-XL's heart-attack cases are mostly *past* "
        "attacks (scarring: deep Q waves, inverted T), so a heart attack *happening now* is caught by an explicit "
        "ST-elevation rule, inspired by STEMI criteria, that must persist in 2 of 3 windows before going CRITICAL. "
        "ST depression → ischemia warning. SpO2 < 92 % → warning, < 88 % → critical.")
    st.subheader("What this device can and cannot see")
    st.table(pd.DataFrame([
        ["Possible acute heart attack", "ST elevation", "Rule only — tested on simulated signals, not a diagnosis"],
        ["Past heart attack / scar", "Deep Q waves, inverted T, wide QRS", "Yes — AI model"],
        ["Reduced blood flow (ischemia)", "ST depression, T-wave changes", "Partly — AI model + rule"],
        ["Atrial fibrillation", "Irregular rhythm, no P waves", "Yes — AI model (AUC 0.95)"],
        ["Blocked artery at rest (stable)", "Often a normal ECG", "No — needs stress test / angiography"],
        ["Heart failure, valve disease", "Echo, blood tests", "No"],
    ], columns=["Condition", "Typical sign", "Detectable here?"]), hide_index=True)

with patient_tab:
    st.subheader("Patient risk factors")
    st.caption("Static profile information. It changes how seriously a clinician should take a warning, but does "
               "**not** imply that any factor caused the current reading.")
    st.markdown(f"**Age:** {age}  \n**Reported risk factors:** {', '.join(factors) if factors else 'none selected'}")
    if age >= 55 or len(factors) >= 2:
        st.warning("Elevated background cardiovascular risk — warnings for this person deserve prompt attention.",
                   icon=":material/info:")

with model_tab:
    st.subheader("Model card")
    m = bundle.get("metrics")
    if not m:
        st.warning(bundle["data_note"], icon=":material/science:")
    else:
        st.markdown(f"**{m['model']}** trained on **PTB-XL** (real, cardiologist-labelled ECGs) · lead **{m['lead']}** "
                    f"at **{m['fs']} Hz** (the ESP32's rate) · `{bundle.get('path', '')}`. Tested on "
                    f"**{m['n_test']} ECGs from patients never seen in training**.")
        with st.container(horizontal=True):
            st.metric("Heart attack vs normal — AUC", f"{m['mi_vs_normal']['auc']:.3f}", border=True)
            st.metric("Heart-attack sensitivity", f"{m['mi_vs_normal']['sensitivity']:.1%}", border=True)
            st.metric("Specificity", f"{m['mi_vs_normal']['specificity']:.1%}", border=True)
            st.metric("AF detection — AUC", f"{m['per_class_auc']['ARRHYTHMIA (AF/FLUTTER)']:.3f}", border=True)
            st.metric("4-class macro AUC", f"{m['macro_auc']:.3f}", border=True)
        st.caption("AUC: 0.5 = guessing, 1.0 = perfect. Sensitivity: share of heart attacks caught. "
                   "Specificity: share of normal ECGs correctly cleared.")
        rep = m["report"]
        st.dataframe(pd.DataFrame({c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"],
                                       "AUC": m["per_class_auc"][c], "test ECGs": int(rep[c]["support"])}
                                   for c in bundle["classes"]}).T, column_config={
            "precision": st.column_config.NumberColumn(format="%.2f"),
            "recall": st.column_config.NumberColumn(format="%.2f"),
            "AUC": st.column_config.NumberColumn(format="%.3f")})
    report_dir = ROOT / "reports" / "ptbxl"
    imgs = [(report_dir / n, c) for n, c in [("confusion_matrix.png", "Confusion matrix (100 Hz report model)"),
                                             ("roc_curves.png", "ROC curves"),
                                             ("shap_mi_importance.png", "What drives the heart-attack prediction")]]
    if all(p.exists() for p, _ in imgs):
        cols = st.columns(3)
        for col, (p, cap) in zip(cols, imgs):
            col.image(str(p), caption=cap)
    st.caption("Feature glossary: " + " · ".join(FEATURE_LABELS.values()))
