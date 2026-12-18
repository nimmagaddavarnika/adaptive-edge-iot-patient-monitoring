import pandas as pd
import pytest

from rpm.monitor import Monitor
from rpm.simulator import SCENARIOS, Simulator


def assess(bundle, name, windows=3):
    mon = Monitor(bundle)
    sim = Simulator(SCENARIOS[name], seed=11)
    out = []
    for i in range(windows):
        mon.ingest(sim.records(500 if i == 0 else 100))
        out.append(mon.assess(update_baseline=False))
    return out


@pytest.mark.parametrize("name,expected", [
    ("Normal (resting)", "NORMAL"),
    ("Sleeping (lying down)", "NORMAL"),
    ("Walking", "ACTIVITY_RELATED"),
    ("Exercise", "ACTIVITY_RELATED"),
    ("Tachycardia at rest", "WARNING"),
    ("Atrial-fibrillation-like rhythm", "WARNING"),
    ("Ischemia: ST depression (NSTEMI-like)", "WARNING"),
    ("Old heart attack (Q waves, inverted T)", "WARNING"),
    ("Heart attack: ST elevation (STEMI-like)", "CRITICAL"),
    ("Electrodes off", "SIGNAL_CHECK"),
])
def test_end_to_end_levels(bundle, name, expected):
    assert assess(bundle, name)[-1].decision.level == expected


def test_critical_requires_persistence(bundle):
    first = assess(bundle, "Heart attack: ST elevation (STEMI-like)", windows=1)[0]
    assert first.decision.level == "WARNING"


def test_shape_analysis_paused_during_vigorous_activity(bundle):
    a = assess(bundle, "Exercise")[-1]
    assert a.activity.state == "VIGOROUS ACTIVITY" and a.probabilities is None


def test_findings_name_their_source(bundle):
    a = assess(bundle, "Heart attack: ST elevation (STEMI-like)")[-1]
    assert {"Clinical rule"} <= {f.source for f in a.decision.findings}


def test_explanations(bundle):
    a = assess(bundle, "Old heart attack (Q waves, inverted T)")[-1]
    assert a.label_idx == 1 and a.shap is not None and len(a.reasons) == 4
    weights = Monitor(bundle).explainer.lime_weights(pd.DataFrame([a.ecg_features])[bundle["features"]],
                                                     a.label_idx, num_samples=300)
    assert len(weights) == len(bundle["features"])
