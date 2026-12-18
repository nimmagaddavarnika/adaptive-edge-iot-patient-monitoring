from rpm.ecg_features import ecg_feature_vector
from rpm.simulator import SCENARIOS, Simulator


def features(name):
    sim = Simulator(SCENARIOS[name], fs=100, seed=4)
    sim.records(100)
    recs = sim.records(1000)
    return ecg_feature_vector([r["timestamp"] for r in recs], [r["ecg_raw"] for r in recs],
                              [r["ecg_leads_off"] for r in recs])


def test_normal_beat_morphology():
    f = features("Normal (resting)")
    assert abs(f["st_dev"]) < 0.1 and f["t_amp"] > 0.1 and f["beat_consistency"] > 0.9


def test_st_shift_measured():
    assert features("Heart attack: ST elevation (STEMI-like)")["st_dev"] > 0.15
    assert features("Ischemia: ST depression (NSTEMI-like)")["st_dev"] < -0.1


def test_unusable_signal_returns_none():
    assert features("Electrodes off") is None
