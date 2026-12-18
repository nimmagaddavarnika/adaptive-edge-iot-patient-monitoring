import pytest

from rpm.ecg import analyze_ecg
from rpm.simulator import SCENARIOS, Simulator


def run(name, n=500, seed=3):
    sim = Simulator(SCENARIOS[name], seed=seed)
    sim.records(60)
    recs = sim.records(n)
    return analyze_ecg([r["timestamp"] for r in recs], [r["ecg_raw"] for r in recs], [r["ecg_leads_off"] for r in recs])


@pytest.mark.parametrize("name,hr", [("Normal (resting)", 72), ("Bradycardia", 42), ("Tachycardia at rest", 138)])
def test_heart_rate(name, hr):
    assert run(name).heart_rate_bpm == pytest.approx(hr, rel=0.08)


def test_st_elevation_and_depression_detected():
    assert "ST_ELEVATION" in run("Heart attack: ST elevation (STEMI-like)").flags
    assert "ST_DEPRESSION" in run("Ischemia: ST depression (NSTEMI-like)").flags
    assert abs(run("Normal (resting)").st_deviation) < 0.1


def test_irregular_rhythm():
    assert run("Atrial-fibrillation-like rhythm").rr_irregularity >= 0.2


def test_bad_signal_is_flagged_not_diagnosed():
    assert run("Electrodes off").flags == ["LEADS_OFF"]
    motion = run("Motion artifact")
    assert motion.signal_quality < 0.4 and motion.flags == ["POOR_SIGNAL_QUALITY"]
