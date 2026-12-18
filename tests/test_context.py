from rpm.context import classify_activity
from rpm.simulator import SCENARIOS, Simulator


def activity(name):
    return classify_activity(Simulator(SCENARIOS[name], seed=1).records(500))


def test_activity_states():
    assert activity("Normal (resting)").state == "RESTING"
    assert activity("Sleeping (lying down)").state == "LYING STILL"
    assert activity("Sleeping (lying down)").posture == "lying"
    assert activity("Walking").state == "LIGHT ACTIVITY"
    assert activity("Exercise").state == "VIGOROUS ACTIVITY"


def test_shape_analysis_gate():
    assert activity("Walking").shape_analysis_ok
    assert not activity("Exercise").shape_analysis_ok


# ---- activity labels (sleeping / resting / walking / jogging / running / other) -------------
import pytest
from rpm.simulator import SCENARIOS, Simulator


@pytest.mark.parametrize("scenario,expected", [
    ("Normal (resting)", "resting"),
    ("Sleeping (lying down)", "sleeping"),
    ("Walking", "walking"),
    ("Jogging", "jogging"),
    ("Running", "running"),
    ("Motion artifact", "other movement"),
])
def test_activity_label(scenario, expected):
    records = Simulator(SCENARIOS[scenario], seed=1).records(500)
    assert classify_activity(records).label == expected
