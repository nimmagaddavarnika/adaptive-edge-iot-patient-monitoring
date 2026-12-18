import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def bundle():
    """Small demo model from simulated heartbeats, so tests never need the PTB-XL download."""
    from rpm.model import build_demo_bundle
    return build_demo_bundle(n_per_scenario=30)
