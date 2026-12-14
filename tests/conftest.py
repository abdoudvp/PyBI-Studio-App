import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from pybi.core.loader import load  # noqa: E402

SAMPLES = {"sales": "sales.csv", "education": "education.xlsx", "sensors": "sensors.csv"}


def load_sample(name: str):
    path = ROOT / "sample_data" / SAMPLES[name]
    return load(path.name, path.read_bytes())


@pytest.fixture(params=list(SAMPLES))
def any_sample(request):
    """Run the test once per domain: sales, education and sensors."""
    return load_sample(request.param)


@pytest.fixture
def sales():
    return load_sample("sales").df


@pytest.fixture
def education():
    return load_sample("education").df


@pytest.fixture
def sensors():
    return load_sample("sensors").df
