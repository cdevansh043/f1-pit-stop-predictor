import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from synthetic import make_pit_fixture  # noqa: E402


@pytest.fixture
def pit_laps_raw():
    """One driver, one race, slow in-lap (lap 5) and slow out-lap (lap 6)."""
    return make_pit_fixture()
