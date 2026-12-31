"""Synthetic raw-lap data for tests. No network access needed.

Columns match the raw frame read from f1_pit_stop_data.csv:
Driver, LapNumber, LapTime, Compound, TyreLife, Position, Team,
is_pit_lap, Year, RaceName.
LapTime is a timedelta string, as stored in the CSV.
"""
import pandas as pd
from hypothesis import strategies as st

RAW_COLUMNS = [
    "Driver", "LapNumber", "LapTime", "Compound", "TyreLife",
    "Position", "Team", "is_pit_lap", "Year", "RaceName",
]

BASE_LAP = 90.0   # seconds, normal lap
IN_LAP = 105.0    # slow lap entering the pits
OUT_LAP = 108.0   # slow lap leaving the pits

# Fixture layout: 10 laps, in-lap on lap 5, out-lap on lap 6.
IN_LAP_NUMBER = 5
OUT_LAP_NUMBER = 6
N_LAPS = 10


def _fmt(seconds: float) -> str:
    """Format seconds like the CSV: '0 days 00:01:30.000000'."""
    return str(pd.to_timedelta(seconds, unit="s"))


def make_raw_laps(lap_seconds, pit_in_laps, year=2023, race="Bahrain",
                  driver="VER", team="Red Bull"):
    """Build a raw frame for one driver in one race.

    lap_seconds: lap time per lap, lap 1 first.
    pit_in_laps: lap numbers that are in-laps (is_pit_lap = 1). The next lap
        starts a new stint with TyreLife 1 and the next compound.
    """
    compounds = ["SOFT", "MEDIUM", "HARD"]
    rows, tyre, stint = [], 1, 0
    for i, secs in enumerate(lap_seconds):
        lap = i + 1
        rows.append({
            "Driver": driver,
            "LapNumber": float(lap),
            "LapTime": _fmt(secs),
            "Compound": compounds[min(stint, 2)],
            "TyreLife": float(tyre),
            "Position": 3.0,
            "Team": team,
            "is_pit_lap": int(lap in pit_in_laps),
            "Year": year,
            "RaceName": race,
        })
        if lap in pit_in_laps:
            tyre, stint = 1, stint + 1
        else:
            tyre += 1
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def make_pit_fixture():
    """One driver, one race, slow in-lap (lap 5) and slow out-lap (lap 6)."""
    secs = [BASE_LAP] * N_LAPS
    secs[IN_LAP_NUMBER - 1] = IN_LAP
    secs[OUT_LAP_NUMBER - 1] = OUT_LAP
    return make_raw_laps(secs, pit_in_laps={IN_LAP_NUMBER})


@st.composite
def raw_race_frames(draw, min_laps=6, max_laps=40):
    """Hypothesis strategy: one driver, one race, random pace and pit laps."""
    n = draw(st.integers(min_laps, max_laps))
    secs = draw(st.lists(st.floats(80.0, 130.0, allow_nan=False),
                         min_size=n, max_size=n))
    pits = draw(st.sets(st.integers(2, n - 1), max_size=3))
    # Pit laps must not be adjacent so each stint has at least one lap.
    pits = {p for p in pits if p - 1 not in pits}
    return make_raw_laps(secs, pit_in_laps=pits,
                         year=draw(st.sampled_from([2023, 2024])))
