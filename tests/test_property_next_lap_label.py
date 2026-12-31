"""Property 1: Next-lap label and no future information in features.

Validates: Requirements 2.1, 2.2, 2.9
"""
import pandas as pd
from hypothesis import given, settings, strategies as st

from synthetic import raw_race_frames
from feature_runner import build_features_under_test

PAST_FEATURES = [
    "lap_time_seconds", "rolling_avg_lap_time", "lap_time_delta", "TyreLife",
    "tyre_age_squared", "compound_encoded", "laps_since_last_pit",
    "stint_number", "position_norm", "position_change", "is_front_runner",
]


@settings(max_examples=100, deadline=None)
@given(raw=raw_race_frames())
def test_label_equals_next_lap_pit_flag(raw):
    """**Validates: Requirements 2.1, 2.9**"""
    feats = build_features_under_test(raw)
    pit_by_lap = dict(zip(raw["LapNumber"], raw["is_pit_lap"]))
    last_lap = raw["LapNumber"].max()
    assert (feats["LapNumber"] < last_lap).all()
    for lap, label in zip(feats["LapNumber"], feats["pit_next_lap"]):
        assert label == pit_by_lap[lap + 1]


@settings(max_examples=100, deadline=None)
@given(raw=raw_race_frames(), data=st.data())
def test_features_of_row_n_ignore_later_laps(raw, data):
    """**Validates: Requirements 2.2**"""
    base = build_features_under_test(raw)
    laps = sorted(base["LapNumber"].unique())
    n = data.draw(st.sampled_from(laps))
    altered = raw.copy()
    later = altered["LapNumber"] > n
    k = int(later.sum())
    altered.loc[later, "LapTime"] = [
        str(pd.to_timedelta(s, unit="s"))
        for s in data.draw(st.lists(st.floats(60.0, 200.0, allow_nan=False),
                                    min_size=k, max_size=k))
    ]
    altered.loc[later, "Position"] = data.draw(
        st.lists(st.integers(1, 20).map(float), min_size=k, max_size=k))
    altered.loc[later, "TyreLife"] = data.draw(
        st.lists(st.integers(1, 50).map(float), min_size=k, max_size=k))
    altered.loc[later, "Compound"] = data.draw(
        st.lists(st.sampled_from(["SOFT", "MEDIUM", "HARD"]),
                 min_size=k, max_size=k))
    # Lap N+1's pit flag is the label of row N, so only flags after N+1 vary.
    beyond = altered["LapNumber"] > n + 1
    m = int(beyond.sum())
    if m:
        altered.loc[beyond, "is_pit_lap"] = data.draw(
            st.lists(st.integers(0, 1), min_size=m, max_size=m))
    changed = build_features_under_test(altered)
    a = base[base["LapNumber"] == n][PAST_FEATURES].reset_index(drop=True)
    b = changed[changed["LapNumber"] == n][PAST_FEATURES].reset_index(drop=True)
    assert len(a) == 1 and len(b) == 1
    pd.testing.assert_frame_equal(a, b)
