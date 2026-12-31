"""Bug exploration test: target leakage through same-lap features.

Expected to FAIL on unfixed code (confirms the bug) and PASS after the fix.

Unfixed: the label of row N is the pit-in flag of lap N, and lap_time_seconds
and lap_time_delta of row N describe that same slow in-lap, so they separate
the label with no lag.
Fixed: the label of row N is the pit-in flag of lap N+1, and no feature of
row N depends on lap N+1 or later.

Validates: Requirements 1.1, 1.2, 2.1, 2.2
"""
import pandas as pd
from synthetic import IN_LAP_NUMBER, make_pit_fixture, make_raw_laps, N_LAPS, BASE_LAP
from feature_runner import build_features_under_test

LEAK_COLS = ["lap_time_seconds", "lap_time_delta"]
PAST_FEATURES = [
    "lap_time_seconds", "rolling_avg_lap_time", "lap_time_delta", "TyreLife",
    "tyre_age_squared", "compound_encoded", "laps_since_last_pit",
    "stint_number", "position_norm", "position_change", "is_front_runner",
]


def _label_col(df):
    return "pit_next_lap" if "pit_next_lap" in df.columns else "is_pit_lap"


def test_label_is_next_lap_pit_flag(pit_laps_raw):
    feats = build_features_under_test(pit_laps_raw)
    pos = feats[feats[_label_col(feats)] == 1]
    assert pos["LapNumber"].tolist() == [IN_LAP_NUMBER - 1], (
        "label=1 should sit on the lap before the in-lap, got laps "
        f"{pos['LapNumber'].tolist()}"
    )


def test_same_row_features_do_not_separate_label(pit_laps_raw):
    feats = build_features_under_test(pit_laps_raw)
    lab = _label_col(feats)
    pos, neg = feats[feats[lab] == 1], feats[feats[lab] == 0]
    for col in LEAK_COLS:
        assert not (pos[col].min() > neg[col].max()), (
            f"{col} of the label=1 row ({pos[col].min():.2f}) exceeds every "
            f"label=0 row (max {neg[col].max():.2f}): row N separates its label"
        )


def test_features_of_row_n_ignore_later_laps(pit_laps_raw):
    base = build_features_under_test(pit_laps_raw)
    n = IN_LAP_NUMBER - 1
    altered = pit_laps_raw.copy()
    later = altered["LapNumber"] > n
    altered.loc[later, "LapTime"] = make_raw_laps([200.0] * N_LAPS, set())["LapTime"].iloc[0]
    altered.loc[later, "Position"] = 17.0
    changed = build_features_under_test(altered)
    a = base[base["LapNumber"] == n][PAST_FEATURES].reset_index(drop=True)
    b = changed[changed["LapNumber"] == n][PAST_FEATURES].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
