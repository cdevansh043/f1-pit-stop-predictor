import pandas as pd
from hypothesis import given, settings

from synthetic import (IN_LAP_NUMBER, OUT_LAP_NUMBER, RAW_COLUMNS,
                       raw_race_frames)


def test_fixture_shape_and_laps(pit_laps_raw):
    df = pit_laps_raw
    assert list(df.columns) == RAW_COLUMNS
    assert df[["Driver", "RaceName", "Year"]].drop_duplicates().shape[0] == 1
    assert df.loc[df.is_pit_lap == 1, "LapNumber"].tolist() == [IN_LAP_NUMBER]
    secs = pd.to_timedelta(df["LapTime"]).dt.total_seconds()
    normal = secs[~df.LapNumber.isin([IN_LAP_NUMBER, OUT_LAP_NUMBER])]
    assert secs[df.LapNumber == IN_LAP_NUMBER].iloc[0] > normal.max()
    assert secs[df.LapNumber == OUT_LAP_NUMBER].iloc[0] > normal.max()
    # Out-lap starts a fresh tyre.
    assert df.loc[df.LapNumber == OUT_LAP_NUMBER, "TyreLife"].iloc[0] == 1


@settings(max_examples=100)
@given(raw_race_frames())
def test_generated_frames_are_consecutive_single_driver(df):
    assert df["LapNumber"].diff().dropna().eq(1).all()
    assert df[["Driver", "RaceName", "Year"]].drop_duplicates().shape[0] == 1
    assert (df["TyreLife"] >= 1).all()
