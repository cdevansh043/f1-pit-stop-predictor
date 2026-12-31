"""Property 2: Year-based split.
Validates: Requirements 2.3
"""
import pandas as pd
from hypothesis import given, settings, strategies as st

from preprocessing import split_by_year


@st.composite
def lap_frames(draw):
    n = draw(st.integers(min_value=2, max_value=60))
    years = draw(st.lists(st.sampled_from([2023, 2024]), min_size=n, max_size=n))
    # guarantee both years present so split_by_year does not raise
    years[0], years[1] = 2023, 2024
    return pd.DataFrame({
        "row_id": range(n),
        "Year": years,
        "TyreLife": draw(st.lists(st.integers(1, 40), min_size=n, max_size=n)),
    })


@settings(max_examples=100, deadline=None)
@given(df=lap_frames())
def test_year_split_partitions_rows(df):
    """**Validates: Requirements 2.3**"""
    train, test = split_by_year(df)
    assert (train["Year"] == 2023).all()
    assert (test["Year"] == 2024).all()
    assert set(train["row_id"]).isdisjoint(set(test["row_id"]))
    assert set(train["row_id"]) | set(test["row_id"]) == set(df["row_id"])
    assert len(train) + len(test) == len(df)
