"""Smoke and example tests for pipeline outputs.

Validates: Requirements 2.7, 2.8, 2.10, 3.4
"""
import re
from pathlib import Path

import joblib
import pytest

from preprocessing import FEATURES

ROOT = Path(__file__).resolve().parent.parent
FIGURES = [
    "fig1_model_comparison.png",
    "fig2_feature_importance.png",
    "fig3_lap_timeline.png",
    "fig4_probability_distributions.png",
]


def test_features_have_no_encoded_ids_or_race_progress():
    assert len(FEATURES) == 12
    assert "race_progress" not in FEATURES
    for banned in ("driver_encoded", "team_encoded", "racename_encoded"):
        assert banned not in FEATURES
    # compound_encoded is an ordinal tyre compound, not an arbitrary ID
    assert [f for f in FEATURES if f.endswith("_encoded")] == ["compound_encoded"]


@pytest.mark.parametrize("name", FIGURES)
def test_figure_files_exist(name):
    path = ROOT / name
    assert path.is_file() and path.stat().st_size > 0


def test_fig3_uses_a_2024_race():
    pkl = ROOT / "processed_data.pkl"
    if not pkl.exists():
        pytest.skip("processed_data.pkl not generated")
    test_meta = joblib.load(pkl)["test_meta"]
    assert set(test_meta["Year"].unique()) == {2024}
    # visualize.py picks the race and driver from the first test_meta row
    src = (ROOT / "visualize.py").read_text()
    assert "first = test_meta.iloc[0]" in src
    assert re.search(r"test_meta\['Year'\]\s*==\s*2024", src)


def test_readme_has_what_i_got_wrong_heading():
    readme = (ROOT / "README.md").read_text()
    assert re.search(r"^#+\s.*What I got wrong", readme, re.MULTILINE)
