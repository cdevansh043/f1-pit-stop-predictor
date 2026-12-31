"""Preservation tests: past-only features keep their current definitions.

reference_features() is a copy of the feature code in the original main.py
(before the fix). It is the reference model for Property 6.

Validates: Requirements 3.3
"""
import pandas as pd

from synthetic import make_raw_laps
from feature_runner import build_features_under_test

KEYS = ["Year", "RaceName", "Driver", "LapNumber"]
PAST_ONLY = [
    "TyreLife", "tyre_age_squared", "compound_encoded", "laps_since_last_pit",
    "stint_number", "position_norm", "position_change", "is_front_runner",
]
GROUP = ["Year", "RaceName", "Driver"]


def reference_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Original definitions of the past-only features, from the unfixed main.py."""
    df = raw.dropna(subset=["LapTime", "TyreLife", "Compound", "Position"])
    df = df.sort_values(by=["Year", "RaceName", "Driver", "LapNumber"]).reset_index(drop=True)
    df["tyre_age_squared"] = df["TyreLife"] ** 2
    df["compound_encoded"] = df["Compound"].map(
        {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTERMEDIATE": 3, "WET": 4}
    )
    df["stint_number"] = df.groupby(GROUP)["is_pit_lap"].shift(fill_value=0)
    df["stint_number"] = df.groupby(GROUP)["stint_number"].cumsum() + 1
    df["laps_since_last_pit"] = df.groupby(GROUP + ["stint_number"]).cumcount() + 1
    df["position_norm"] = df["Position"] / 20.0
    df["position_change"] = df.groupby(GROUP)["Position"].diff().fillna(0)
    df["is_front_runner"] = (df["Position"] <= 5).astype(int)
    return df[KEYS + PAST_ONLY]


def _small_raw() -> pd.DataFrame:
    """Two races, two drivers, pits, varied positions and a missing Position row."""
    frames = []
    for year, race, drv, pits, pos in [
        (2023, "Bahrain", "VER", {4, 9}, 1.0),
        (2023, "Bahrain", "HAM", {6}, 7.0),
        (2024, "Monaco", "VER", {5}, 3.0),
    ]:
        secs = [90.0 + 0.3 * i for i in range(12)]
        df = make_raw_laps(secs, pits, year=year, race=race, driver=drv)
        df["Position"] = [pos + (i % 3) for i in range(len(df))]
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw.loc[2, "Position"] = float("nan")
    return raw


def test_reference_matches_main_py():
    raw = _small_raw()
    ref = reference_features(raw.copy())
    actual = build_features_under_test(raw.copy())
    # The fixed code drops rows without a following lap, so compare shared keys.
    merged = ref.merge(actual[KEYS + PAST_ONLY], on=KEYS, suffixes=("_ref", "_act"))
    assert len(merged) > 0
    for col in PAST_ONLY:
        pd.testing.assert_series_equal(
            merged[f"{col}_ref"].astype(float),
            merged[f"{col}_act"].astype(float),
            check_names=False,
            obj=col,
        )


# ---------------------------------------------------------------------------
# Property 6: Past-only features keep their definitions
# ---------------------------------------------------------------------------
from hypothesis import given, settings, HealthCheck  # noqa: E402
from synthetic import raw_race_frames  # noqa: E402


@settings(max_examples=100, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
@given(raw=raw_race_frames())
def test_property_6_past_only_features_keep_definitions(raw):
    """**Validates: Requirements 3.3**"""
    ref = reference_features(raw.copy())
    actual = build_features_under_test(raw.copy())
    merged = ref.merge(actual[KEYS + PAST_ONLY], on=KEYS, suffixes=("_ref", "_act"))
    # Rows shared between reference and project output must be non-empty
    # and every past-only feature must be identical on them.
    assert len(merged) > 0
    for col in PAST_ONLY:
        pd.testing.assert_series_equal(
            merged[f"{col}_ref"].astype(float),
            merged[f"{col}_act"].astype(float),
            check_names=False,
            obj=col,
        )
# ---------------------------------------------------------------------------
# Example tests: model set, hyperparameters and data collection list
# (Requirements 3.1, 3.2). Source files are parsed with ast, not imported,
# because importing them runs the pipeline / network collection.
# ---------------------------------------------------------------------------
import ast  # noqa: E402
from pathlib import Path  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent


def _tree(name: str) -> ast.Module:
    return ast.parse((_ROOT / name).read_text())


def _assigned_value(tree: ast.Module, name: str) -> ast.expr:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return node.value
    raise AssertionError(f"{name} not found")


def test_train_model_dictionary_unchanged():
    """**Validates: Requirements 3.2**"""
    d = _assigned_value(_tree("train.py"), "models")
    assert isinstance(d, ast.Dict)
    found = {}
    for k, v in zip(d.keys, d.values):
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in v.keywords}
        found[ast.literal_eval(k)] = (v.func.id, kwargs)
    assert found == {
        "Logistic Regression": (
            "LogisticRegression", {"max_iter": 1000, "random_state": 42}),
        "Random Forest": (
            "RandomForestClassifier",
            {"n_estimators": 100, "random_state": 42, "n_jobs": -1}),
        "XGBoost": (
            "XGBClassifier",
            {"n_estimators": 100, "random_state": 42, "eval_metric": "logloss"}),
    }


def test_main_data_collection_unchanged():
    """**Validates: Requirements 3.1**"""
    tree = _tree("main.py")
    races = ast.literal_eval(_assigned_value(tree, "races_to_collect"))
    assert len(races) == 46
    assert [r for r in races if r[0] == 2023] == [
        (2023, n) for n in [
            "Bahrain", "Saudi Arabia", "Australia", "Azerbaijan", "Miami",
            "Monaco", "Spain", "Canada", "Austria", "Great Britain", "Hungary",
            "Belgium", "Netherlands", "Italy", "Singapore", "Japan", "Qatar",
            "United States", "Mexico", "Brazil", "Las Vegas", "Abu Dhabi"]
    ]
    assert [r for r in races if r[0] == 2024] == [
        (2024, n) for n in [
            "Bahrain", "Saudi Arabia", "Australia", "Japan", "China", "Miami",
            "Emilia Romagna", "Monaco", "Canada", "Spain", "Austria",
            "Great Britain", "Hungary", "Belgium", "Netherlands", "Italy",
            "Azerbaijan", "Singapore", "United States", "Mexico", "Brazil",
            "Las Vegas", "Qatar", "Abu Dhabi"]
    ]
    cols = ast.literal_eval(_assigned_value(tree, "cols"))
    assert cols == ["Driver", "LapNumber", "LapTime", "Compound", "TyreLife",
                    "PitInTime", "PitOutTime", "Position", "Team"]
