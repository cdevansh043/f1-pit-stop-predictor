"""Run the project's feature code on a raw frame.

main.py exposes build_features(raw_df). Importing it does not run data
collection or write files, because the script code is under a __main__ guard.
"""
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "main.py"


def build_features_under_test(raw: pd.DataFrame) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("main_fixed", MAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_features(raw.copy())
