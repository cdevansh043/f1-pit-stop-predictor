import json
import re

import update_readme

METRICS = {
    "n_train": 1000, "n_test": 500, "prevalence_test": 0.04,
    "models": {
        "XGBoost": {"pr_auc": 0.31, "precision": 0.2, "recall": 0.5, "f1": 0.29,
                    "confusion": {"tn": 470, "fp": 10, "fn": 10, "tp": 10}},
    },
    "baseline": {"threshold": 20, "pr_auc": 0.1, "precision": 0.1, "recall": 0.4,
                 "f1": 0.16, "confusion": {"tn": 460, "fp": 20, "fn": 10, "tp": 10}},
}


def test_block_replaced_and_numbers_come_from_metrics():
    text = "a\n<!-- METRICS:START -->\nold 0.994\n<!-- METRICS:END -->\nb"
    out = update_readme.update_text(text, METRICS)
    assert "0.994" not in out and out.startswith("a\n") and out.endswith("\nb")
    assert "0.3100" in out and "TyreLife >= 20" in out
    assert "| 500 |" in out


def test_missing_markers_returns_none():
    assert update_readme.update_text("no markers", METRICS) is None


def test_main_requires_metrics_and_markers(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text("no markers")
    assert update_readme.main(str(readme), str(tmp_path / "metrics.json")) == 1
    (tmp_path / "metrics.json").write_text(json.dumps(METRICS))
    assert update_readme.main(str(readme), str(tmp_path / "metrics.json")) == 1
    assert readme.read_text() == "no markers"
    readme.write_text("<!-- METRICS:START -->\n<!-- METRICS:END -->")
    assert update_readme.main(str(readme), str(tmp_path / "metrics.json")) == 0
    assert re.search(r"XGBoost \| 0\.3100", readme.read_text())
