"""Render the README metrics block from metrics.json.

Replaces the text between <!-- METRICS:START --> and <!-- METRICS:END --> in
README.md. Every number in the block comes from metrics.json.
"""
import json
import sys
from pathlib import Path

START = '<!-- METRICS:START -->'
END = '<!-- METRICS:END -->'


def render_block(metrics):
    """Return the markdown for the metrics block (without the markers)."""
    lines = [
        f"Trained on {metrics['n_train']:,} laps from 2023. "
        f"Tested on {metrics['n_test']:,} laps from 2024. "
        f"Pit-class prevalence in the test set is {metrics['prevalence_test']:.4f}, "
        f"which is also the PR-AUC of a model with no skill.",
        '',
        '| Model | PR-AUC | Precision | Recall | F1 |',
        '|---|---|---|---|---|',
    ]
    rows = list(metrics['models'].items())
    base = metrics['baseline']
    rows.append((f"Tyre-age baseline (TyreLife >= {base['threshold']})", base))
    for name, m in rows:
        lines.append(
            f"| {name} | {m['pr_auc']:.4f} | {m['precision']:.4f} | "
            f"{m['recall']:.4f} | {m['f1']:.4f} |"
        )
    lines += [
        '',
        'Confusion counts on the 2024 test set:',
        '',
        '| Model | TN | FP | FN | TP | Total |',
        '|---|---|---|---|---|---|',
    ]
    for name, m in rows:
        c = m['confusion']
        total = c['tn'] + c['fp'] + c['fn'] + c['tp']
        lines.append(
            f"| {name} | {c['tn']:,} | {c['fp']:,} | {c['fn']:,} | {c['tp']:,} | {total:,} |"
        )
    return '\n'.join(lines)


def update_text(text, metrics):
    """Return text with the block replaced, or None if the markers are missing."""
    s = text.find(START)
    e = text.find(END)
    if s == -1 or e == -1 or e < s:
        return None
    return text[:s + len(START)] + '\n' + render_block(metrics) + '\n' + text[e:]


def main(readme_path='README.md', metrics_path='metrics.json'):
    base_dir = Path(__file__).resolve().parent
    readme = Path(readme_path)
    metrics_file = Path(metrics_path)
    if not readme.is_absolute():
        readme = base_dir / readme
    if not metrics_file.is_absolute():
        metrics_file = base_dir / metrics_file
    if not metrics_file.exists():
        print(f"{metrics_file.name} not found. Run train.py first.")
        return 1
    with open(metrics_file) as f:
        metrics = json.load(f)
    text = readme.read_text(encoding='utf-8')
    new_text = update_text(text, metrics)
    if new_text is None:
        print(f"README markers {START} and {END} not found. Nothing written.")
        return 1
    readme.write_text(new_text, encoding='utf-8')
    print(f"Updated metrics block in {readme.name}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
