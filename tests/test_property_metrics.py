"""Property 5: Reported metrics match recomputation, baseline threshold uses training rows only.
**Validates: Requirements 2.5**
"""
import numpy as np
from hypothesis import given, settings, strategies as st
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from train import choose_baseline_threshold, compute_metrics, evaluate_baseline

labelled = st.lists(
    st.tuples(st.integers(0, 1), st.floats(0, 1, allow_nan=False), st.integers(0, 1)),
    min_size=1, max_size=300,
).filter(lambda rows: any(r[0] == 1 for r in rows))

# (tyre_life, label) rows with at least one positive
tyre_rows = st.lists(
    st.tuples(st.integers(1, 60), st.integers(0, 1)), min_size=1, max_size=200
).filter(lambda rows: any(r[1] == 1 for r in rows))


@settings(max_examples=100, deadline=None)
@given(labelled)
def test_metrics_match_sklearn_recomputation(rows):
    y_true = np.array([r[0] for r in rows])
    y_score = np.array([r[1] for r in rows])
    y_pred = np.array([r[2] for r in rows])
    m = compute_metrics(y_true, y_score, y_pred)
    assert m['pr_auc'] == float(average_precision_score(y_true, y_score))
    assert m['precision'] == float(precision_score(y_true, y_pred, zero_division=0))
    assert m['recall'] == float(recall_score(y_true, y_pred, zero_division=0))
    assert m['f1'] == float(f1_score(y_true, y_pred, zero_division=0))


@settings(max_examples=100, deadline=None)
@given(tyre_rows, tyre_rows, st.data())
def test_baseline_threshold_ignores_test_labels(train_rows, test_rows, data):
    tr_life = [r[0] for r in train_rows]
    tr_y = [r[1] for r in train_rows]
    te_life = [r[0] for r in test_rows]
    te_y = [r[1] for r in test_rows]
    alt_y = data.draw(st.lists(st.integers(0, 1), min_size=len(te_y), max_size=len(te_y)))
    t_train = choose_baseline_threshold(tr_life, tr_y)
    out1, _, _ = evaluate_baseline(tr_life, tr_y, te_life, te_y)
    out2, _, _ = evaluate_baseline(tr_life, tr_y, te_life, alt_y)
    assert out1['threshold'] == out2['threshold'] == t_train
    assert t_train in set(float(v) for v in tr_life)
