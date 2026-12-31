"""Property 4: Confusion matrix total equals test size.

**Validates: Requirements 2.6**
"""
import pytest
from hypothesis import given, strategies as st

from train import confusion_counts

pairs = st.lists(
    st.tuples(st.integers(0, 1), st.integers(0, 1)), min_size=1, max_size=500
)


@given(pairs)
def test_confusion_total_equals_length(pairs):
    y_true = [p[0] for p in pairs]
    y_pred = [p[1] for p in pairs]
    counts = confusion_counts(y_true, y_pred, len(pairs))
    assert sum(counts.values()) == len(pairs)
    assert counts['tp'] + counts['fn'] == sum(y_true)
    assert counts['tp'] + counts['fp'] == sum(y_pred)


@given(pairs, st.integers(1, 5))
def test_confusion_raises_when_total_differs(pairs, extra):
    y_true = [p[0] for p in pairs]
    y_pred = [p[1] for p in pairs]
    with pytest.raises(AssertionError):
        confusion_counts(y_true, y_pred, len(pairs) + extra)
