import numpy as np
from hypothesis import given, settings, strategies as st

from preprocessing import fit_and_resample


@st.composite
def _data(draw):
    n_feat = draw(st.integers(2, 4))
    n_min = draw(st.integers(6, 12))
    n_maj = draw(st.integers(n_min + 1, 30))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    X_train = rng.normal(size=(n_min + n_maj, n_feat)) * 5 + 3
    y_train = np.array([1] * n_min + [0] * n_maj)
    rng.shuffle(y_train)
    n_test = draw(st.integers(1, 20))
    test_a = rng.normal(size=(n_test, n_feat))
    test_b = rng.normal(size=(n_test, n_feat)) * 100 - 50
    return X_train, y_train, test_a, test_b


# Feature: fix-pit-stop-target-leakage, Property 3: Fitting uses training rows only
@settings(max_examples=100, deadline=None)
@given(_data())
def test_fit_uses_training_rows_only(data):
    """**Validates: Requirements 2.4**"""
    X_train, y_train, test_a, test_b = data
    sc_a, Xb_a, yb_a, ts_a = fit_and_resample(X_train, y_train, test_a)
    sc_b, Xb_b, yb_b, ts_b = fit_and_resample(X_train, y_train, test_b)

    np.testing.assert_array_equal(sc_a.mean_, sc_b.mean_)
    np.testing.assert_array_equal(sc_a.scale_, sc_b.scale_)
    np.testing.assert_array_equal(Xb_a, Xb_b)
    np.testing.assert_array_equal(yb_a, yb_b)
    # test rows are transformed with training parameters
    np.testing.assert_allclose(ts_a, (test_a - sc_a.mean_) / sc_a.scale_)
