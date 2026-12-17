"""Tests for temporal isolation, training volume and online parity in the scaling study."""

from types import SimpleNamespace

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")

from analysis.scale_data import FINAL, balance, cohort, positions  # noqa: E402
from analysis.scale_features import CONTEXT  # noqa: E402
from analysis.scale_normalize import context, encoded  # noqa: E402
from analysis.submission_package import SCALE_FILES, sources  # noqa: E402


def test_nested_sizes_have_no_implicit_limit_or_future_rows():
    dates = np.repeat(np.arange(FINAL), 6000)
    y = np.ones(len(dates))
    y[135] = np.nan
    small = cohort(dates, y, 420, "250k")
    large = cohort(dates, y, 420, "2m")
    assert len(large) == 2000000 and len(small) == 250000
    assert np.isin(small, large).all()
    assert dates[small].max() < 420 and dates[large].max() < 420
    subset = cohort(dates, y, 420, "120d")
    assert dates[subset].min() == 300 and dates[subset].max() == 419
    assert len(subset) == 120 * 6000
    all_rows = cohort(dates, y, FINAL, "all")
    np.testing.assert_array_equal(all_rows, np.flatnonzero(np.isfinite(y)))


def test_weights_and_clock_ids():
    s = np.array([0, 1, 1, 1])
    w = balance(s, np.zeros(4, dtype=int))
    assert np.isclose(w.mean(), 1) and w[0] > w[1]
    f = pl.DataFrame({"date_id": [0, 0, 1], "stock_id": [5, 5, 5], "seconds_in_bucket": [0, 30, 0]})
    np.testing.assert_array_equal(positions(f), [5, 605, 11005])


def test_unseen_values_cannot_change_normalization():
    pytest.importorskip("torch")
    from analysis.scale_tcn import fit_norm

    rng = np.random.default_rng(7)
    names = [*CONTEXT, "bid_size", "ask_size", "signed_imbalance", "matched_size", "imbalance_size"]
    x = rng.normal(size=(65, len(names)))
    x[2, 0] = np.nan
    p = SimpleNamespace(cols=names, x=x)
    a = fit_norm(p, np.arange(55))
    x[55:] = 1e6
    b = fit_norm(p, np.arange(55))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    z = encoded(x, b)
    assert z[2, 0] == 0 and z[2, -1] == 1 and np.isfinite(z).all()
    assert context(x[:, :7], a).shape == (65, 15)


def test_scaled_bundle_has_no_dependency_on_previous_model_or_training_code():
    files = sources("analysis.scale_predict")
    assert "analysis/scale_predict.py" in files
    assert "analysis/submission_predict.py" not in files
    assert "analysis/scale_train.py" not in files
    assert len(SCALE_FILES) == 5
    assert set(f.split(".")[-1] for f in SCALE_FILES) == {"cbm", "npz", "pt"}
