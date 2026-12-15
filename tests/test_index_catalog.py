"""Small panels for the index catalogue's inference and scoring boundaries."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")
from analysis.index_grid import (  # noqa: E402
    HISTORY,
    TICKS,
    bins,
    lag,
    mean,
    moments,
    pair,
    peers,
    positions,
    quantiles,
    rank,
    state,
    window,
)
from analysis.index_learned import beta, fit_proxy  # noqa: E402
from analysis.index_metrics import resampling  # noqa: E402
from analysis.index_screen import center  # noqa: E402


def test_weighted_quantiles_midranks_and_missing_mass() -> None:
    x = np.array([[4.0, 1.0, 4.0, np.nan], [8.0, 8.0, 8.0, 8.0], [np.nan] * 4])
    w = np.array([[0.1, 0.2, 0.3, 0.4]])
    np.testing.assert_allclose(mean(x, w).ravel(), [3.0, 8.0, np.nan])
    np.testing.assert_allclose(rank(x, w)[0], [2 / 3, 1 / 6, 2 / 3, np.nan])
    np.testing.assert_allclose(rank(x, w)[1], 0.5)
    assert np.isnan(rank(x, w)[2]).all()
    low, high = quantiles(x, w, 1 / 3, 0.5)
    np.testing.assert_allclose(low.ravel(), [1.0, 8.0, np.nan])
    np.testing.assert_allclose(high.ravel(), [4.0, 8.0, np.nan])
    np.testing.assert_allclose(peers(x, w)[0], [2.8, 4.0, 2.0, 3.0])
    assert np.isnan(peers(np.array([[1.0, np.nan]]), w[:, :2])[0, 0])


def test_clock_and_history_are_causal() -> None:
    x = np.arange(TICKS * 2, dtype=float)[:, None]
    x[4] = np.nan
    assert np.isnan(lag(x)[5, 0]) and np.isnan(lag(x)[TICKS, 0])
    assert lag(x, 6)[TICKS + 6, 0] == TICKS
    sums = window(x, 3)[:, 0]
    assert np.isnan(sums[4:7]).all() and np.isnan(sums[TICKS : TICKS + 2]).all()
    assert sums[7] == 18.0
    vx, vy, cov = moments(x, 2 * x, 3)
    np.testing.assert_allclose([vx[3, 0], vy[3, 0], cov[3, 0]], [2 / 3, 8 / 3, 4 / 3])
    sample = pl.DataFrame(dict(date_id=[210, 330], stock_id=[7, 8], seconds_in_bucket=[20, 10]))
    assert positions(sample, 330).tolist() == [407, (HISTORY + 1) * 200 + 8]
    with pytest.raises(ValueError):
        positions(pl.concat([sample, sample]), 330)
    with pytest.raises(ValueError):
        positions(sample.with_columns(pl.lit(11).alias("seconds_in_bucket")), 330)


def test_no_validation_drift_in_labels_or_betas() -> None:
    x = np.arange(HISTORY + 100, dtype=float)[:, None]
    y = 3 * x + 7
    codes = bins(y)
    y[HISTORY:] = 1e15
    np.testing.assert_array_equal(codes[:HISTORY], bins(y)[:HISTORY])
    np.testing.assert_allclose(beta(y, x), 3.0)
    cuts = state(np.array([np.nan, -1.0, 0.0, 1.0, 2.0]), -1.0, 1.0)
    np.testing.assert_array_equal(cuts, [0.0, 1.0, 2.0, 2.0, 3.0])
    assert pair(cuts, cuts)[0] == 0.0


def test_alternate_weights_require_rank_and_support() -> None:
    x = np.random.default_rng(123).normal(size=(400, 4))
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert fit_proxy(x[:120], x[:120] @ w) is None
    assert fit_proxy(np.ones_like(x), x @ w) is None
    np.testing.assert_allclose(fit_proxy(x, x @ w + 0.004), w, atol=1e-12)


def test_adjustment_handles_each_snapshot_and_resampling_keeps_dates_grouped() -> None:
    weights = np.arange(1, 201, dtype=float)
    weights /= weights.sum()
    pred = np.arange(400, dtype=float)
    corrected = center(pred, np.tile(weights, 2)).reshape(2, 200)
    np.testing.assert_allclose(corrected @ weights, 0.0, atol=1e-12)
    np.testing.assert_allclose(corrected[0], corrected[1])
    draws = resampling()
    assert draws.shape == (1999, 120)
    np.testing.assert_array_equal(draws.reshape(-1, 4, 30).sum(axis=2), np.full((1999, 4), 30.0))
