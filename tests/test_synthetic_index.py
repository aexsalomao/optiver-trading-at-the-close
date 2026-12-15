"""Identification, temporal alignment and inference boundaries for the index study."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")
from analysis.index_lag import lag_state  # noqa: E402
from analysis.index_report import centered_predictions  # noqa: E402
from analysis.synthetic_index import (  # noqa: E402
    REV,
    TIME,
    fit_index,
    full_panel,
    market_features,
    observed_returns,
)


def test_exact_horizon_and_stock_day_boundaries() -> None:
    raw = pl.DataFrame(
        {
            "date_id": [1, 1, 1, 2, 1],
            "stock_id": [0, 0, 0, 0, 1],
            TIME: [0, 10, 60, 70, 70],
            "wap": [1.0, 1.1, 1.001, 1.2, 1.3],
            "target": [7.0] * 5,
        }
    )
    observed = observed_returns(raw.reverse())
    assert observed.height == 1
    assert observed["r"][0] == pytest.approx(10)
    assert observed["implied"][0] == pytest.approx(3)
    with pytest.raises(ValueError, match="Duplicate"):
        observed_returns(pl.concat([raw, raw.head(1)]))


def test_regression_frozen_at_cutoff_and_numeric_stock_order() -> None:
    x = np.random.default_rng(42).normal(size=(30, 3))
    stocks = np.array([0.1, 0.3, 0.6])
    y = x @ stocks + 0.005
    y[20:] = 1000
    panel = pl.DataFrame(
        {
            "date_id": np.repeat(np.arange(30), 3),
            "stock_id": np.tile(np.arange(3), 30),
            TIME: np.zeros(90, dtype=int),
            "r": x.ravel(),
            "implied": np.repeat(y, 3),
        }
    ).reverse()
    result = fit_index(full_panel(panel, 3), 20, 3)
    np.testing.assert_allclose(result.weights["index_weight"], stocks, atol=1e-12)
    assert result.intercept == pytest.approx(0.005)
    assert result.n == 20
    with pytest.raises(ValueError, match="identified"):
        fit_index(panel.with_columns(pl.lit(3.0).alias("r")), 20, 3)


def test_live_context_uses_visible_mass_and_stays_in_one_batch() -> None:
    weights = pl.DataFrame({"stock_id": [0, 1, 2], "index_weight": [0.25, 0.25, 0.50]})
    batch = pl.DataFrame(
        {
            "stock_id": [0, 1, 2, 0],
            "date_id": [0, 0, 0, 0],
            TIME: [60, 60, 60, 70],
            "book_pressure": [0.3, None, -0.3, 0.99],
            "reference_gap": [1.0, 1.0, 1.0, 10.0],
            REV: [0.1, 0.2, 0.3, 0.4],
            "wap_return_60s": [10000 * np.log(1.001), 0.0, 0.0, 0.0],
            "target": [None, 0.0, 0.0, 1.0],
        }
    )
    result = market_features(batch, weights, minimum=2)
    assert result["index_mean_book_pressure"][0] == pytest.approx(-0.1)
    assert result["index_rel_book_pressure"][0] == pytest.approx(0.4)
    assert result["index_rel_book_pressure"][1] is None
    assert result["index_mean_book_pressure"][3] is None
    assert result["index_rel_trailing_60"][0] == pytest.approx(7.5)
    assert result.head(3).equals(market_features(batch.head(3).drop("target"), weights, minimum=2))


def test_centering_does_not_use_targets_or_other_snapshots() -> None:
    frame = pl.DataFrame(
        {
            "date_id": [1, 1, 2, 2],
            TIME: [50] * 4,
            "index_weight": [0.2, 0.8] * 2,
            **{s: [2.0, 1.0, 4.0, 9.0] for s in ("baseline", "index", "equal")},
        }
    )
    centered = centered_predictions(frame)
    np.testing.assert_allclose(centered["baseline_weighted_1"][:2], [0.8, -0.2])
    for key in ("baseline_weighted_1", "baseline_orthogonal"):
        x = centered[key].to_numpy().reshape(-1, 2)
        np.testing.assert_allclose(x @ np.array([0.2, 0.8]), 0, atol=1e-12)
    with pytest.raises(ValueError, match="coverage"):
        centered_predictions(frame.head(3))


def test_lag_buckets_distinguish_missing_history_zero_and_threshold_ties() -> None:
    data = pl.DataFrame({"x": [None, np.nan, np.inf, -3.0, -2.0, 0.0, 2.0, 3.0]})
    result = data.select(lag_state(pl.col("x"), -2.0, 2.0).alias("code"))
    assert result["code"].to_list() == [0, 0, 0, 1, 1, 2, 2, 3]
