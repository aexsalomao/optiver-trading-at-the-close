"""Timing, edge cases and leakage guards for the optional EDA study."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
from analysis.auction_states import (  # noqa: E402
    JOINT,
    REV,
    SIDE,
    TIME,
    bin_edges,
    interval,
    pair,
    partitions,
    sequences,
    signed,
    touch,
)


def test_runs_reset_at_changes_gaps_days_and_stocks() -> None:
    rows = pl.DataFrame(
        {
            "stock_id": [1, 1, 1, 1, 1, 1, 2],
            "date_id": [3, 3, 3, 3, 3, 4, 3],
            TIME: [0, 10, 20, 40, 50, 0, 0],
            SIDE: [1, 1, -1, -1, -1, -1, -1],
            REV: [None, -0.3, -0.1, None, 0.0, None, None],
        }
    )
    out = sequences(rows.reverse())
    assert out["run"].to_list() == [1, 2, 1, 1, 2, 1, 1]
    assert out["flow_run"].to_list() == [0, 1, 2, 0, 1, 0, 0]
    assert sequences(rows.head(3)).equals(out.head(3))


def test_tied_cuts_missing_and_extreme_values() -> None:
    assert bin_edges(pl.Series([2.0, 2.0, None, 2.0]), 5) == [2.0]
    assert bin_edges(pl.Series([], dtype=pl.Float64), 5) == []
    x = pl.col("value")
    data = pl.DataFrame({"value": [None, -5.0, -1.0, 0.0, 1.0, 5.0]})
    assert data.select(signed(x, 1)).to_series().to_list() == [None, 0, 1, 1, 1, 2]
    assert data.select(interval(x, [-1, 1])).to_series().to_list() == [None, 0, 0, 1, 1, 2]
    assert data.select(pair(signed(x), signed(x))).to_series().to_list() == [None, 0, 0, 4, 8, 8]


def test_exact_quote_edges_are_distinct_from_missing_and_inside() -> None:
    data = pl.DataFrame(
        {"bid_price": [1.0] * 6, "ask_price": [1.2] * 6, "price": [0.9, 1.0, 1.1, 1.2, 1.3, None]}
    )
    assert data.select(touch("price")).to_series().to_list() == [0, 1, 2, 3, 4, None]


def test_validation_labels_and_future_rows_cannot_change_fitted_partitions() -> None:
    rng = np.random.default_rng(1053)
    n = 11_000
    frame = pl.DataFrame({key: rng.normal(size=n + 2) for key in (*JOINT, "target")})
    before = partitions(frame, n)
    altered = frame.with_columns(
        pl.when(pl.int_range(pl.len()) >= n).then(100).otherwise(pl.col("target")).alias("target")
    )
    altered = pl.concat(
        [
            altered.head(n + 1),
            altered.tail(1).with_columns(pl.lit(1e9).alias(name) for name in JOINT),
        ]
    )
    after = partitions(altered, n)
    assert all(x.head(n + 1).equals(after[key].head(n + 1)) for key, x in before.items())


def test_flips_entries_and_exits_partition_changes() -> None:
    pytest.importorskip("catboost")
    from analysis.category_transitions import events

    data = pl.DataFrame({SIDE: [1, 1, -1, 0, 1, 1], f"{SIDE}_lag_10s": [None, -1, 1, 1, 0, 1]})
    states = events(data)
    assert states["flip"].to_list() == [0, 1, -1, 0, 0, 0]
    assert states["enter"].to_list() == [0, 0, 0, 0, 1, 0]
    assert states["exit"].to_list() == [0, 0, 0, -1, 0, 0]
    assert (states["flip"] + states["enter"] + states["exit"]).equals(states["changed"])


def test_calibration_uses_only_past_errors_and_unseen_code_gets_zero() -> None:
    pytest.importorskip("catboost")
    from analysis.category_calibration import PRIOR, STEP, offsets

    calibration = pl.DataFrame({"code": [1, 1, 2, 2], "residual": [1.0, 3.0, -1.0, -3.0]})
    later = pl.DataFrame({"code": [1, 2, 3, 1], "residual": [-100.0, 50.0, 2.0, 2.0]})
    step = STEP * 2 / (2 + PRIOR) * 2
    np.testing.assert_allclose(offsets(calibration, later), [step, -step, 0.0, step])
