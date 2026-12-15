"""Temporal and statistical boundaries of the target feature screen."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")
from analysis.index_grid import HISTORY, TICKS  # noqa: E402
from analysis.target_features import daily_calibration, historical_cells  # noqa: E402
from analysis.target_report import bands, intervals  # noqa: E402
from analysis.target_screen import designs  # noqa: E402
from analysis.target_supervision import network, propagate  # noqa: E402


def test_only_daily_releases_change_calibration() -> None:
    p = np.ones((HISTORY + 2 * TICKS, 2))
    y = p.copy()
    y[HISTORY:, 0] = 2.0
    y[HISTORY:, 1] = np.nan
    y[HISTORY + TICKS :, 0] = 100
    b, k = daily_calibration(y, p, 1)
    np.testing.assert_allclose(b[:TICKS], 0)
    np.testing.assert_allclose(k[:TICKS], 0)
    np.testing.assert_allclose(b[TICKS:, 0], TICKS / (TICKS + 500))
    np.testing.assert_allclose(k[TICKS:, 0], TICKS / (TICKS + 2000))
    np.testing.assert_allclose(b[:, 1], 0)
    np.testing.assert_allclose(k[:, 1], 0)


def test_cells_require_finite_history_and_minimum_counts() -> None:
    code = np.zeros((HISTORY + 3, 1))
    code[1] = 1
    code[-3:, 0] = [0, 1, 2]
    y = np.full((HISTORY, 1), np.nan)
    y[:4, 0] = [1.0, -40.0, 3.0, -2.0]
    stats = historical_cells(code, y, 2)
    np.testing.assert_array_equal(stats["n"][:, 0], [3, 1, 0])
    np.testing.assert_allclose(stats["median"][:, 0], [1, np.nan, np.nan], equal_nan=True)
    assert stats["gradient"][0, 0] == pytest.approx(1 / 3)
    assert stats["up"][0, 0] == pytest.approx(2 / 3)


def test_signed_network_excludes_self_and_renormalizes_available_peers() -> None:
    z = np.arange(10, dtype=float)
    graph = network(np.column_stack((z, -z, z % 2)), 1)
    np.testing.assert_allclose(np.diag(graph), 0)
    np.testing.assert_allclose(graph[0, 1], -1)
    np.testing.assert_allclose(graph[1, 0], -1)
    x = np.array([[10.0, 3.0, np.nan], [np.nan, np.nan, 2.0]])
    w = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, -0.5], [0.0, 0.0, 0.0]])
    out = propagate(x, w)
    assert out[0, 2] == pytest.approx(3.5)
    assert np.isnan(out[1]).all() and np.isnan(out[:, :2]).all()


def test_primary_design_does_not_mix_controls_and_alternatives() -> None:
    base = [f"f00_base_{c}" for c in range(6)]
    primary = [f"f{i:02}_main_x" for i in range(1, 26)]
    alt = [f"f{i:02}_alt_x" for i in range(1, 26)]
    data = pl.DataFrame({name: [0.0] for name in base + primary + alt})
    plans = designs(data)
    assert plans["control"] == base
    assert plans["joint"] == base + primary
    assert plans["02_alt"] == [*base, alt[1]]


def test_bootstrap_ratios_use_scored_rows_and_paired_draws() -> None:
    z = np.array([[[2.0, 3.0]], [[0.0, 0.0]]])
    counts = np.array([[1.0, 3.0]])
    draws = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    value, reps = intervals(z, counts, draws)
    np.testing.assert_allclose(value, [1.25, 0])
    np.testing.assert_allclose(reps, [[1.25, 2, 1], [0, 0, 0]])
    radius = bands(value, reps)
    assert radius[0] > 0 and radius[1] == 0
