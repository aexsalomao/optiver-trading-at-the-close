"""Small counterexamples for the selection experiment, independent of local artifacts."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")

from analysis.selection_data import CLEAN, IDS, NAMES, NOM, NUM, centered, fixed  # noqa: E402
from analysis.selection_extension import mrmr  # noqa: E402
from analysis.selection_paths import basis, weights  # noqa: E402
from analysis.selection_scores import associations, bins, medians  # noqa: E402
from analysis.selection_sensitivity import alternatives  # noqa: E402
from analysis.selection_stability import jaccard  # noqa: E402


def test_fixed_and_membership() -> None:
    assert len(NUM) == 1032 and NOM.sum() == 352 and CLEAN.sum() == 1252
    assert len(set(NAMES)) == 1384
    assert fixed([1, 4, 4, 6, 0, 10], 4) == [0, 1, 4, 6]
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)


def test_numeric_and_nominal_thresholds_ignore_future() -> None:
    x = np.array([1.0, 1.0, 1.0, 3.0, 4.0, 5.0, np.nan, -999.0, np.nan])
    a = bins(x, 7, False)
    x[-2] = 999.0
    b = bins(x, 7, False)
    np.testing.assert_array_equal(a[:7], b[:7])
    assert a[0] == a[2] and a[-2] < b[-2] and a[-1] == b[6] == 15
    v = np.r_[np.arange(20), np.full(18, 19)]
    assert np.all(bins(v, 20, True)[20:] == 15)
    assert bins(np.array([5, 5, 6, 7]), 3, True).tolist() == [0, 0, 1, 15]


def test_perfect_and_independent_tables() -> None:
    code = np.tile(np.arange(5), 5)
    independent = np.repeat(np.arange(5), 5)
    np.testing.assert_allclose(associations(code, independent, False), 0, atol=1e-7)
    np.testing.assert_allclose(associations(code, code, False), [np.log(5), 1, 1])
    one = associations(code, independent, True)
    np.testing.assert_allclose(one, associations(4 - code, independent, True), atol=1e-7)
    estimate, _ = medians(np.array([0, 0, 0, 2]), np.array([-1, 2, 6, -50]))
    np.testing.assert_allclose(estimate[:3], [6 / 253, 0, -40 / 251])


def test_basis_uses_only_historical_targets_and_excludes_own_quarter() -> None:
    # A state that only appears in one quarter has no evidence in the other quarters.
    states = np.array([[0, 0, 1, 1, 2, 2, 3, 3, 0, 10]], dtype=np.uint8)
    y = np.arange(1, 9, dtype=float)
    train, valid = basis(states, y, np.repeat(np.arange(4), 2))
    np.testing.assert_array_equal(train, 0)
    np.testing.assert_allclose(valid[:, 0], [3 / 502 / 0.05, 0], rtol=1e-6)
    states[0, -1] = 1
    t, v = basis(states, y, np.repeat(np.arange(4), 2))
    np.testing.assert_array_equal(train, t)
    assert valid[0, 0] == v[0, 0] and valid[-1, 0] != v[-1, 0]


def test_exact_drop_score_matches_refit() -> None:
    x = np.random.default_rng(6).normal(size=(100, 4))
    g = x.T @ x / len(x)
    h = np.arange(4)
    b = weights(g, h, [0, 1, 2, 3])
    sub = weights(g, h, [0, 2, 3])
    precision = np.linalg.inv(g + 0.5 * np.eye(4))
    assert sub[1] == 0 and h @ (b - sub) == pytest.approx(b[1] ** 2 / precision[1, 1], abs=1e-6)


def test_centering_has_no_cross_tick_effect() -> None:
    p = np.arange(400, dtype=float)
    w = np.repeat([np.arange(1, 201, dtype=float)], 2, axis=0)
    w /= w.sum(1)[:, None]
    first = centered(p, w)
    np.testing.assert_allclose((first.reshape(2, 200) * w).sum(1), 0, atol=1e-12)
    p[237] += 200
    np.testing.assert_array_equal(first[:200], centered(p, w)[:200])


def test_mrmr_and_consensus_ignore_outcomes_from_forward_window() -> None:
    rng = np.random.default_rng(17)
    table = pl.DataFrame(
        dict(
            unique_train=np.ones(len(IDS), bool),
            **{
                k: rng.random(len(IDS))
                for k in [
                    "mi",
                    "stable",
                    "tree",
                    "shap",
                    "neural",
                    "strong",
                    "train",
                    "p",
                    "adjusted",
                    "bh",
                    "frequency",
                    "missing",
                    "dominance",
                    "gain",
                ]
            },
        )
    )
    x = rng.integers(0, 16, size=(len(IDS), 40), dtype=np.uint8)
    keep = mrmr(x, 30, table, 5)
    before = alternatives(table, np.ones(len(IDS)))
    x[:, 30:] = 0
    table = table.with_columns(gain=pl.lit(1e8))
    assert keep == mrmr(x, 30, table, 5)
    assert len(set(keep)) == 7 and CLEAN[keep].all()
    assert before == alternatives(table, np.ones(len(IDS)))
    assert all(CLEAN[ids].all() for ids in before.values())


def test_wrapper_prefix_and_nested_selection() -> None:
    pytest.importorskip("catboost")
    from analysis.selection_wrappers import prepare, search

    a = np.arange(12).reshape(6, 2).astype(float)
    b = prepare(a, 4)
    a[4:] *= 1000
    np.testing.assert_array_equal(prepare(a, 4)[:4], b[:4])
    selected = search(["a", "b", "c"], lambda x: len(set(x) ^ {"a"}), lambda x: x[-1])
    assert set(selected.values()) == {("a",)}
