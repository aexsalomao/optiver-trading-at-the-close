"""Recompute the later-date comparison without private data or model checkpoints."""

from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")

from analysis.selection_forward import compare  # noqa: E402


def read(name: str) -> pl.DataFrame:
    path = Path("docs/wiki/assets/selection") / f"forward_{name}.csv"
    return pl.read_csv(path, infer_schema_length=None)


def test_blend_uses_paired_row_losses() -> None:
    y = np.array([0.0, 2.5, -3.0])
    cat = np.array([6.0, -1.0, 1.0])
    a5 = np.array([-6.0, 5.0, -5.0])
    s8 = np.array([3.0, 6.0, -6.0])
    old, new = compare(y, cat, a5, s8)
    np.testing.assert_allclose(old, abs(y - 0.45 * cat - 0.45 * a5 - 0.10 * s8))
    np.testing.assert_allclose(new, abs(y - 0.40 * cat - 0.40 * a5 - 0.20 * s8))
    for bad in (s8[:-1], s8[:, None], np.array([0.0, np.nan, 0.0])):
        with pytest.raises(ValueError, match="aligned"):
            compare(y, cat, a5, bad)


@pytest.mark.parametrize("seed", ["2026", "2027", "2028", "mean"])
def test_month_excludes_last_day_and_reconciles_by_clock(seed: str) -> None:
    def rows(name: str) -> pl.DataFrame:
        df = read(name).filter(pl.col("seed") == seed)
        np.testing.assert_allclose(df["old"] - df["new"], df["gain"], atol=1e-12)
        return df

    days = rows("days").sort("date")
    assert days["date"].to_list() == list(range(450, 481))
    assert set(days["n"]) == {11000}
    month = days.head(30)
    delta = month["gain"].to_numpy()
    if seed == "2026":
        assert month["old"].mean() == pytest.approx(5.823233, abs=5e-7)
        assert month["new"].mean() == pytest.approx(5.821985, abs=5e-7)
        assert (delta > 0).sum() == 22 and (delta.reshape(6, 5).mean(1) > 0).all()
        assert days["gain"][-1] == pytest.approx(0.000159, abs=5e-7)
    else:
        assert days["gain"][-1] < 0
    summary = rows("summary").sort("block")
    assert summary["block"].to_list() == [1, 5, 10]
    for r in summary.iter_rows(named=True):
        assert r["n"] == 330000 and r["wins"] == int((delta > 0).sum())
        for col in ("old", "new", "gain"):
            assert r[col] == pytest.approx(month[col].mean(), abs=1e-12)
        means = delta.reshape(-1, r["block"]).mean(1)
        k = len(means)
        counts = np.random.default_rng(5527).multinomial(k, np.full(k, 1 / k), size=5000)
        q = np.quantile(counts @ means / k, [0.025, 0.975])
        np.testing.assert_allclose([r["lo"], r["hi"]], q, atol=1e-12, rtol=0)
    clock = rows("clock")
    assert clock.height == 8
    for period, dates in [("450-479", month), ("480", days.tail(1))]:
        phases = clock.filter(pl.col("period") == period).sort("first")
        ticks = []
        for first, last, n in phases.select("first", "last", "n").iter_rows():
            group = range(first, last + 1, 10)
            assert n == len(group) * 200 * dates.height
            ticks.extend(group)
        assert ticks == list(range(0, 550, 10))
        for col in ("old", "new", "gain"):
            pooled = np.average(phases[col].to_numpy(), weights=phases["n"].to_numpy())
            assert pooled == pytest.approx(dates[col].mean(), abs=1e-12)


def test_overlap_covers_all_seven_forecasts() -> None:
    checks = read("checks")
    assert checks.height == 7
    assert set(checks["model"]) == {"tree"} | {
        f"{name}_{seed}" for name in ("a5", "s8") for seed in (2026, 2027, 2028)
    }
    assert set(checks["overlap"]) == {11000}
    assert checks["max_difference"].max() == 0
    assert checks["max_center"].max() < 1e-5
