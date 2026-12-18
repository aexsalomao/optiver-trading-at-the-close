"""Synthetic controls and public evidence checks for the Optiver robustness study."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")

from analysis.outlier_aux import rates  # noqa: E402
from analysis.outlier_balance import calibrate  # noqa: E402
from analysis.outlier_common import lookup, phase  # noqa: E402
from analysis.outlier_diagnostics import episode_stats  # noqa: E402
from analysis.outlier_events import first_crossings  # noqa: E402
from analysis.outlier_inventory import PUBLIC, STARTS, raw_z  # noqa: E402
from analysis.outlier_report import (  # noqa: E402
    intervals,
    matched_shares,
    paired,
    summary,
    walk_forward,
)
from analysis.outlier_signals import peer_stats, temporal  # noqa: E402


def test_thresholds_and_sparse_regimes_never_fit_on_the_future():
    np.testing.assert_array_equal(phase(np.array([290, 300, 480, 490])), [0, 1, 1, 2])
    group = np.repeat([0, 1, 2], 55)
    x = np.arange(165, dtype=float)
    y = x.copy()
    y[110:] = 10000
    for fn in [
        lambda v: lookup(group, v, slice(110)),
        lambda v: raw_z(v[:, None], 110)[:110],
        lambda v: calibrate(v, 110)[:110],
        lambda v: rates(group, [v], 110),
    ]:
        np.testing.assert_allclose(fn(x), fn(y))
    m, _, cut = lookup(group, y, slice(110))
    assert m[-1] == 54.5 and m[0] == 27 and cut[-1] == pytest.approx(107.91)
    assert rates(group, [y], 110)[-1, 0] == 54.5
    # Tied quantiles and unavailable far prices must not count as high severity.
    a = calibrate(np.r_[np.zeros(100), np.nan, 0.0, 1.0], 100)
    assert a[100] == a[101] == 0


def test_event_windows_do_not_bridge_stocks_or_dates():
    a = np.zeros((150 * 55, 200), dtype=np.float32)
    a[54, 0] = 100
    a[55, 1] = 9
    change, rolling = temporal(a)
    assert np.isnan(change[55]).all() and np.isnan(rolling[57]).all()
    assert rolling[58, 1] == -3 and rolling[58, 0] == 0
    a[:] = 0
    a[[0, 6, 13, 54, 55], 0] = 1
    a[13, 1] = 1
    stats = episode_stats(a.astype(bool))
    assert (stats["episodes"], stats["multi_hits"], stats["max_same_clock"]) == (5, 2, 2)
    _, ticks, ids = first_crossings(a.reshape(-1, 55, 200), 0.5)
    assert list(zip(ticks, ids, strict=True)) == [(6, 0), (13, 1)]


def test_robust_peer_statistics_exclude_missing_and_limit_contamination():
    a = np.arange(200, dtype=float)[None, :]
    w = np.ones_like(a)
    a[0, 0] = np.nan
    a[0, -1] = 1e6
    w[0, -1] = 10
    z = peer_stats(a, w)
    assert z["index"][0] > z["mean"][0] > 5000
    assert z["median"][0] == 100 and z["wmedian"][0] == 104
    assert abs(z["huber"][0] - 100) < 1
    assert abs(z["trim"][0] - 100) < 1


def test_validation_is_uncensored_and_deltas_are_paired():
    y = np.zeros(330000)
    y[:3] = [np.nan, 500.0, -2.0]
    p = np.zeros_like(y)
    candidate = p.copy()
    candidate[:3] = [100, 50, 1]
    data = paired(y, np.isfinite(y), abs(y) > 20, np.ones(len(y), dtype=bool), p, candidate)
    row = summary(data, [330])
    assert row["n"] == 329999 and row["changed"] == 2
    assert row["delta"] == pytest.approx(49 / 329999)
    assert row["tail"] == 50 and row["body"] == pytest.approx(-1 / 329998)
    np.testing.assert_allclose(intervals(np.arange(1, 31) * 2, np.arange(1, 31)), 2)


def test_adaptive_weights_preserve_the_fixed_allocation_per_snapshot():
    high = np.arange(600) < 257
    for slope in (-0.25, 0.25, 0.5):
        weight = matched_shares(high, slope)
        assert 0 <= weight.min() <= weight.max() <= 1
        np.testing.assert_allclose(weight.reshape(-1, 200).mean(1), 0.5)
        assert weight[199] == weight[-1] == 0.5


def test_prior_selection_cannot_use_the_destination_month():
    days = pl.DataFrame(
        [
            dict(
                date=j,
                model="screen",
                family="inputs",
                arm=name,
                seeds=1,
                gain=(1 if (j < 360) == (name == "x") else -1.5),
                ref=10,
                n=2,
            )
            for name in ["x", "z"]
            for j in range(330, 450)
        ]
    )
    result = walk_forward(days)
    assert result["choice"].to_list() == ["base", "x", "base", "z"]
    assert result["delta"].to_list() == [0.0, -0.75, 0.0, 0.5]
    tied = walk_forward(days.with_columns(gain=pl.lit(0.0)))
    assert tied["choice"].to_list() == ["base"] * 4


def test_absolute_error_gradient_plateau_and_robust_losses():
    torch = pytest.importorskip("torch")
    from analysis.outlier_model import loss

    target = torch.tensor([-500.0, 0.0, 200.0])
    p = torch.tensor([-3.0, 1.0, 2.0], requires_grad=True)

    def gradient(c):
        return torch.autograd.grad(loss(p - target.clip(-c, c), "mae", 1).sum(), p)[0]

    torch.testing.assert_close(gradient(20), gradient(500))
    assert not torch.equal(gradient(1), gradient(500))
    for kind in ("huber", "logcosh", "pseudo", "student"):
        r = torch.tensor([0.0, -500.0, 500.0], requires_grad=True)
        v = loss(r, kind, 2)
        assert v[0].abs() < 1e-6 and v[1] == v[2]
        assert torch.isfinite(torch.autograd.grad(v.sum(), r)[0]).all()


def test_published_slices_cover_all_validation_labels_once():
    err = pl.read_csv(PUBLIC / "errors.csv").filter(pl.col("model") == "blend")
    checks = pl.read_csv(PUBLIC / "checks.csv")
    assert checks["start"].to_list() == list(STARTS)
    for s, n in checks.select("start", "n").iter_rows():
        fold = err.filter(pl.col("start") == s)
        for prefix in ("bucket_", "x0_y|x1_y"):
            rows = fold.filter(pl.col("group").str.contains(prefix))
            assert rows["n"].sum() == n
            assert rows["absolute"].sum() == pytest.approx(
                fold.filter(pl.col("group") == "all")["absolute"][0]
            )
    valid = err.filter((pl.col("start") < 450) & (pl.col("group") == "all"))
    assert valid["n"].sum() == 1319944
    assert valid["absolute"].sum() / 1319944 == pytest.approx(6.103314, abs=5e-7)


def test_reported_recommendation_is_reproducible_from_daily_sums():
    from analysis.outlier_audit import verify_tables
    from analysis.outlier_report import finalists

    verify_tables()
    records = pl.read_csv(PUBLIC / "ablations.csv", infer_schema_length=None)
    earlier = records.filter((pl.col("period") == "four") & (pl.col("seeds") == 1))
    screen = earlier.filter(pl.col("model") == "screen")
    assert screen.height == 107 and screen["arm"].n_unique() == 107
    assert screen.filter((pl.col("family") == "labels") & (pl.col("changed") == 0)).height == 12
    chosen = finalists(earlier)
    assert chosen["cap"] == "open" and chosen["transfer"] == "huber6"
    assert set(chosen["keep"]) == {"x_cell_add", "x_cell_split", "mix_xyfr", "loss_huber6"}
    daily = pl.read_csv(PUBLIC / "contrast_days.csv").filter(pl.col("arm") == "half_huber")
    for period, n, mae in [("four", 1319944, 6.098856), ("later", 330000, 5.825402)]:
        fold = daily.filter(pl.col("period") == period)
        assert fold["n"].sum() == n
        assert fold["loss"].sum() / n == pytest.approx(mae, abs=5e-7)
        assert fold["gain"].sum() > fold["tail_gain"].sum() > 0


def test_source_inventory_and_model_counts():
    fields = pl.read_csv(PUBLIC / "fields.csv", infer_schema_length=None)
    assert fields.height == 1384 * len(STARTS)
    assert fields["mismatch"].sum() == 0
    counts = pl.read_csv(PUBLIC / "verification.csv")
    assert counts["screen_fits"].sum() == 471
    assert counts["neural_fits"].sum() == 104
    assert counts["trees"].sum() == 25 and counts["expert_mixes"].sum() == 16
    assert counts["max_abs_basket_mean"].max() < 1e-5
    assert counts["max_neural_score_difference"].max() < 1e-9
