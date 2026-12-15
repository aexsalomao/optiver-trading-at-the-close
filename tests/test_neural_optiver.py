"""CPU checks for normalization, input provenance and causal auction encoders."""

import numpy as np
import pytest

pl = pytest.importorskip("polars")
pytest.importorskip("catboost")
from analysis.neural_data import forecast_dependent  # noqa: E402
from analysis.neural_metrics import choose  # noqa: E402
from analysis.neural_panels import graph, normalize  # noqa: E402


def test_blend_rule_uses_earlier_paired_error_sums():
    keys = ["tree", "25", "50", "75", "nn"]

    def fold(loss):
        return {"loss": {k: {"daily": vals} for k, vals in zip(keys, loss, strict=True)}}

    assert choose([], keys) == 50
    first = fold([[1, 2], [1, 1], [2, 2], [2, 3], [3, 3]])
    second = fold([[0, 1], [1, 1], [1, 1], [2, 2], [3, 3]])
    assert choose([first], keys) == 25
    assert choose([first, second], keys) == 0


def test_public_results_match_windows_and_prior_only_blends():
    """Check published results without the competition data or GPU checkpoints."""
    from analysis.neural_metrics import FOLDS, GRID, PUBLIC
    from analysis.neural_tables import PAGE, report

    windows = {(r["design"], r["start"]): r for r in pl.read_csv(PUBLIC / "windows.csv").to_dicts()}
    for score in pl.read_csv(PUBLIC / "scores.csv").to_dicts():
        rows = [windows[score["design"], s] for s in FOLDS]
        assert sum(r["rows"] for r in rows) == score["rows"] == 1319944
        for metric in ("mae", "raw_mae"):
            pooled = sum(r[metric] * r["rows"] for r in rows) / score["rows"]
            assert abs(pooled - score[metric]) < 1e-10
    for rule in pl.read_csv(PUBLIC / "shares.csv").to_dicts():
        pair = rule["pair"]
        tree, network = pair.split("+")
        grid = [tree, *(f"{pair}@{share}" for share in GRID[1:-1]), network]
        losses = np.zeros(len(grid))
        for i, start in enumerate(FOLDS):
            j = int(np.argmin(losses)) if i else GRID.index(50)
            assert rule[f"share_{start}"] == GRID[j]
            assert windows[pair + "@past", start]["mae"] == windows[grid[j], start]["mae"]
            for k, key in enumerate(grid):
                row = windows[key, start]
                losses[k] += row["mae"] * row["rows"]
    text = PAGE.read_text(encoding="utf8")
    assert all(table in text for table in report().values())


def test_neural_fit_dates_and_masks():
    x = np.array([[1, np.nan], [3, 2], [50, 2]], float)
    a, m = normalize(x, 2)
    x[2] = [-300, 400]
    b, _ = normalize(x, 2)
    np.testing.assert_allclose(a[:2], b[:2])
    np.testing.assert_allclose(a[:, 0], [-1, 1, 6])
    assert m[0, 1] and a[0, 1] == 0 and not m[1, 1]


def test_forecast_free_fields():
    assert all(
        forecast_dependent(k)
        for k in [
            "25_equal_N_market",
            "f00_base_prediction",
            "f16_residual_auction",
            "f20_alt_direction",
            "f21_main_miss",
            "f25_alt_slope",
            "f22_main_component0",
            "f19_returns_agreement",
        ]
    )
    assert not any(
        forecast_dependent(k)
        for k in [
            "stock_id",
            "f16_main_queue",
            "f03_main_ratio",
            "f24_main_direction",
            "01_main_N_share",
        ]
    )


def test_graph_excludes_self_and_rare_peers():
    x = np.random.default_rng(123).normal(size=(1500, 12))
    x[:1000, -1] = np.nan
    ix, w = graph(x, 3)
    assert (ix[:-1] != np.arange(11)[:, None]).all()
    assert not w[-1].any() and (ix[:-1] != 11).all()


def test_trailing_prefix_and_release():
    torch = pytest.importorskip("torch")
    from analysis.neural_models import trailing

    z = torch.arange(110).float().reshape(110, 1, 1)
    clock = torch.tensor([55, 85, 86])
    stock = torch.zeros_like(clock)
    day = trailing(z, clock, stock, 3)
    reset = trailing(z, clock, stock, 3, True)
    assert day[:, :, 0].tolist() == [[0, 0, 55], [83, 84, 85], [84, 85, 86]]
    assert reset[:, :, 0].tolist() == [[0, 0, 55], [0, 0, 85], [0, 85, 86]]


def test_cross_stock_equivariance_and_missing_members():
    torch = pytest.importorskip("torch")
    from analysis.neural_models import Market

    torch.manual_seed(2026)
    z = torch.randn(2, 7, 15)
    z[:, :, -1] = 1
    z[:, 3, -1] = 0
    p = torch.randperm(7)
    e = torch.randn(7, 8)
    w = torch.rand(7)
    for mode in ("attention", "weighted", "pool"):
        net = Market(mode).eval()
        a = net(z, e, w)
        b = net(z[:, p], e[p], w[p])
        torch.testing.assert_close(a[:, p], b, atol=1e-5, rtol=1e-5)
        changed = z.clone()
        changed[:, 3, :-1] = 1000
        mask = z[:, :, -1].bool()
        torch.testing.assert_close(a[mask], net(changed, e, w)[mask])


def test_streaming_replay_and_missing_graph():
    torch = pytest.importorskip("torch")
    from analysis.neural_models import Graph, Temporal

    torch.manual_seed(2)
    panel = torch.randn(110, 4, 15)
    panel[:, :, -1] = 1
    clock = torch.tensor([2, 35, 55, 99])
    stock = torch.arange(4)
    for kind in ("tcn", "short", "flat", "gru", "day", "reset"):
        net = Temporal(kind).eval()
        offline = net(panel, clock, stock)
        for j, t in enumerate(clock):
            live = net(panel[: t + 1], clock[j : j + 1], stock[j : j + 1])
            torch.testing.assert_close(live[0], offline[j], rtol=1e-5, atol=1e-5)
    panel[:, :, -1] = 0
    g = Graph("graph")
    pred = g(panel, clock, stock, torch.arange(4)[:, None], torch.ones(4, 1))
    assert torch.equal(pred, torch.zeros_like(pred))
