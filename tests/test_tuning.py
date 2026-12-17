"""Guard the chronology, masks and model configurability of the Optiver tuning study."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("polars")
pytest.importorskip("catboost")

from analysis import tune_select  # noqa: E402
from analysis.index_grid import HISTORY  # noqa: E402
from analysis.neural_models import MODELS  # noqa: E402
from analysis.tune_models import PROFILES, TunedNet  # noqa: E402
from analysis.tune_panels import FOLDS, LATER  # noqa: E402
from analysis.tune_report import PUBLIC, compare  # noqa: E402
from analysis.tune_select import REFERENCE, choose, simplest  # noqa: E402
from analysis.tune_tables import render  # noqa: E402
from analysis.tune_train import clock_batches, rate  # noqa: E402


def test_snapshot_minibatches_are_complete_and_reshuffled():
    ids = np.arange(HISTORY * 200)[::53]
    seen = []
    for rows, clocks, local in clock_batches(ids, 2026, 1):
        np.testing.assert_array_equal(ids[rows] // 200, clocks[local])
        seen.extend(rows)
    assert sorted(seen) == list(range(len(ids)))


@pytest.mark.parametrize("kind", MODELS)
def test_profiles_have_finite_gradients_and_causal_context(kind):
    torch.manual_seed(3)
    torch.set_num_threads(2)
    data = SimpleNamespace(
        ctx=torch.randn(70, 200, 15),
        edges=torch.randint(0, 200, (200, 16)),
        strength=torch.randn(200, 16),
    )
    data.ctx[:, :, -1] = 1
    data.ctx[:, :, 0] = 0.7
    data.ctx[:, 155:, -1] = 0
    x = torch.randn(6, 16)
    codes = torch.randint(1, 16, (6, 4))
    ids = torch.arange(6) + 58 * 200
    args = (x, codes, ids, torch.tensor([58]), torch.zeros(6, dtype=torch.long))
    counts = []
    for cfg in PROFILES.values():
        net = TunedNet(kind, cfg, 8, 16, 4, 16)
        pred = net(data, *args)
        assert pred.shape == (6,) and pred.isfinite().all()
        pred.abs().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        counts.append(sum(p.numel() for p in net.parameters()))
        net.eval()
        with torch.no_grad():
            out = net(data, *args)
            # Previous dates, future ticks and absent stocks must not affect the output.
            data.ctx[:55, :, :-1] += 50
            data.ctx[59:, :, :-1] += 50
            data.ctx[:, 155:, :-1] += 50
            torch.testing.assert_close(out, net(data, *args), rtol=1e-4, atol=1e-5)
    assert len(set(counts)) == 5


def test_annealing_endpoints():
    for cfg in PROFILES.values():
        if cfg.schedule == "onecycle":
            continue
        curve = np.array([rate(cfg, i, 101) for i in range(101)])
        assert curve.argmax() == 8
        assert np.all(np.diff(curve[8:]) < 0)
        assert np.isclose(curve[-1], cfg.peak * 0.02)


def test_initial_window_and_paired_selection():
    # The first decision has no scores. A noisy marginal win goes to the smaller model.
    assert choose("mlp", ()) == REFERENCE
    small, large = ("B", 2), ("C", 4)
    cost = {small: 50000, large: 250000}
    counts = np.full(6, 100)
    losses = {small: np.array([99.0, 102.0, 99.0, 102.0, 99.0, 101.0]), large: np.full(6, 100.0)}
    assert simplest(losses, counts, cost) == small
    losses[small][:] = 101.0
    assert simplest(losses, counts, cost) == large


def test_lock_uses_only_complete_prior_windows(tmp_path, monkeypatch):
    seen = []

    def track(model, prior):
        seen.append((model, prior))
        return REFERENCE

    monkeypatch.setattr(tune_select, "choose", track)
    monkeypatch.setattr(tune_select, "ROOT", tmp_path)
    tune_select.lock()
    assert seen == [(k, FOLDS[:i]) for k in MODELS for i in range(5)]


def test_day_pairs_preserve_rows_and_ignore_unlabeled_targets():
    y = np.zeros(330000)
    y[:55] = np.nan
    pred = np.zeros_like(y)
    ref = np.ones_like(y)
    summary = compare(ref, pred, y)
    assert summary["lower"] == summary["upper"] == summary["improvement"] == 1
    assert summary["positive_days"] == 30 and summary["win_windows"] == 1


def test_published_study_matches_grid_and_locked_choices():
    profiles = json.loads((PUBLIC / "profiles.json").read_text())
    assert profiles == json.loads(json.dumps({k: asdict(p) for k, p in PROFILES.items()}))
    fits = pl.read_csv(PUBLIC / "fits.csv")
    curves = pl.read_csv(PUBLIC / "curves.csv")
    forward = pl.read_csv(PUBLIC / "forward.csv")
    later = pl.read_csv(PUBLIC / "confirmation.csv")
    seeds = pl.read_csv(PUBLIC / "seeds.csv")
    assert fits.height == fits.n_unique(["model", "profile", "start"]) == 100
    assert fits["n"].min() > 1_300_000
    assert curves.height == curves.n_unique(["model", "profile", "epoch"]) == 75
    assert forward.height == forward["model"].n_unique() == 5
    assert later.height == later.n_unique(["model", "panel"]) == 10
    assert seeds.height == seeds.n_unique(["model", "panel", "role", "seed"]) == 90
    assert seeds["n"].unique().to_list() == [1319944]
    assert seeds["valid"].unique().to_list() == [330000]
    sizes = fits.unique("start").sort("start")["valid"].to_list()
    assert sum(sizes) == 1319944
    for d in forward.to_dicts():
        model = pl.col("model") == d["model"]
        assert d["choice330"] == "A5"
        assert later.filter(model)["choice"].to_list() == [d[f"choice{LATER}"]] * 2
        vals = []
        for s in FOLDS:
            pick = d[f"choice{s}"]
            ckpt = (pl.col("profile") == pick[0]) & (pl.col("epoch") == int(pick[1:]))
            vals.append(curves.filter(model & ckpt)[f"d{s}"].item())
        assert abs(np.average(vals, weights=sizes) - d["mae"]) < 1e-8
    page = Path("docs/wiki/Neural-Configuration-Study.md").read_text(encoding="utf8")
    for table in render().values():
        assert table in page


def test_replay_holds_tcn_choices_and_tree_blend_fixed():
    earlier = pl.read_csv(PUBLIC / "forward.csv").filter(pl.col("model") == "tcn").to_dicts()[0]
    replay = pl.read_csv(PUBLIC / "replay_windows.csv")
    totals = pl.read_csv(PUBLIC / "replay.csv")
    assert replay.height == replay.n_unique(["role", "start"]) == 8
    for d in totals.to_dicts():
        scores = replay.filter(pl.col("role") == d["role"]).sort("start")
        assert scores["start"].to_list() == list(FOLDS)
        expected = (
            ["A5"] * 4 if d["role"] == "reference" else [earlier[f"choice{s}"] for s in FOLDS]
        )
        assert scores["setting"].to_list() == expected
        assert abs(np.average(scores["blend"], weights=scores["labels"]) - d["mae"]) < 1e-8
        assert abs(d["reference"] - 6.110462) < 1e-6
        assert abs(d["tree_reference"] - 6.114594) < 1e-6


def test_published_replay_reconciles_raw_audit_days_and_auction_phases():
    audit = pl.read_csv(PUBLIC / "verification.csv")
    daily = pl.read_csv(PUBLIC / "daily.csv")
    phases = pl.read_csv(PUBLIC / "phases.csv")
    controls = pl.read_csv(PUBLIC / "controls.csv")
    assert audit["start"].to_list() == [*FOLDS, LATER]
    assert audit["fits"].sum() == 181 and audit["checkpoints"].sum() == 465
    assert audit["max_mae_error"].max() < 1e-9
    assert audit["max_abs_basket_mean"].max() < 1e-5
    assert daily["date_id"].to_list() == list(range(330, 480))
    assert phases.height == phases.n_unique(["start", "phase"]) == 15
    for check in audit.to_dicts():
        current = pl.col("start") == check["start"]
        days = daily.filter(current)
        times = phases.filter(current)
        assert days["labels"].sum() == times["labels"].sum() == check["labels"]
        for name in ("tree", "wide", "original", "a5", "tuned"):
            by_day = np.average(days[name], weights=days["labels"])
            by_phase = np.average(times[name], weights=times["labels"])
            assert abs(by_day - by_phase) < 1e-9
        for row in controls.filter(current).to_dicts():
            gain = days[row["control"]] - days["a5"]
            assert abs(np.average(gain, weights=days["labels"]) - row["improvement"]) < 1e-9
            assert (gain > 0).sum() == row["positive_days"]
        assert (
            times.filter(pl.col("phase") == "490-540").select(pl.col("a5") < pl.col("tree"))
        ).item()
    for period, wins, expected in (
        (daily.head(120), 118, 6.103314),
        (daily.tail(30), 29, 5.828436),
    ):
        assert (period["gain"] > 0).sum() == wins
        assert round(np.average(period["a5"], weights=period["labels"]), 6) == expected
        for title in ("Deep-Learning-Models", "Neural-Configuration-Study"):
            page = Path(f"docs/wiki/{title}.md").read_text(encoding="utf8")
            assert f"{expected:.6f}" in page
    for name in ("profiles", "checkpoints", "confirmation", "replay", "partners"):
        assert (PUBLIC / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert f"tuning-{name}" in (PUBLIC / f"{name}.html").read_text(encoding="utf8")
