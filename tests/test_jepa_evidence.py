"""Reconcile the published aggregate evidence without torch or private artifacts."""

from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
FOLDER = Path("docs/wiki/assets/jepa")
STARTS = (330, 360, 390, 420)


def table(name: str) -> pl.DataFrame:
    return pl.read_csv(FOLDER / f"{name}.csv", infer_schema_length=None)


def test_forward_support_and_coverage() -> None:
    fits = table("fits")
    assert fits.height == fits.unique(["start", "arm"]).height == 120
    assert set(fits["seed"]) == {2026}
    assert set(fits["size"]) == {13, 101, 1384}
    assert fits["mae_error"].max() < 1e-9 and fits["max_center"].max() < 1e-5
    assert fits["mae"].is_finite().all()
    assert fits["parameters"].min() > 0
    for s, n, scored in zip(
        STARTS, (1315269, 1316919, 1318514, 1319889), (330000, 329945, 330000, 329999), strict=True
    ):
        fold = fits.filter(pl.col("start") == s)
        assert fold.height == 30 and set(fold["train"]) == {n}
        assert set(fold["labels"]) == {scored}
        assert fold.filter(pl.col("pre_4").is_finite()).height == 18


def test_neural_scores_and_controls_rebuild_from_daily_sums() -> None:
    days = table("daily")
    summary = table("summary")
    assert days.height == 3600 and summary.height == 30
    lookup = {r["arm"]: r for r in summary.iter_rows(named=True)}
    for (arm,), rows in days.group_by("arm"):
        assert sorted(rows["date"]) == list(range(330, 450))
        n = rows["n"].sum()
        assert n == 1319944
        row = lookup[arm]
        for name, col in (
            ("mae", "loss"),
            ("blend", "blend_loss"),
            ("reference", "ref_loss"),
            ("gain", "gain"),
            ("vs_long", "vs_long"),
            ("blend_gain", "blend_gain"),
        ):
            assert rows[col].sum() / n == pytest.approx(row[name], abs=1e-10)
        assert round(row["reference"], 6) == 6.098856
        for task, key, blended in [
            ("scratch", "gain", "blend_scratch"),
            ("long", "vs_long", "blend_long"),
        ]:
            ctrl = lookup[arm.rsplit("_", 1)[0] + "_" + task]
            assert row[key] == pytest.approx(ctrl["mae"] - row["mae"], abs=1e-10)
            assert row[blended] == pytest.approx(ctrl["blend"] - row["blend"], abs=1e-10)
    bands = table("bands")
    assert bands.height == 18 * 5
    for r in bands.iter_rows(named=True):
        assert r["lower"] <= r["gain"] <= r["upper"]
        assert r["gain"] == pytest.approx(lookup[r["arm"]][r["metric"]], abs=1e-10)


def test_frozen_states_are_scored_on_identical_support() -> None:
    for file, count in (("probes", 12), ("history", 6)):
        d = table(file)
        assert d.height == 4 * count * 4 * 2
        assert (d["state_sse"] > 0).all()
        np.testing.assert_allclose(d["increment"], 1 - d["state_sse"] / d["base_sse"])
        for _, r in d.group_by("start", "field", "slice"):
            assert r["n"].n_unique() == r["base_sse"].n_unique() == 1
    geometry = table("geometry")
    assert geometry.height == 48
    assert geometry["rank"].is_between(1, 32).all()
    scores = geometry.filter(pl.col("skill").is_not_null())
    assert scores.height == 12
    np.testing.assert_allclose(
        scores["skill"], 1 - scores["teacher_mse"] / scores["persistence"], atol=1e-6
    )


def test_alert_counts_match_all_phases_and_clock_control() -> None:
    clock = table("clock")
    scores = table("surprise")
    ctrl = table("clock_control")
    assert clock.height == 4 * 49 * 6 and scores.height == 4 * 3 * 6
    for (s, signal, rule), rows in clock.group_by("start", "signal", "transform"):
        key = (pl.col("start") == s) & (pl.col("signal") == signal) & (pl.col("transform") == rule)
        assert sorted(rows["second"]) == list(range(60, 550, 10))
        for phase, selected in (
            ("all", rows),
            ("release", rows.filter(pl.col("second") == 300)),
            ("late", rows.filter(pl.col("second") >= 490)),
        ):
            row = scores.filter(key, pl.col("phase") == phase).row(0, named=True)
            for k in ("n", "flagged", "hits"):
                assert selected[k].sum() == row[k]
            assert row["rate"] == pytest.approx(selected["events"].sum() / selected["n"].sum())
        a = ctrl.filter(key).row(0, named=True)
        assert a["expected_by_tick"] == pytest.approx(
            (rows["events"] * rows["flagged"] / rows["n"]).sum()
        )
        assert 0 < a["clock_ap"] < 1 and 0 < a["clock_auc"] < 1


def test_recommendations_agree_with_each_forward_window() -> None:
    folds = table("folds")
    reference = folds.filter(pl.col("arm") == "101_tcn_long").sort("start")
    jepa = folds.filter(pl.col("arm") == "101_tcn_future").sort("start")
    assert (reference["blend"] < jepa["blend"]).all()
    assert (reference["blend_gain"] > 0).all()
    assert reference["blend_gain_days"].sum() == 109
    views = folds.filter(pl.col("arm") == "13_tcn_views")
    assert (views["gain"] > 0).all() and (views["vs_long"] < 0).all()
    scores = table("summary")
    assert scores.sort("blend")["arm"][0] == "101_tcn_long"
    assert (scores.filter(~pl.col("task").is_in(["scratch", "long"]))["blend_long"] < 0).all()
    hub = (FOLDER.parent.parent / "JEPA.md").read_text(encoding="utf-8")
    for value in (reference["reference"], reference["blend"], jepa["blend"]):
        pooled = (value * reference["n"]).sum() / reference["n"].sum()
        assert f"{pooled:.6f}" in hub


def test_tree_gain_matches_paired_days() -> None:
    days = table("tree_days")
    assert days["n"].sum() == 1319944 and sorted(days["date"]) == list(range(330, 450))
    for r in table("trees").iter_rows(named=True):
        gap = days[r["control"]] - days[r["candidate"]]
        assert gap.sum() / days["n"].sum() == pytest.approx(r["gain"], abs=1e-10)
        assert r["lo"] <= r["gain"] <= r["hi"]
        assert r["days"] == (gap > 0).sum()
