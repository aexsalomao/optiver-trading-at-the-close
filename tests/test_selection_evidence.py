"""Check the public tables and wiki independently of private competition data."""

import re
from pathlib import Path

import numpy as np
import pytest

pl = pytest.importorskip("polars")
ROOT = Path("docs/wiki")
FOLDER = ROOT / "assets/selection"
ORIGINS = (330, 360, 390, 420)


def read(name: str) -> pl.DataFrame:
    return pl.read_csv(FOLDER / f"{name}.csv", infer_schema_length=None)


def test_four_window_support_and_pooled_errors() -> None:
    daily = read("daily")
    overall = read("summary")
    windows = read("windows")
    assert daily.unique(["arm", "date"]).height == daily.height == overall.height * 120
    assert windows.height == overall.height * 4
    assert set(daily["date"]) == set(range(330, 450))
    assert daily.filter((pl.col("date") - pl.col("start")).is_between(0, 29)).height == daily.height
    assert (daily.group_by("date").agg(pl.col("reference").n_unique())["reference"] == 1).all()
    for s, n in zip(ORIGINS, (330000, 329945, 330000, 329999), strict=True):
        rows = windows.filter(pl.col("start") == s)
        assert rows.height == overall.height and set(rows["n"]) == {n}
    for groups, report in [(["arm"], overall), (["arm", "start"], windows)]:
        sums = (
            daily.group_by(groups).agg(pl.col("n", "loss", "blend", "reference").sum()).sort(groups)
        )
        t = report.sort(groups)
        for col in groups:
            assert sums[col].equals(t[col])
        np.testing.assert_allclose(t["mae"], sums["loss"] / sums["n"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(t["blend"], sums["blend"] / sums["n"], atol=1e-10, rtol=0)
        np.testing.assert_allclose(
            t["blend_gain"], (sums["reference"] - sums["blend"]) / sums["n"], atol=1e-10, rtol=0
        )
    v = {r["arm"]: r for r in overall.iter_rows(named=True)}
    assert v["s8_wide_2026"]["blend"] == pytest.approx(6.09594794223, abs=1e-8)
    for item in v.values():
        assert v[item["control"]]["mae"] - item["mae"] == pytest.approx(item["gain"], abs=1e-10)


def test_panels_and_budgets() -> None:
    ranks = read("ranks")
    assert ranks.height == ranks.unique(["start", "id"]).height == 4 * 1384
    sets = read("subsets")
    assert sets.unique(["arm", "start"]).height == sets.height
    for s in ORIGINS:
        r = ranks.filter(pl.col("start") == s).sort("id")
        assert r["id"].to_list() == list(range(1384))
        assert r["excluded_from_clean"].sum() == 132
        allowed = set(r.filter(~pl.col("excluded_from_clean"))["id"])
        reps = set(r.filter(pl.col("unique_train"))["id"])
        assert 1123 <= len(reps) <= 1128
        matches = sets.filter(pl.col("start") == s)
        selected = {}
        for arm, k, ids in matches.select("arm", "k", "ids").iter_rows():
            fields = set(map(int, ids.split()))
            assert len(fields) == k and fields <= set(range(1384))
            if arm.startswith("path_top_") or arm == "path_mrmr_mi":
                assert k == 101 and {0, 1} <= fields and fields <= allowed & reps
            selected[arm] = fields
        for key in ["tree", "plus"]:
            ref = selected["s8_" + key + "_2026"]
            assert ref == selected["cb_" + key] == selected["a5_" + key]
            assert ref <= allowed
            for seed in [2027, 2028]:
                assert selected[f"s8_{key}_{seed}"] == ref
        for rule in ["tree", "stable", "mi", "shap", *[f"random{i}" for i in range(5)]]:
            prev = set()
            for k in [13, 25, 35, 50, 75, 101, 150, 200, 300, 500, 750, 1000, 1252, 1384]:
                fields = selected[f"path_size_{rule}_{k}"]
                assert len(fields) == k and prev < fields
                prev = fields


def test_full_fits_and_intervals() -> None:
    fits = read("fits")
    assert fits.height == fits.unique(["start", "arm"]).height == 104
    for s, n in zip(ORIGINS, (1315269, 1316919, 1318514, 1319889), strict=True):
        rows = fits.filter(pl.col("start") == s)
        assert rows.height == 26 and set(rows["n"]) == {n}
    assert fits["center"].max() < 1e-5
    joined = fits.join(read("windows"), on=["start", "arm"])
    assert joined.height == fits.height
    np.testing.assert_allclose(joined["mae"], joined["mae_right"], atol=1e-10)
    b = read("bands")
    assert set(b["block"]) == {1, 5, 10}
    combined = b.filter(pl.col("block") == 5).join(
        read("summary").select("arm", "blend_lo", "blend_hi"), on="arm"
    )
    for col in ["lo", "hi"]:
        np.testing.assert_allclose(combined[col], combined["blend_" + col], atol=1e-10)


def test_prior_policy_uses_only_matured_windows() -> None:
    eligible = {
        "s8_" + k + "_2026"
        for k in ("tree", "tree200", "plus", "neural", "mrmr", "residual", "stable", "wide")
    }
    rows = read("windows").filter(pl.col("arm").is_in(list(eligible)))
    for v in read("policy").iter_rows(named=True):
        start, key = v["start"], v["rule"]
        if start == 330:
            assert v["arm"] == "s8_wide_2026"
        else:
            past = rows.filter(pl.col("start") < start)
            scores = past.group_by("arm").agg(
                ((pl.col("n") * pl.col(key)).sum() / pl.col("n").sum()).alias("score")
            )
            assert scores.sort("score", "arm")["arm"][0] == v["arm"]


def test_matched_seed_and_allocation_evidence() -> None:
    matched = read("matched").filter(pl.col("block") == 5)
    assert matched.height == 44
    allocation = read("allocation")
    results = read("summary")
    for kind in ("wide", "tree", "plus"):
        for seed in ("2026", "2027", "2028", "mean"):
            key = f"s8_{kind}_{seed}"
            trial = results.filter(pl.col("arm") == key).row(0, named=True)
            if kind != "wide":
                row = matched.filter(pl.col("arm") == key + "_matched").row(0, named=True)
                base = results.filter(pl.col("arm") == "s8_wide_" + seed)["mae"].item()
                assert row["control"] == pytest.approx(base, abs=1e-10)
                assert row["mae"] == pytest.approx(trial["mae"], abs=1e-10)
            assert matched.filter(pl.col("arm") == key + "_share10")["mae"].item() == pytest.approx(
                trial["blend"], abs=1e-10
            )
    main = allocation.filter(pl.col("arm") == "s8_wide_2026", pl.col("share") == 0.2)
    assert main.height == 4 and (main["loss"] < main["reference"]).all()
    total = main["loss"].sum() / main["n"].sum()
    assert total == pytest.approx(6.093972, abs=5e-7)
    result = matched.filter(pl.col("arm") == "s8_wide_2026_share20")
    assert result["mae"].item() == pytest.approx(total, abs=1e-10)
    assert result["days"].item() == 96


def test_navigation_and_figures() -> None:
    texts = [p.read_text(encoding="utf-8-sig") for p in ROOT.glob("Feature-Selection*.md")]
    headings = re.findall(r"^## (\d\d) · ", "\n".join(texts), re.M)
    assert sorted(headings) == [f"{i:02d}" for i in range(1, 51)]
    for text in texts:
        for link in re.findall(r"\]\((.*?)\)", text):
            if not link.startswith("https://"):
                assert (ROOT / link.partition("#")[0]).is_file(), link
    linked = {x for text in texts for x in re.findall(r"\]\(assets/selection/([^)]*)\)", text)}
    assert linked == {p.name for p in FOLDER.iterdir() if p.suffix in (".png", ".html", ".csv")}
    for page in FOLDER.glob("*.html"):
        assert page.with_suffix(".png").stat().st_size > 9000
        assert "Plotly.newPlot" in page.read_text(encoding="utf-8")
