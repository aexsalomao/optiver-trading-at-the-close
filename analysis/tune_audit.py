"""Verify the saved Optiver study against the raw labels and summarize the TCN replay."""

import json

import numpy as np
import polars as pl

from analysis.index_screen import center
from analysis.synthetic_index import RAW
from analysis.tune_panels import FOLDS, LATER, ROOT
from analysis.tune_report import PUBLIC, archive, compare
from analysis.tune_select import lock, prediction
from analysis.tune_train import SCORE, SEEDS

ORDER = ["date_id", "seconds_in_bucket", "stock_id"]
DATES = (*FOLDS, LATER)


def verify(start, raw):
    """Reconcile keys, split, exact tick positions, missing labels and every saved MAE."""
    path = ROOT / str(start)
    data = pl.read_parquet(path / "data.parquet")
    fold = raw.filter(pl.col("date_id").is_between(start - 120, start + 29))
    training = fold.filter(pl.col("date_id") < start, pl.col("target").is_finite())
    valid = fold.filter(pl.col("date_id") >= start)
    assert data["split"].head(training.height).eq("train").all()
    assert data["split"].slice(training.height).eq("validation").all()
    assert valid.height == 330000
    expected = pl.concat([training, valid])
    assert data.select(ORDER).equals(expected.select(ORDER))
    np.testing.assert_array_equal(data["target"].to_numpy(), expected["target"].to_numpy())
    positions = (
        ((expected["date_id"] - start + 120) * 55 + expected["seconds_in_bucket"] // 10) * 200
        + expected["stock_id"]
    ).to_numpy()
    np.testing.assert_array_equal(np.load(path / "ids.npy"), positions)
    assert np.all(np.diff(positions) > 0)
    np.testing.assert_array_equal(positions[training.height :], np.arange(1320000, 1650000))
    weights = data["index_weight"].slice(training.height).to_numpy().reshape(-1, 200)
    np.testing.assert_allclose(weights.sum(1), 1, rtol=0, atol=1e-10)
    y = valid["target"].to_numpy()
    eligible = np.isfinite(y)
    errors, centers = [], []
    runs = sorted(SCORE.glob(f"{start}_*.json"))
    for file in runs:
        meta = json.loads(file.read_text())
        assert meta["n"] == training.height and meta["valid"] == eligible.sum()
        for epoch, mae in meta["mae"].items():
            x = np.load(file.with_name(f"{file.stem}_{epoch}.npy"))
            assert x.shape == y.shape and np.isfinite(x).all()
            errors.append(abs(np.mean(abs(y[eligible] - x[eligible])) - mae))
            centers.append(np.abs((x.reshape(-1, 200) * weights).sum(1)).max())
    assert max(errors) < 1e-9 and max(centers) < 1e-5
    return dict(
        start=start,
        train=training.height,
        visible=valid.height,
        labels=int(eligible.sum()),
        fits=len(runs),
        checkpoints=len(errors),
        max_mae_error=max(errors),
        max_abs_basket_mean=max(centers),
    )


def diagnostics(start, raw, choice):
    """Score the same three TCN seeds before and after combining them with the tree."""
    data = pl.read_parquet(ROOT / str(start) / "data.parquet").filter(
        pl.col("split") == "validation"
    )
    y = raw.filter(pl.col("date_id").is_between(start, start + 29))["target"].to_numpy()
    tree, original = archive(start)
    wide = center(data["baseline"].to_numpy(), data["index_weight"].to_numpy())
    preds = dict(original=original, tree=tree, wide=wide, scaled_tree=0.75 * tree)
    for name, key in (("a2", ("A", 2)), ("a4", ("A", 4)), ("a5", ("A", 5)), ("tuned", choice)):
        seeds = [prediction(start, "tcn", key, "clean", k).astype(float) for k in SEEDS]
        net = np.mean(seeds, 0)
        preds[f"net_{name}"] = net
        preds[name] = 0.75 * tree + 0.25 * net
        if name == "a5":
            for seed, x in zip(SEEDS, seeds, strict=True):
                preds[f"blend_{seed}"] = 0.75 * tree + 0.25 * x
    assert all(np.isfinite(p).all() for p in preds.values())
    scored = data.select("date_id", "seconds_in_bucket").with_columns(
        pl.lit(start).alias("start"),
        *(pl.Series(k, abs(y - p), nan_to_null=True) for k, p in preds.items()),
    )
    daily = (
        scored.group_by("start", "date_id")
        .agg(pl.col("original").count().alias("labels"), pl.col(list(preds)).mean())
        .sort("date_id")
        .with_columns(gain=pl.col("original") - pl.col("a5"))
    )
    phases = (
        scored.with_columns(
            phase=pl.when(pl.col("seconds_in_bucket") < 300)
            .then(pl.lit("0-290"))
            .when(pl.col("seconds_in_bucket") < 490)
            .then(pl.lit("300-480"))
            .otherwise(pl.lit("490-540"))
        )
        .group_by("start", "phase")
        .agg(
            pl.col("original").count().alias("labels"),
            pl.col("original", "a5", "tuned", "tree", "wide").mean(),
        )
        .sort("phase")
        .with_columns(gain=pl.col("original") - pl.col("a5"))
    )
    checks = [
        dict(start=start, control=k, **compare(preds[k], preds["a5"], y))
        for k in ("original", "wide", "tree", "scaled_tree", "a2", "a4", "tuned")
    ]
    return daily, phases, pl.DataFrame(checks)


def main():
    raw = (
        pl.scan_csv(RAW, schema_overrides={"target": pl.Float64})
        .select(*ORDER, pl.col("target").fill_nan(None))
        .filter(pl.col("date_id").is_between(FOLDS[0] - 120, LATER + 29))
        .sort(ORDER)
        .collect()
    )
    assert ((raw["seconds_in_bucket"] % 10) == 0).all()
    audit = pl.DataFrame([verify(s, raw) for s in DATES])
    assert audit["fits"].sum() == 181 and audit["checkpoints"].sum() == 465
    choices = lock()["tcn"]
    parts = [diagnostics(s, raw, choices[str(s)]) for s in DATES]
    audit.write_csv(PUBLIC / "verification.csv")
    for name, frames in zip(("daily", "phases", "controls"), zip(*parts, strict=True), strict=True):
        pl.concat(frames).write_csv(PUBLIC / f"{name}.csv", float_precision=10)
    print(audit)


if __name__ == "__main__":
    main()
