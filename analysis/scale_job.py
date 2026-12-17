"""Fit, select and refit the two model families independently in a private workspace."""

import argparse
import gc
import hashlib
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import polars as pl

from analysis.feature_eda_deepdive import load_data
from analysis.optiver_catboost import SEED, snapshot_archive, write_json
from analysis.scale_data import ARMS, FINAL, FOLDS, ROOT, build, positions
from analysis.scale_train import FAST_STEPS, MODELS, TREE_STEPS, Panel, tree
from analysis.synthetic_index import DATA, OUT, fit_index, full_panel, observed_returns


def prepare(path):
    DATA.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    raw = load_data(Path(path))
    print("polars", pl.__version__, "numpy", np.__version__, raw.shape, flush=True)
    ret = observed_returns(raw.filter(pl.col("date_id") >= 210))
    common = full_panel(ret)
    for start in (*FOLDS, 450):
        w = fit_index(common, start).weights.select("stock_id", "index_weight")
        w.write_parquet(OUT / f"weights_{start}.parquet")
    del ret, common
    blocks = []
    for a in range(0, 481, 30):
        part = snapshot_archive(raw.filter(pl.col("date_id").is_between(a, a + 29)))
        file = DATA / f"{a}.parquet"
        part.write_parquet(file)
        blocks.append(file)
    pl.scan_parquet(blocks).sink_parquet(DATA / "snapshots.parquet")
    del raw, part
    build()
    frame = pl.read_parquet(ROOT / "keys.parquet")
    for start in FOLDS:
        old = frame.filter(
            pl.col("date_id").is_between(start - 120, start - 1), pl.col("target").is_finite()
        ).sample(n=250000, seed=SEED + start)
        old.with_columns(pl.lit("train").alias("split")).write_parquet(
            OUT / f"fold_{start}.parquet"
        )
        print(
            "control hash",
            start,
            hashlib.sha256(np.sort(positions(old)).tobytes()).hexdigest(),
            flush=True,
        )
    MODELS.mkdir(exist_ok=True)


def forecast(model, start, arm, step, seeds=(2026, 2027, 2028)):
    labels = [model] if model != "tcn" else [f"tcn{s}" for s in seeds]
    return np.mean(
        [np.load(ROOT / f"{name}_{start}_{arm}_{step}.npy") for name in labels],
        axis=0,
        dtype=np.float64,
    )


def losses(panel, model, steps):
    sums = np.zeros((len(FOLDS), len(steps)))
    counts = []
    for i, start in enumerate(FOLDS):
        y = panel.y[(panel.day >= start) & (panel.day < start + 30)]
        counts.append(int(np.isfinite(y).sum()))
        for j, step in enumerate(steps):
            pred = forecast(model, start, "all", step)
            assert pred.shape == y.shape and np.isfinite(pred).all()
            sums[i, j] = np.nansum(abs(pred - y))
    return sums, np.array(counts)


def choose(panel, model, steps):
    sums, counts = losses(panel, model, steps)
    pooled = sums.sum(0) / counts.sum()
    best = steps[int(np.argmin(pooled))]
    print("selection", model, dict(zip(steps, pooled.tolist(), strict=True)), best, flush=True)
    write_json(
        ROOT / f"choice_{model}.json",
        dict(best=best, scores=dict(zip(steps, pooled.tolist(), strict=True))),
    )
    return best


def worker(model):
    p = Panel()
    if model == "fast7":
        for start in FOLDS:
            tree(p, start, "all", fast=True)
            gc.collect()
        selected = choose(p, model, FAST_STEPS)
        tree(p, FINAL, "all", trees=selected, fast=True)
        return
    if model == "tcn":
        import torch  # ty: ignore[import-not-found]

        from analysis.scale_tcn import SEEDS, STEPS, fit

        torch.set_num_threads(2)
        print("training", torch.__version__, torch.cuda.get_device_name(0), flush=True)
        steps = STEPS
    else:
        steps = TREE_STEPS
    for arm in ["all", "control", *(k for k in ARMS if k not in ("control", "all"))]:
        for start in FOLDS:
            if model == "tcn":
                fit(p, start, arm, SEEDS if arm == "all" else SEEDS[:1], 16 if arm == "all" else 5)
                torch.cuda.empty_cache()
            else:
                tree(p, start, arm)
            gc.collect()
        if arm == "all":
            selected = choose(p, model, steps)
            if model == "tcn":
                fit(p, FINAL, "all", SEEDS, selected)
                torch.cuda.empty_cache()
            else:
                tree(p, FINAL, "all", trees=selected)
            print("refit finished", model, selected, flush=True)


def export(destination):
    # No raw data. Preserve only run metrics, fitted parameters and validation forecasts.
    with ZipFile(destination, "w", ZIP_STORED) as z:
        for path in sorted(ROOT.glob("*.json")):
            z.write(path, path.name)
        for path in sorted(ROOT.glob("*_*.npy")):
            if "_all_" in path.name or path.stem.endswith(("_2400", "_5")):
                z.write(path, path.name)
        for path in sorted(MODELS.iterdir()):
            z.write(path, "bundle/" + path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", choices=["prepare", "tcn", "tree7", "fast7", "export"])
    parser.add_argument("--path")
    args = parser.parse_args()
    if args.job == "prepare":
        prepare(args.path)
    elif args.job == "export":
        export(args.path)
    else:
        worker(args.job)
