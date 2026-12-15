"""Build direct and raw-return predictions from strictly preceding dates."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.optiver_catboost import WIDE, build_model, cat_pool, prepare_fold, write_parquet
from analysis.synthetic_index import (
    DATA,
    FOLDS,
    KEYS,
    OUT,
    TEST_DAYS,
    TIME,
    TRAIN_DAYS,
    fold_path,
    observed_returns,
    read_raw,
)

STORE = OUT / "catalog"
PUBLIC = Path("docs/wiki/assets/synthetic-index/catalog")
STARTS = range(FOLDS[0] - TRAIN_DAYS, FOLDS[-1] + TEST_DAYS, TEST_DAYS)
C = pl.col


def predict(train: pl.DataFrame, valid: pl.DataFrame, trees: int, device: str) -> pl.Series:
    model = build_model(device, 6, trees, 7, verbose=False)
    model.fit(cat_pool(train, WIDE, 6, training=True), use_best_model=False)
    values = model.predict(cat_pool(valid, WIDE, 6, training=False), thread_count=6)
    if not np.isfinite(values).all() or model.tree_count_ != trees:
        raise ValueError("Invalid auxiliary model.")
    return pl.Series(values)


def history(start: int, returns: pl.DataFrame, device: str) -> None:
    if start in FOLDS:
        frame = pl.read_parquet(fold_path(OUT, start))
    else:
        frame, _ = prepare_fold(DATA / "snapshots.parquet", start, all_validation=True)
    train = frame.filter(C("split") == "train")
    valid = frame.filter(C("split") == "validation")
    if train.filter(C("date_id") >= start).height or valid["date_id"].min() != start:
        raise ValueError("Forecast history overlaps its training dates.")
    result = valid.select(*KEYS, "target")
    if start in FOLDS:
        saved = pl.read_parquet(OUT / f"predictions_{start}.parquet")
        if not saved.select(result.columns).equals(result):
            raise ValueError("Baseline rows changed.")
        baseline = saved["baseline"]
    else:
        baseline = predict(train, valid, 2400, device)
    # Identical rows, capacity and forecast endpoints for the two auxiliary models.
    eligible = train.join(returns, on=KEYS, how="inner", validate="1:1", maintain_order="left")
    here = valid.filter(C(TIME) <= 480)
    if eligible.filter(C(TIME) > 480).height:
        raise ValueError("Unexpected observable horizon.")
    raw = predict(eligible.with_columns(C("r").alias("target")), here, 900, device)
    direct = predict(eligible, here, 900, device)
    predictions = here.select(KEYS).with_columns(raw=raw, direct=direct)
    result = result.with_columns(baseline=baseline).join(
        predictions, on=KEYS, how="left", maintain_order="left", validate="1:1"
    )
    write_parquet(STORE / f"oof_{start}.parquet", result)
    print(
        f"Days {start}-{start + 29}, {train.height} baseline rows, {eligible.height} paired.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    STORE.mkdir(parents=True, exist_ok=True)
    returns = observed_returns(read_raw()).select(*KEYS, "r")
    with threadpool_limits(limits=1, user_api="blas"):
        for start in STARTS:
            if not args.resume or not (STORE / f"oof_{start}.parquet").exists():
                history(start, returns, args.device)


if __name__ == "__main__":
    main()
