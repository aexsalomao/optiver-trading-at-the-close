"""Full CatBoost refits with all 25 primary families and a smaller follow-up."""

import argparse

import numpy as np
import polars as pl

from analysis.index_screen import Evaluation
from analysis.optiver_catboost import (
    WIDE,
    build_model,
    cat_pool,
    fold_path,
    write_json,
    write_parquet,
)
from analysis.synthetic_index import FOLDS, KEYS, OUT, TEST_DAYS, TRAIN_DAYS
from analysis.target_history import ROOT
from analysis.target_screen import score


def refit(start: int, device: str, resume: bool, tag: str) -> None:
    path = ROOT / f"{tag}_{start}.json"
    if resume and path.exists():
        return
    ev = Evaluation(start)
    cols = [
        name
        for name in pl.read_parquet_schema(ROOT / f"features_{start}.parquet")
        if "_main_" in name
    ]
    if tag == "compact":
        cols = [c for c in cols if c.startswith(("f20_", "f21_"))]
    extra = pl.concat(
        [
            pl.read_parquet(ROOT / f"features_{s}.parquet", columns=[*KEYS, *cols])
            for s in range(start - TRAIN_DAYS, start + TEST_DAYS, TEST_DAYS)
        ]
    )
    data = pl.read_parquet(fold_path(OUT, start)).join(
        extra, on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    if data[cols[0]].null_count():
        raise ValueError("Missing rows")
    names = (*WIDE, *cols)
    train = cat_pool(data.head(ev.n), names, 6, training=True)
    valid = cat_pool(data.slice(ev.n), names, 6, training=False)
    model = build_model(device, 6, 2400, 7, verbose=False)
    model.fit(train, use_best_model=False)
    if model.tree_count_ != 2400:
        raise ValueError("Truncated refit")
    p = np.asarray(model.predict(valid, thread_count=6))
    result = score(ev, p)
    result["added"] = len(cols)
    write_parquet(
        ROOT / f"{tag}_{start}.parquet",
        data.slice(ev.n).select(KEYS).with_columns(pl.Series("prediction", p)),
    )
    write_json(path, result)
    print(
        f"{start} {len(names)} features, centered gain {result['centered'] / sum(ev.rows):+.6f}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=("GPU", "CPU"), default="CPU")
    args = parser.parse_args()
    for tag in ("refit", "compact"):
        for start in FOLDS:
            refit(start, args.device, args.resume, tag)
