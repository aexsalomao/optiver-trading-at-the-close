"""Refit the primary CatBoost blocks and isolate the lead-lag follow-up."""

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl

from analysis.index_history import STORE
from analysis.index_screen import Evaluation
from analysis.optiver_catboost import (
    WIDE,
    build_model,
    cat_pool,
    fold_path,
    write_json,
    write_parquet,
)
from analysis.synthetic_index import FOLDS, KEYS, OUT


def refit(start: int, device: str, resume: bool) -> None:
    folder = STORE / str(start)
    recipes = json.loads((folder / "recipes.json").read_text(encoding="utf8"))
    base = pl.read_parquet(fold_path(OUT, start))
    ev = Evaluation(start)
    for label in ("joint_N", "joint_C", "joint_NC", "lead_N"):
        mode = label.split("_")[1]
        directions = (20,) if label == "lead_N" else range(1, 26)
        filename = folder / f"{label}.json"
        if resume and filename.exists():
            continue
        extras = []
        for i in directions:
            block = recipes[f"{i:02}_main"]
            names = [name for kind in mode for name in block[kind]]
            extras.append(pl.read_parquet(folder / f"block_{i:02}.parquet", columns=names))
        features = pl.concat(extras, how="horizontal")
        data = base.hstack(features)
        cols = (*WIDE, *features.columns)
        cats = ("stock_id", *(name for name in features.columns if "_C_" in name))
        train = cat_pool(data.head(ev.n), cols, 6, training=True, categories=cats)
        valid = cat_pool(data.slice(ev.n), cols, 6, training=False, categories=cats)
        model = build_model(device, 6, 2400, 7, verbose=False)
        then = perf_counter()
        model.fit(train, use_best_model=False)
        if model.tree_count_ != 2400:
            raise ValueError("Incomplete fit.")
        duration = perf_counter() - then
        pred = np.asarray(model.predict(valid, thread_count=6))
        score = ev.score(pred)
        score.update(width=features.width, seconds=duration)
        write_parquet(
            folder / f"{label}.parquet",
            data.slice(ev.n).select(KEYS).with_columns(pl.Series("prediction", pred)),
        )
        write_json(filename, score)
        print(
            f"{start} {label} {len(cols)} inputs, {duration:.1f}s, "
            f"gain {sum(score['gains']) / sum(ev.rows):+.7f}",
            flush=True,
        )
        del data, features, train, valid, model, extras


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("GPU", "CPU"), default="CPU")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for start in FOLDS:
        refit(start, args.device, args.resume)
