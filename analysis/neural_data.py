"""Join the complete research inventory and build the like-for-like tree comparator."""

import argparse
import json
from time import perf_counter

import numpy as np
import polars as pl

from analysis.auction_states import STATES
from analysis.index_history import STORE
from analysis.index_screen import Evaluation, sample
from analysis.neural_extras import PUBLIC, ROOT, align
from analysis.optiver_catboost import (
    WIDE,
    build_model,
    cat_pool,
    fold_path,
    write_json,
    write_parquet,
)
from analysis.synthetic_index import FOLDS, KEYS, OUT, TEST_DAYS, TRAIN_DAYS
from analysis.target_history import ROOT as TARGET


def forecast_dependent(name: str) -> bool:
    if name.startswith("f14_proxy_"):
        return False
    if name.startswith(("25_", "f00_base_prediction", "f16_residual_")):
        return True
    return name.startswith(tuple(f"f{i:02}_" for i in (11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 25)))


def exclude_from_clean(name: str) -> bool:
    # Keep comparisons at the block level, including duplicate controls within a block.
    return forecast_dependent(name) or name.startswith(("f00_", "f14_proxy_"))


def category(name: str) -> bool:
    return name == "stock_id" or name in STATES or "_C_" in name or name.startswith("bin_")


def matrix(start: int, *, workspace=None) -> pl.DataFrame:
    base = pl.read_parquet(fold_path(workspace or OUT, start))
    keys = base.select(KEYS)
    order = sample(start, folder=workspace or OUT)
    if not order.select(KEYS).equals(keys):
        raise ValueError("The forecast sample and the wide fold disagree")
    extra = pl.read_parquet((workspace or ROOT) / f"extras_{start}.parquet")
    if not extra.select(KEYS).equals(keys):
        raise ValueError("Unaligned column transforms")
    path = (workspace or STORE) / str(start)
    recipes = json.loads((path / "recipes.json").read_text("utf8"))
    blocks = [pl.read_parquet(path / f"block_{i:02}.parquet") for i in range(1, 26)]
    idx = pl.concat(blocks, how="horizontal")
    names = {name for fields in recipes.values() for cols in fields.values() for name in cols}
    if set(idx.columns) != names or not np.allclose(idx["01_main_N_weight"], base["index_weight"]):
        raise ValueError("Stale index recipes")
    np.testing.assert_allclose(
        idx["08_local_N_pressure"].to_numpy(),
        base["signed_auction_share"].to_numpy(),
        equal_nan=True,
    )
    hist = align(
        keys,
        pl.concat(
            [
                pl.read_parquet(TARGET / f"features_{s}.parquet")
                for s in range(start - TRAIN_DAYS, start + TEST_DAYS, TEST_DAYS)
            ]
        ),
    )
    if not np.array_equal(
        hist["f00_base_prediction"].to_numpy(), order["baseline"].cast(pl.Float32).to_numpy()
    ):
        raise ValueError("Historical predictions out of sequence")
    other = base.select([name for name in base.columns if name.startswith(("equal_", "index_"))])
    groups = {
        "wide": base.select(WIDE),
        "benchmark": other,
        "eda": extra.drop(KEYS),
        "catalogue": idx,
        "history": hist.drop(KEYS),
    }
    inputs = pl.concat(list(groups.values()), how="horizontal")
    if set(inputs.columns) & {"date_id", "target", "row_id", "time_id", "train_weight", "split"}:
        raise ValueError("Forbidden input")
    report = pl.DataFrame(
        [
            dict(
                name=k,
                source=src,
                kind="nominal" if category(k) else "numeric",
                uses_catboost=forecast_dependent(k),
                excluded_from_clean=exclude_from_clean(k),
            )
            for src, g in groups.items()
            for k in g.columns
        ]
    )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    manifest = PUBLIC / "inputs.csv"
    if start == FOLDS[0] and workspace is None:
        report.write_csv(manifest)
    elif not pl.read_csv(manifest).equals(report):
        raise ValueError("Features changed across windows")
    return inputs


def tree(start: int, device: str) -> None:
    ev = Evaluation(start)
    frame = matrix(start)
    print(start, "assembled", frame.shape, flush=True)
    names = tuple(frame.columns)
    cats = tuple(s for s in names if category(s))
    data = frame.hstack(sample(start).select("target", "train_weight"))
    train = cat_pool(data.head(ev.n), names, 6, training=True, categories=cats)
    valid = cat_pool(data.slice(ev.n), names, 6, training=False, categories=cats)
    model = build_model(device, 6, 2400, 7, verbose=600)
    now = perf_counter()
    model.fit(train, use_best_model=False)
    pred = np.asarray(model.predict(valid, thread_count=6))
    if not np.isfinite(pred).all() or model.tree_count_ != 2400:
        raise ValueError("Invalid full tree fit")
    out = sample(start).slice(ev.n).select(KEYS).with_columns(pl.Series("prediction", pred))
    write_parquet(ROOT / f"tree_{start}.parquet", out)
    write_json(
        ROOT / f"tree_{start}.json",
        dict(seconds=perf_counter() - now, inputs=len(names), categories=len(cats)),
    )
    print(
        start, "full CatBoost centered gain", ev.score(pred)["centered"] / sum(ev.rows), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["CPU", "GPU"], default="CPU")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for start in FOLDS:
        if args.resume and (ROOT / f"tree_{start}.json").exists():
            continue
        tree(start, args.device)
