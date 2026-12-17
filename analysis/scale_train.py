"""GPU learning curves. Cache forecasts by configuration, never reuse a different cohort."""

import argparse
import gc
import json
from time import perf_counter

import numpy as np
import pandas as pd
import polars as pl
from catboost import Pool

from analysis.optiver_catboost import build_model, write_json
from analysis.scale_data import ARMS, FINAL, FOLDS, ROOT, balance, basket, cohort, positions
from analysis.synthetic_index import OUT

MODELS = ROOT / "bundle"
TREE_STEPS = (600, 1200, 1800, 2400, 3200, 4000, 4800)
FAST_STEPS = (*TREE_STEPS, 5600, 6400)


class Panel:
    def __init__(self):
        self.cols = json.loads((ROOT / "columns.json").read_text())
        self.x = np.load(ROOT / "x.npy", mmap_mode="r")
        f = pl.read_parquet(ROOT / "keys.parquet")
        self.ids = positions(f)
        self.day = f["date_id"].to_numpy()
        self.stock = f["stock_id"].to_numpy()
        self.phase = f["auction_phase"].to_numpy()
        self.y = f["target"].to_numpy()
        assert len(self.y) == len(self.x) and len(self.cols) == self.x.shape[1]

    def split(self, start, arm):
        if arm == "control":
            old = pl.read_parquet(
                OUT / f"fold_{start}.parquet",
                columns=["stock_id", "date_id", "seconds_in_bucket", "split"],
            ).filter(pl.col("split") == "train")
            ids = positions(old)
            fit = np.searchsorted(self.ids, ids)
            assert np.array_equal(self.ids[fit], ids) and len(fit) == 250000
            fit = np.sort(fit)
        else:
            fit = cohort(self.day, self.y, start, arm)
        assert np.isfinite(self.y[fit]).all() and self.day[fit].max() < start
        test = np.flatnonzero((self.day >= start) & (self.day < start + 30))
        if start == FINAL:
            assert arm == "all" and not len(test) and len(fit) == np.isfinite(self.y).sum()
        else:
            assert np.array_equal(self.ids[test], np.arange(start * 11000, (start + 30) * 11000))
        wt = balance(self.stock[fit], self.phase[fit])
        return fit, test, wt

    def pool(self, rows, w=None):
        x = pd.DataFrame(np.asfortranarray(self.x[rows]), columns=self.cols)
        x["stock_id"] = self.stock[rows]
        return Pool(
            x,
            label=self.y[rows] if w is not None else None,
            weight=w,
            cat_features=["stock_id"],
            thread_count=5,
        )


def record(panel, test, pred, start, prefix, step):
    raw = np.asarray(pred).reshape(-1, 200).astype(np.float64)
    assert len(raw) == 1650 and np.isfinite(raw).all()
    adj = (raw - (raw @ basket(start))[:, None]).ravel().astype(np.float32)
    np.save(ROOT / f"{prefix}_{step}.npy", adj)
    mae = float(np.nanmean(np.abs(panel.y[test] - adj)))
    print(prefix, step, round(mae, 7), flush=True)
    return mae


def tree(p, start, arm, depth=7, trees=0, fast=False):
    name = f"fast{depth}" if fast else f"tree{depth}"
    prefix = f"{name}_{start}_{arm}"
    result = ROOT / (prefix + ".json")
    if result.exists() and start != FINAL:
        return
    steps = FAST_STEPS if fast else (TREE_STEPS if arm == "all" else TREE_STEPS[:4])
    begin = perf_counter()
    fit, test, wt = p.split(start, arm)
    print("fitting", prefix, len(fit), flush=True)
    train = p.pool(fit, wt)
    reg = build_model("GPU", 5, trees or steps[-1], depth, verbose=600)
    if fast:
        reg.set_params(learning_rate=0.12)
    reg.fit(train, use_best_model=False)
    del train
    elapsed = perf_counter() - begin
    loss = {}
    if start == FINAL:
        reg.save_model(str(ROOT / "fast7.cbm" if fast else MODELS / "scaled.cbm"))
    else:
        va = p.pool(test)
        for step in steps:
            pred = reg.predict(va, ntree_end=step, thread_count=5)
            loss[step] = record(p, test, pred, start, prefix, step)
    write_json(result, dict(n=len(fit), seconds=elapsed, steps=reg.tree_count_, loss=loss))
    print("done", prefix, round(elapsed, 1), "s", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["control", "all", *list(ARMS)[:-2]])
    parser.add_argument("--starts", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--depth", type=int, default=7)
    parser.add_argument("--trees", type=int, default=0)
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)
    p = Panel()
    for arm in args.arms:
        for start in args.starts:
            tree(p, start, arm, args.depth, args.trees)
            gc.collect()


if __name__ == "__main__":
    main()
