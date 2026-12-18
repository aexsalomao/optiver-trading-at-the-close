"""Independent all-label CatBoost checks on the original 101 input definitions."""

import argparse
import gc
from time import sleep

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.optiver_catboost import WIDE, build_model, cat_pool
from analysis.outlier_aux import RISKS
from analysis.outlier_balance import balanced
from analysis.outlier_common import KEY, XCOLS, Fold
from analysis.outlier_inventory import LOCAL, STARTS
from analysis.tune_panels import ROOT

ARMS = ("tree_base", "tree_y20", "tree_cap", "tree_risk", "tree_robust")


def fit(z, arm, threads, iters):
    if z.file(arm).is_file():
        return
    wide = pl.read_parquet(z.path / "wide.parquet")
    data = pl.read_parquet(ROOT / str(z.s) / "data.parquet")
    n = len(z.tr)
    assert wide.height == data.height and tuple(wide.columns) == WIDE
    for k in ("stock_id", "seconds_in_bucket", "wap"):
        np.testing.assert_array_equal(wide[k].to_numpy(), z.f[k].to_numpy()[z.keep])
    if arm == "tree_cap":
        limits = []
        for k in XCOLS:
            v = wide[k].head(n).drop_nulls()
            limits.append(pl.col(k).clip(v.quantile(0.001), v.quantile(0.999)))
        wide = wide.with_columns(limits)
    if arm in ("tree_robust", "tree_risk"):
        sig, _ = balanced(pl.read_parquet(z.path / "signals.parquet"), z.n)
        assert sig.select(KEY).equals(z.f.select(KEY))
        keys = (
            list(RISKS)
            if arm == "tree_risk"
            else [
                "balanced",
                "breadth",
                "severity",
                "run",
                "since",
                *[f"peer_huber_{j}" for j in range(4)],
            ]
        )
        wide = wide.hstack(sig.select(keys)[z.keep])
    names = tuple(wide.columns)
    train = wide.head(n).hstack(data.head(n).select("target", "train_weight"))
    if arm == "tree_y20":
        train = train.with_columns(pl.col("target").clip(-20, 20))
    model = build_model("CPU", threads, iters, 6, verbose=False)
    model.fit(cat_pool(train, names, threads, training=True), use_best_model=False)
    p = model.predict(cat_pool(wide.slice(n), names, threads, training=False), thread_count=threads)
    z.save(arm, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--dates", nargs="+", type=int, default=STARTS)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        for s in args.dates:
            while not all(
                (LOCAL / str(s) / name).exists() for name in ("signals.parquet", "wide.parquet")
            ):
                sleep(10)
            fold = Fold(s)
            for setting in args.arms:
                fit(fold, setting, args.threads, 128)
                gc.collect()
            del fold
