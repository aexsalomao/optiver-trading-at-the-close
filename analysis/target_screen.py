"""Evaluate target history against matched price and forecast controls on forward days."""

import argparse

import lightgbm as lgb
import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_screen import PARAMS, Evaluation, center, sample
from analysis.optiver_catboost import write_json
from analysis.synthetic_index import FOLDS, KEYS, TEST_DAYS, TRAIN_DAYS
from analysis.target_history import ROOT


def designs(data: pl.DataFrame) -> dict[str, list[str]]:
    inputs = [c for c in data.columns if c.startswith("f00_base_")]
    if len(inputs) != 6:
        raise ValueError("Missing control inputs")
    plans = {"control": inputs, "joint": inputs.copy()}
    for c in data.columns:
        if not c.startswith("f") or c in inputs:
            continue
        number, variant, _ = c[1:].split("_", 2)
        plans.setdefault(f"{number}_{variant}", inputs.copy()).append(c)
        if variant == "main":
            plans["joint"].append(c)
    plans["09_pair"] = [*inputs, "f09_main_last", "f09_main_previous"]
    plans["11_prior"] = [*inputs, "f11_main_old"]
    plans["14_error"] = [*inputs, "f14_main_error"]
    plans["14_return"] = [*inputs, "f09_main_last"]
    return plans


def follow_up(data: pl.DataFrame) -> dict[str, list[str]]:
    base = [c for c in data.columns if c.startswith("f00_base_")]
    median = ["f21_main_median", "f21_main_miss"]
    shape = ["f21_main_width", "f21_main_skew"]
    return {
        "21_median": [*base, *median],
        "21_shape": [*base, *shape],
        "21_direction": [*base, *median, "f20_main_direction"],
        "paired": [*base, *[c for c in data.columns if c.startswith(("f20_main_", "f21_main_"))]],
    }


def score(ev: Evaluation, p: np.ndarray) -> dict:
    out = ev.score(p)
    diff = ev.center_error - np.abs(ev.y - center(p, ev.w))
    out["daily"] = np.bincount(ev.day[ev.ok], weights=diff[ev.ok]).tolist()
    for name, mask in ev.groups.items():
        out["center_" + name] = float(np.nansum(diff[mask]))
    return out


def run(start: int, resume: bool, extra: bool) -> None:
    path = ROOT / (f"follow_{start}.json" if extra else f"loss_{start}.json")
    if resume and path.exists():
        return
    ev = Evaluation(start)
    cols = None
    if extra:
        schema = pl.read_parquet_schema(ROOT / f"features_{start}.parquet")
        cols = [*KEYS, *[c for c in schema if c.startswith(("f00_", "f20_main_", "f21_main_"))]]
    x = pl.concat(
        [
            pl.read_parquet(ROOT / f"features_{s}.parquet", columns=cols)
            for s in range(start - TRAIN_DAYS, start + TEST_DAYS, TEST_DAYS)
        ]
    )
    data = (
        sample(start)
        .select(*KEYS, "baseline")
        .join(x, on=KEYS, how="left", maintain_order="left", validate="1:1")
    )
    del x
    if not np.array_equal(
        data["baseline"].to_numpy().astype("float32"), data["f00_base_prediction"].to_numpy()
    ):
        raise ValueError("Forecast alignment error")
    n = ev.n
    if not np.isfinite(ev.residual).all():
        raise ValueError("Unobserved training outcome")
    results = {}
    plans = follow_up(data) if extra else designs(data)
    for i, (tag, names) in enumerate(plans.items()):
        arr = data.select(names).to_numpy()
        ds = lgb.Dataset(arr[:n], label=ev.residual, weight=ev.weights)
        model = lgb.train(PARAMS, ds, num_boost_round=12)

        def predict(x: np.ndarray, model=model) -> np.ndarray:
            return ev.baseline + np.asarray(model.predict(x, num_threads=6))

        out = score(ev, predict(arr[n:]))
        out["splits"] = int(model.feature_importance()[6:].sum())
        out["added"] = len(names) - 6
        results[tag] = out
        if tag in ("25_main", "03_main"):
            frozen = arr[n:].copy()
            frozen[:, 6:8] = np.tile(frozen[:200, 6:8], (len(frozen) // 200, 1))
            if tag == "25_main":
                frozen[:, 8] = frozen[:, 6] + frozen[:, 7] * frozen[:, 0]
            results[tag[:2] + "_frozen"] = score(ev, predict(frozen))
        if i % 10 == 0:
            print(f"{start} test {i} {tag}", flush=True)
    if not extra:
        d = data["f25_main_adjustment"][n:].to_numpy()
        for name, alpha in (("direct", 1.0), ("half", 0.5)):
            results["25_" + name] = score(ev, ev.baseline + alpha * d)
    write_json(path, {"baseline": ev.baseline_stats(), "scores": results})
    print(f"{start} complete, {len(results)} designs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--starts", nargs="+", type=int, default=FOLDS)
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        for extra in (False, True):
            for s in args.starts:
                run(s, args.resume, extra)
