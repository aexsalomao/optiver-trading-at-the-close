"""Paired full-history CatBoost subset swaps on the same encoded archive."""

import argparse
import gc
import json
import time

import numpy as np
import polars as pl

from analysis.optiver_catboost import build_model, cat_pool
from analysis.selection_data import CLEAN, IDS, NAMES, NOM, NUM, ORIGINS, Data, fixed


def policy(data: Data) -> dict[str, list[int]]:
    r = pl.read_csv(data.out / "ranks.csv").sort("id")
    assert r["name"].to_list() == NAMES
    use = r["unique_train"].to_numpy()
    top = IDS[np.argsort(-r["tree"].to_numpy(), kind="stable")]
    clean = top[use[top] & CLEAN[top]]
    return {
        "wide": list(range(101)),
        "tree": fixed(clean, 101),
        "stacked": fixed(top[use[top]], 101),
        "plus": fixed([*range(101), *clean], 150),
        "random0": fixed(np.random.default_rng(941).permutation(NUM[(NUM >= 2) & CLEAN[NUM]]), 101),
    }


def fit(data: Data, name: str, cols: list[int], device: str) -> None:
    file = data.out / f"cb_{name}.json"
    if file.exists():
        return
    tic = time.perf_counter()
    labels = tuple(NAMES[j] for j in cols)
    cats = tuple(NAMES[j] for j in cols if NOM[j])
    v = data.get(np.arange(len(data.y)), np.array(cols))
    frame = pl.DataFrame(v, schema=list(labels), orient="row")
    train = frame.head(data.n).hstack(data.frame.head(data.n).select("target", "train_weight"))
    model = build_model(device, 4, 128, 6, verbose=False)
    train_pool = cat_pool(train, labels, 4, training=True, categories=cats)
    model.fit(train_pool, use_best_model=False)
    valid = cat_pool(frame.slice(data.n), labels, 4, training=False, categories=cats)
    data.save(f"cb_{name}", model.predict(valid, thread_count=4))
    score = np.nanmean(abs(np.load(data.out / f"cb_{name}.npy") - data.yval))
    secs = time.perf_counter() - tic
    file.write_text(
        json.dumps(dict(name=name, items=cols, seconds=secs, mae=score, n=data.n, device=device))
    )
    print(data.s, name, len(cols), round(score, 6), round(secs, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["GPU", "CPU"], default="GPU")
    parser.add_argument("--keep", nargs="+")
    args = parser.parse_args()
    for s in ORIGINS:
        data = Data(s)
        while not (data.out / "ranks.csv").is_file():
            time.sleep(8)
        for name, cols in policy(data).items():
            if not args.keep or name in args.keep:
                fit(data, name, cols, args.device)
                gc.collect()
        del data
