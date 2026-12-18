"""Add frozen temporal states to the existing 101-field, 128-iteration CatBoost control."""

import argparse
import gc
import time

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from threadpoolctl import threadpool_limits

from analysis.jepa_data import DAYS, FOLDS, OUT, ROOT, Panel
from analysis.jepa_models import D, Encoder
from analysis.jepa_train import SEED
from analysis.optiver_catboost import WIDE, build_model, cat_pool
from analysis.outlier_inventory import LOCAL


def state(panel: Panel, task: str) -> pl.DataFrame:
    torch.manual_seed(SEED)
    net = Encoder("tcn", panel.width)
    if task == "future":
        weights = OUT / str(panel.start) / str(SEED) / "13_tcn_future.pt"
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["encoder"])
    net.eval()
    with torch.inference_mode():
        encoded = torch.cat([net(*panel.day(d), panel.graph)[0] for d in range(DAYS)])
    loc = np.load(ROOT / str(panel.start) / "ids.npy")
    z = encoded.reshape(-1, D).numpy()[loc]
    assert np.isfinite(z).all()
    return pl.DataFrame(z, schema=[f"state_{i}" for i in range(D)], orient="row")


def fit(panel: Panel, task: str, threads: int) -> None:
    start = time.perf_counter()
    s = panel.start
    out = OUT / str(s) / str(SEED) / f"tree_{task}.npy"
    if out.exists():
        return
    source = pl.read_parquet(LOCAL / str(s) / "wide.parquet")
    ref = pl.read_parquet(ROOT / str(s) / "data.parquet")
    assert tuple(source.columns) == WIDE
    assert source.select("stock_id", "seconds_in_bucket").equals(
        ref.select("stock_id", "seconds_in_bucket")
    )
    frame = source.hstack(state(panel, task))
    names = tuple(frame.columns)
    n = panel.n
    train = frame.head(n).hstack(ref.head(n).select("target", "train_weight"))
    model = build_model("CPU", threads, 128, 6, verbose=False)
    model.fit(cat_pool(train, names, threads, training=True), use_best_model=False)
    p = model.predict(
        cat_pool(frame.slice(n), names, threads, training=False), thread_count=threads
    )
    a = p.reshape(panel.mass.shape)
    pred = (a - (a * panel.mass).sum(1, keepdims=True)).ravel().astype(np.float32)
    assert np.isfinite(pred).all()
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, pred)
    tmp.replace(out)
    print(
        s,
        task,
        round(float(np.nanmean(abs(panel.yval - pred))), 7),
        round(time.perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        for s in FOLDS:
            while args.wait and not (OUT / str(s) / str(SEED) / "13_tcn_future.json").exists():
                time.sleep(10)
            data = Panel(s, 13, "cpu")
            for variant in ("future", "scratch"):
                fit(data, variant, args.threads)
                gc.collect()
            del data
