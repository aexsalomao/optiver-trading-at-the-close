"""Fold-only normalization and exact-grid context for neural auction models."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_grid import HISTORY, SHAPE, STOCKS, TICKS, positions
from analysis.index_screen import sample
from analysis.neural_data import category, exclude_from_clean, matrix
from analysis.neural_extras import ROOT
from analysis.optiver_catboost import WIDE, write_json
from analysis.synthetic_index import DATA, FOLDS, KEYS, TEST_DAYS, TRAIN_DAYS

CHANNELS = [
    "signed_auction_share",
    "book_pressure",
    "wap_return_10s",
    "reference_gap",
    "spread_bps",
    "log_depth",
    "matched_growth",
]
SIZE = {"bid_size", "ask_size", "imbalance_size", "matched_size", "signed_imbalance"}
FIT = 250000


def normalize(values: np.ndarray, history: int) -> tuple[np.ndarray, np.ndarray]:
    """Training means and scales only. Explicit masks distinguish missing from zero."""
    finite = np.isfinite(values)
    clean = np.where(finite, values, 0.0)
    seen = finite[:history].sum(axis=0).clip(min=1)
    mu = clean[:history].sum(axis=0, dtype=np.float64) / seen
    z = np.where(finite, clean - mu, 0.0)
    scale = np.sqrt(np.square(z[:history]).sum(axis=0) / seen)
    return (z / np.maximum(scale, 1e-8)).clip(-6, 6).astype(np.float16), ~finite


def graph(r: np.ndarray, degree: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-complete return correlations. Exclude own stock and weak support."""
    market = np.nansum(r, axis=1, keepdims=True) / np.isfinite(r).sum(axis=1, keepdims=True).clip(
        min=1
    )
    z = np.nan_to_num(r - market).astype(float)
    ok = np.isfinite(r).astype(float)
    n = ok.T @ ok
    sums = z.T @ ok
    cov = z.T @ z - sums * sums.T / n.clip(min=1)
    ss = (z * z).T @ ok - sums**2 / n.clip(min=1)
    corr = cov / np.sqrt((ss * ss.T).clip(min=1e-12))
    corr[n < 1000] = 0
    np.fill_diagonal(corr, 0.0)
    peers = np.argsort(-abs(corr), axis=1)[:, :degree]
    weights = np.take_along_axis(corr, peers, axis=1)
    return peers, weights.astype(np.float32)


def context(path: Path, start: int) -> None:
    frame = (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1))
        .select(*KEYS, *CHANNELS)
        .collect()
    )
    loc = positions(frame, start)
    raw = np.full((*SHAPE, len(CHANNELS)), np.nan, dtype=np.float32)
    raw.reshape(-1, len(CHANNELS))[loc] = frame.select(CHANNELS).to_numpy()
    present = np.zeros(SHAPE, dtype=bool)
    present.flat[loc] = True
    if not present[HISTORY:].all():
        raise ValueError("Evaluation stocks missing")
    panels = present.reshape(-1, TICKS, STOCKS)
    if not (panels == panels[:, :1]).all():
        raise ValueError("Interior gap requires a masked recurrent state.")
    peers, w = graph(raw[:HISTORY, :, 2])
    norm, miss = normalize(raw.reshape(-1, len(CHANNELS)), HISTORY * STOCKS)
    ctx = np.column_stack([norm, miss, present.ravel()]).astype(np.float16)
    ctx[~present.ravel()] = 0
    np.save(path / "context.npy", ctx.reshape(*SHAPE, -1))
    np.save(path / "edges.npy", peers)
    np.save(path / "weights.npy", w)
    print(start, "context and graph", int((w == 0).sum()), "unsupported links", flush=True)


def prepare(start: int) -> None:
    path = ROOT / str(start)
    path.mkdir(parents=True, exist_ok=True)
    context(path, start)
    ref = sample(start)
    ids = positions(ref, start)
    if np.any(ids[:FIT] >= HISTORY * STOCKS) or not np.array_equal(
        ids[FIT:], np.arange(HISTORY * STOCKS, SHAPE[0] * STOCKS)
    ):
        raise ValueError("Forecast order")
    np.save(path / "ids.npy", ids)
    frame = matrix(start)
    parts = [[], [], []]
    cats = [[], [], []]
    levels = [0]
    offset = 1
    info = {}
    for j, label in enumerate(("wide", "independent", "forecast")):
        names = [
            k for k in frame.columns if (0 if k in WIDE else 2 if exclude_from_clean(k) else 1) == j
        ]
        numbers = [k for k in names if not category(k)]
        codes = [k for k in names if category(k) and k != "stock_id"]
        for begin in range(0, len(numbers), 20):
            keys = numbers[begin : begin + 20]
            raw = frame.select(keys).to_numpy().astype(np.float32)
            for i, k in enumerate(keys):
                if k in SIZE:
                    raw[:, i] = np.sign(raw[:, i]) * np.log1p(abs(raw[:, i]))
            z, m = normalize(raw, FIT)
            parts[j].append(z)
            if m[:FIT].any():
                parts[j].append(m[:, m[:FIT].any(axis=0)].astype(np.float16))
        for name in codes:
            a = frame[name].fill_null(-1).to_numpy()
            learn = np.unique(a[:FIT])
            code = np.searchsorted(learn, a)
            seen = learn[code.clip(max=len(learn) - 1)] == a
            cats[j].append(np.where(seen, offset + code, 0).astype(np.int16))
            offset += len(learn)
            if offset >= 32767:
                raise ValueError("Category integer overflow")
        levels.append(offset)
        info[label] = dict(
            numeric=sum(a.shape[1] for a in parts[j]), categorical=len(codes), fields=len(names)
        )
    del frame
    for kind, groups in (("x", parts), ("c", cats)):
        arrays = [a for group in groups for a in group]
        # Store in row order for fast transfer into GPU memory.
        np.save(path / f"{kind}.npy", np.ascontiguousarray(np.column_stack(arrays)))
        for group in groups:
            group.clear()
    info["levels"] = levels
    write_json(path / "ready.json", info)
    print(start, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2, user_api="blas"):
        for s in FOLDS:
            if args.resume and (ROOT / str(s) / "ready.json").exists():
                continue
            prepare(s)
