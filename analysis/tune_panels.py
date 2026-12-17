"""Rebuild the original neural panels for every labeled row, keeping legacy files intact."""

import argparse
import gc
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis import index_families as base
from analysis import index_learned as learned
from analysis import neural_extras, neural_panels
from analysis import synthetic_index as idx
from analysis.feature_eda_deepdive import load_data
from analysis.index_grid import HISTORY, Grid, positions
from analysis.index_screen import sample
from analysis.neural_data import category, exclude_from_clean, matrix
from analysis.neural_panels import SIZE, normalize
from analysis.optiver_catboost import WIDE, fold_path, prepare_fold, write_json, write_parquet

ROOT = Path("artifacts/neural-tuning")
FOLDS = (330, 360, 390, 420)
LATER = 450


def build_blocks(start, work):
    archive = idx.DATA / "snapshots.parquet"
    dates = pl.col("date_id").is_between(start - 120, start + 29)
    frame, stats = prepare_fold(archive, start, all_validation=True, train_rows=None)
    print(start, "wide", stats, flush=True)
    visible = (
        pl.scan_parquet(archive)
        .filter(dates)
        .select(*idx.KEYS, "wap_return_60s", *idx.SIGNALS[1:])
        .collect()
    )
    weights = pl.read_parquet(idx.OUT / f"weights_{start}.parquet")
    features = idx.market_features(visible, weights)
    wide = frame.join(features, on=idx.KEYS, how="left", validate="1:1", maintain_order="left")
    write_parquet(fold_path(work, start), wide)
    del wide, frame, features, visible
    raw = load_data(idx.RAW).filter(dates)
    assert (
        stats["train_rows"]
        == raw.filter(pl.col("date_id") < start, pl.col("target").is_finite()).height
    )
    panel = idx.full_panel(idx.observed_returns(raw.select(*idx.KEYS, "wap", "target")))
    g = Grid(start, workspace=work)
    for fn in (
        base.foundations,
        base.prices,
        base.liquidity,
        base.agreement,
        base.dynamics,
        learned.lead,
        learned.factors,
    ):
        fn(g)
    learned.dynamic(g, panel)
    learned.regimes(g)
    learned.auxiliary(g)
    del g, panel
    gc.collect()
    neural_extras.build(raw, start, workspace=work)


def encode(frame, n, path):
    """Store normalized values in fp16. Generate missing indicators in the minibatch."""
    columns = [[], [], []]
    for k in frame.columns:
        part = 0 if k in WIDE else 2 if exclude_from_clean(k) else 1
        columns[part].append(k)
    assert list(map(len, columns)) == [101, 1151, 132]
    numbers = [[k for k in part if not category(k)] for part in columns]
    cats = [[k for k in part if category(k) and k != "stock_id"] for part in columns]
    x = np.lib.format.open_memmap(
        path / "x.npy", mode="w+", dtype=np.float16, shape=(len(frame), sum(map(len, numbers)))
    )
    c = np.lib.format.open_memmap(
        path / "c.npy", mode="w+", dtype=np.int16, shape=(len(frame), sum(map(len, cats)))
    )
    i = j = 0
    offset = 1
    parts = []
    for names, keys in zip(numbers, cats, strict=True):
        masks = []
        for b in range(0, len(names), 16):
            labels = names[b : b + 16]
            z = frame.select(labels).to_numpy().astype(np.float32)
            for k, name in enumerate(labels):
                if name in SIZE:
                    z[:, k] = np.sign(z[:, k]) * np.log1p(abs(z[:, k]))
            norm, miss = normalize(z, n)
            norm[miss] = np.nan
            masks.extend((np.flatnonzero(miss[:n].any(0)) + i).tolist())
            x[:, i : i + len(labels)] = norm
            i += len(labels)
        for name in keys:
            v = frame[name].fill_null(-1).to_numpy()
            learned = np.unique(v[:n])
            code = np.searchsorted(learned, v)
            known = learned[code.clip(max=len(learned) - 1)] == v
            assert offset + len(learned) < 32767
            c[:, j] = np.where(known, code + offset, 0)
            offset += len(learned)
            j += 1
        parts.append(dict(values=i, masks=masks, levels=offset, categories=j))
        print("encoded", i, j, offset, flush=True)
    x.flush()
    c.flush()
    return parts


def prepare(start):
    path = ROOT / str(start)
    path.mkdir(parents=True, exist_ok=True)
    if (path / "ready.json").exists():
        return
    begin = perf_counter()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        work = Path(tmp)
        build_blocks(start, work)
        gc.collect()
        data = sample(start, folder=work)
        n = int((data["split"] == "train").sum())
        ids = positions(data, start)
        assert np.all(np.diff(ids) > 0) and ids[n - 1] < HISTORY * 200
        assert np.array_equal(ids[n:], np.arange(HISTORY * 200, 8250 * 200))
        assert np.isfinite(data["target"][:n].to_numpy()).all()
        write_parquet(path / "data.parquet", data)
        np.save(path / "ids.npy", ids)
        neural_panels.context(path, start)
        print(start, "assembling", n, flush=True)
        parts = encode(matrix(start, workspace=work), n, path)
        write_json(path / "ready.json", dict(n=n, parts=parts))
    print(start, "ready", perf_counter() - begin, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("starts", type=int, nargs="+")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for s in args.starts:
            prepare(s)
            gc.collect()
