"""Export fitted parameters only. Keep all per-row data and predictions outside the bundle."""

import json
import pickle
import warnings

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis import submission_index as index
from analysis import synthetic_index as idx
from analysis.neural_data import category, exclude_from_clean, matrix
from analysis.neural_panels import CHANNELS, FIT, ROOT, SIZE
from analysis.optiver_catboost import WIDE
from analysis.submission_targets import fit_targets
from analysis.submission_train import BUNDLE, START


def stats(x):
    finite = np.isfinite(x)
    seen = finite.sum(0).clip(min=1)
    mu = np.where(finite, x, 0.0).sum(0, dtype=np.float64) / seen
    scale = np.sqrt((np.where(finite, x - mu, 0.0) ** 2).sum(0) / seen)
    return mu, scale.clip(min=1e-8), (~finite).any(0)


def normalizer(start):
    from analysis.index_grid import HISTORY, positions

    x = matrix(start)
    names = x.columns
    # One private local reference day plus the example days for parity checks.
    for day in (start, start + 28, start + 29):
        off = FIT + (day - start) * 11000
        x.slice(off, 11000).write_parquet(BUNDLE.parent / f"reference_{day}.parquet")
    x = x.head(FIT)
    chunks = []
    levels = {}
    offset = 1
    for keys in (list(WIDE), [k for k in names if k not in WIDE and not exclude_from_clean(k)]):
        numbers = [k for k in keys if not category(k)]
        for i in range(0, len(numbers), 20):
            cols = numbers[i : i + 20]
            z = x.select(cols).to_numpy().astype(np.float32)
            for j, k in enumerate(cols):
                if k in SIZE:
                    z[:, j] = np.sign(z[:, j]) * np.log1p(abs(z[:, j]))
            chunks.append((cols, *stats(z)))
        for k in keys:
            if category(k) and k != "stock_id":
                codes = np.unique(x[k].fill_null(-1).to_numpy())
                levels[k] = (offset, codes)
                offset += len(codes)
    data = (
        pl.scan_parquet(idx.DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(start - 120, start - 1))
        .select(*idx.KEYS, *CHANNELS)
        .collect()
    )
    ctx = np.full((HISTORY * 200, len(CHANNELS)), np.nan, dtype=np.float32)
    ctx[positions(data, start)] = data.select(CHANNELS).to_numpy()
    return dict(
        chunks=chunks,
        levels=levels,
        ctx=stats(ctx)[:2],
        names=names,
        cats=[k for k in names if category(k)],
        config=json.loads((ROOT / str(start) / "ready.json").read_text()),
    )


def fit_index(start):
    raw = (
        pl.scan_csv(idx.RAW, schema_overrides={"wap": pl.Float64, "target": pl.Float64})
        .filter(pl.col("date_id").is_between(start - 120, start - 1))
        .select(*idx.KEYS, "wap", "target")
        .collect()
    )
    return index.freeze(start, idx.full_panel(idx.observed_returns(raw)))


def save(name, fn):
    path = BUNDLE / (name + ".bin")
    if not path.exists():
        print("Fitting", name, flush=True)
        value = fn(START)
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(value, protocol=5))
        tmp.replace(path)
        print("Exported", name, path.stat().st_size, flush=True)


if __name__ == "__main__":
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        warnings.filterwarnings("ignore", "Mean of empty slice")
        save("targets", fit_targets)
        save("norm", normalizer)
        save("index", fit_index)
        from analysis.submission_eda import fit_eda

        save("eda", fit_eda)
