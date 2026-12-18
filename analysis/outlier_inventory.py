"""Build the pre-normalization field audit and sparse tail recovery for the Optiver study."""

import argparse
import gc
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_screen import sample
from analysis.neural_data import category, exclude_from_clean, matrix
from analysis.neural_panels import SIZE
from analysis.optiver_catboost import WIDE, write_parquet
from analysis.tune_panels import FOLDS, LATER, ROOT, build_blocks

LOCAL = Path("artifacts/outliers")
PUBLIC = Path("docs/wiki/assets/outliers")
STARTS = (*FOLDS, LATER)
MANIFEST = Path("docs/wiki/assets/neural/inputs.csv")


def columns(frame):
    groups = [[], [], []]
    for name in frame.columns:
        if not category(name):
            groups[0 if name in WIDE else 2 if exclude_from_clean(name) else 1].append(name)
    return [name for group in groups for name in group]


def raw_z(x, n):
    ok = np.isfinite(x)
    a = np.where(ok, x, 0.0)
    count = ok[:n].sum(axis=0).clip(min=1)
    mu = a[:n].sum(axis=0, dtype=np.float64) / count
    z = np.where(ok, a - mu, 0.0)
    scale = np.sqrt(np.square(z[:n]).sum(axis=0) / count)
    return z / np.maximum(scale, 1e-8)


def describe(frame, n, name, source):
    a = frame[name][:n].cast(pl.Float64).drop_nulls()
    a = a.filter(a.is_finite())
    v = frame[name][n:].cast(pl.Float64).drop_nulls()
    v = v.filter(v.is_finite())
    row = dict(
        name=name,
        source=source,
        train=len(a),
        visible=len(v),
        missing=1 - len(a) / n,
        valid_missing=1 - len(v) / (len(frame) - n),
    )
    if category(name):
        levels = a.unique()
        return dict(
            **row,
            kind="nominal",
            levels=len(levels),
            unseen=int((~v.is_in(levels.implode())).sum()),
        )
    q = (
        np.quantile(a.to_numpy(), [0, 0.001, 0.01, 0.25, 0.50, 0.75, 0.99, 0.999, 1])
        if len(a)
        else [None] * 9
    )
    vals = dict(
        zip(
            ("minimum", "p001", "p01", "p25", "median", "p75", "p99", "p999", "maximum"),
            q,
            strict=True,
        )
    )
    if len(a):
        vals.update(
            mean=a.mean(),
            sd=a.std(),
            mad=(a - q[4]).abs().median(),
            skew=a.skew(),
            excess_kurtosis=a.kurtosis(),
            zero_rate=(a == 0).mean(),
            oos_outside=int(((v < q[1]) | (v > q[7])).sum()),
        )
    return dict(**row, kind="numeric", **vals)


def inventory(start):
    dest = LOCAL / str(start)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "fields.csv").exists():
        return
    start_time = perf_counter()
    with tempfile.TemporaryDirectory(dir=LOCAL) as tmp:
        work = Path(tmp)
        build_blocks(start, work)
        gc.collect()
        ref = pl.read_parquet(ROOT / str(start) / "data.parquet")
        assert sample(start, folder=work).equals(ref)
        n = int((ref["split"] == "train").sum())
        f = matrix(start, workspace=work)
        write_parquet(dest / "wide.parquet", f.select(WIDE))
        cached = np.load(ROOT / str(start) / "x.npy", mmap_mode="r")
        names = columns(f)
        assert cached.shape == (len(f), len(names))
        source = dict(pl.read_csv(MANIFEST).select("name", "source").iter_rows())
        facts = []
        sparse = []
        for j in range(0, len(names), 16):
            group = names[j : j + 16]
            x = f.select(group).to_numpy().astype(np.float32)
            for k, name in enumerate(group):
                if name in SIZE:
                    x[:, k] = np.sign(x[:, k]) * np.log1p(abs(x[:, k]))
            z = raw_z(x, n)
            for k, name in enumerate(group):
                v = z[:, k]
                mask = abs(v) > 6
                old = cached[:, j + k]
                assert np.array_equal(np.isnan(old), ~np.isfinite(x[:, k]))
                diff = np.abs(v.clip(-6, 6).astype(np.float16) - old)
                mismatch = int((diff > 0.01).sum())
                if mismatch:
                    print("rebuild variance", name, mismatch, flush=True)
                # Only replace saturated cells from the matching historical panel.
                loc = np.flatnonzero(mask & (np.abs(old) == 6))
                sparse.append(
                    pl.DataFrame(
                        dict(
                            row=loc.astype(np.int32),
                            col=np.full(len(loc), j + k, dtype=np.int16),
                            value=v[loc].astype(np.float32),
                        )
                    )
                )
                facts.append(
                    dict(
                        **describe(f, n, name, source[name]),
                        cap_train=int(mask[:n].sum()),
                        cap_valid=int(mask[n:].sum()),
                        mismatch=mismatch,
                        restored=len(loc),
                    )
                )
            if j % 128 == 0:
                print(start, "profile", j, round(perf_counter() - start_time, 1), flush=True)
        for name in f.columns:
            if category(name):
                facts.append(describe(f, n, name, source[name]))
        assert len(facts) == 1384
        write_parquet(dest / "extremes.parquet", pl.concat(sparse))
        pl.DataFrame(facts, infer_schema_length=None).write_csv(dest / "fields.csv")
        print(start, "ready", round(perf_counter() - start_time, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dates", type=int, nargs="*")
    with threadpool_limits(limits=1):
        for date in parser.parse_args().dates or STARTS:
            inventory(date)
            gc.collect()
