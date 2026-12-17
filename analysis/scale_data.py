"""Build one complete panel and define nested, temporal training cohorts."""

from pathlib import Path

import numpy as np
import polars as pl

from analysis.optiver_catboost import write_json
from analysis.scale_features import SORT, expand, inputs
from analysis.synthetic_index import DATA, OUT

ROOT = Path("artifacts/scaling")
FOLDS = (330, 360, 390, 420)
FINAL = 481
ARMS = {
    "250k": (0, 250000),
    "500k": (0, 500000),
    "1m": (0, 1000000),
    "2m": (0, 2000000),
    "60d": (60, None),
    "120d": (120, None),
    "240d": (240, None),
    "all": (0, None),
    "control": (120, 250000),
}


def build():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = DATA / "snapshots.parquet"
    src = pl.scan_parquet(path)
    count = src.select(pl.len()).collect().item()
    offset = 0
    parts = []
    for a in range(0, FINAL, 30):
        chunk = src.filter(pl.col("date_id").is_between(a, a + 29)).collect().sort(SORT)
        x = expand(chunk)
        if not offset:
            cols = inputs(x)
            arr = np.lib.format.open_memmap(
                ROOT / "x.npy", mode="w+", dtype="float32", shape=(count, len(cols))
            )
        assert cols == inputs(x)
        values = x.select(pl.col(cols).cast(pl.Float32)).to_numpy(order="c")
        arr[offset : offset + x.height] = np.where(np.isfinite(values), values, np.nan)
        offset += x.height
        parts.append(x.select(*SORT, "target", "auction_phase"))
        print("panel", a, offset, len(cols), flush=True)
    arr.flush()
    df = pl.concat(parts)
    assert offset == count == 5237980 and df["target"].is_finite().sum() == 5237892
    ids = positions(df)
    assert np.all(np.diff(ids) > 0)
    df.write_parquet(ROOT / "keys.parquet")
    write_json(ROOT / "columns.json", cols)


def positions(frame):
    return (
        (frame["date_id"].to_numpy() * 55 + frame["seconds_in_bucket"].to_numpy() // 10) * 200
        + frame["stock_id"].to_numpy()
    ).astype(np.int64)


def cohort(dates, y, start, arm):
    days, n = ARMS[arm]
    mask = (dates < start) & np.isfinite(y)
    if days:
        mask &= dates >= start - days
    rows = np.flatnonzero(mask)
    if n is not None:
        rows = np.sort(np.random.default_rng(2026 + start).permutation(rows)[:n])
    return rows


def balance(stock, phase):
    key = stock.astype(int) * 4 + phase
    raw = np.bincount(key)[key].astype(float) ** -0.25
    w = np.clip(raw / raw.mean(), 0.5, 2)
    return (w / w.mean()).astype(np.float32)


def basket(start):
    # All four original training-only fits recover the same rounded weights.
    path = OUT / f"weights_{min(start, 450)}.parquet"
    w = pl.read_parquet(path).sort("stock_id")["index_weight"].to_numpy()
    if len(w) != 200 or not np.isclose(w.sum(), 1) or w.min() <= 0:
        raise ValueError("Invalid fitted basket")
    return w


if __name__ == "__main__":
    build()
