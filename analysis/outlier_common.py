"""Chronological panels, matched screen and score storage. Every forecast is basket centered."""

from time import perf_counter

import numpy as np
import polars as pl

from analysis.index_screen import center
from analysis.outlier_inventory import LOCAL
from analysis.synthetic_index import DATA, KEYS, OUT, TIME
from analysis.tune_panels import ROOT

BASE = (
    "stock_id",
    TIME,
    "signed_auction_share",
    "auction_share_revision_10s",
    "auction_share_revision_120s",
    "imbalance_buy_sell_flag",
    "book_pressure",
    "spread_bps",
    "reference_gap",
    "far_gap",
    "near_gap",
    "wap_return_10s",
    "wap_return_60s",
    "matched_growth",
    "log_depth",
    "matched_size",
    "imbalance_size",
    "bid_size",
    "ask_size",
    "reference_revision",
    "recent_noise",
    "bid_queue_update",
    "ask_queue_update",
    "wap_relative_30s",
    "batch_z",
    "batch_rank",
    "bid_move",
    "ask_move",
)
KEY = ["date_id", TIME, "stock_id"]
RAW = (
    "stock_id",
    TIME,
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
)
XCOLS = (
    "far_gap",
    "near_gap",
    "reference_gap",
    "wap_return_10s",
    "bid_move",
    "ask_move",
    "spread_bps",
    "imbalance_size",
    "matched_size",
    "bid_size",
    "ask_size",
    "auction_share_revision_10s",
    "book_pressure",
)


def read(begin, end):
    return (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(begin, end))
        .select(*dict.fromkeys((*KEY, "target", *RAW, *BASE, *XCOLS)))
        .sort(KEY)
        .collect()
    )


def xy(frame, names=BASE):
    return frame.select(names).to_numpy().astype(np.float32, order="F", copy=False)


def phase(t):
    return (t >= 300).astype(np.int32) + (t >= 490).astype(np.int32)


def lookup(g, x, fit_rows, q=0.99):
    """Training-only robust location, scale and absolute cut, pooled fallback for small groups."""
    group = np.asarray(g, dtype=int)
    values = x[fit_rows]
    z = values[np.isfinite(values)]
    mid = np.median(z)
    scale = max(1e-6, 1.4826 * np.median(abs(z - mid)))
    tab = np.tile([mid, scale, np.quantile(abs(z), q)], (group.max() + 1, 1))
    ids = group[fit_rows]
    order = np.argsort(ids, kind="stable")
    keys, offset = np.unique(ids[order], return_index=True)
    for k, a, b in zip(keys, offset, np.r_[offset[1:], len(ids)], strict=True):
        u = values[order[a:b]]
        u = u[np.isfinite(u)]
        if len(u) >= 50:
            m = np.median(u)
            s = 1.4826 * np.median(abs(u - m))
            tab[k] = [m, max(s, 0.1 * scale, 1e-6), np.quantile(abs(u), q)]
    return tab[group].T


class Fold:
    def __init__(self, s):
        self.s = s
        self.path = LOCAL / str(s)
        self.path.mkdir(exist_ok=True, parents=True)
        self.start = perf_counter()
        self.f = read(s - 120, s + 29)
        self.y = self.f["target"].to_numpy()
        self.t = self.f[TIME].to_numpy()
        self.i = self.f["stock_id"].to_numpy()
        self.d = self.f["date_id"].to_numpy()
        self.phase = phase(self.t)
        self.g = self.i * 3 + self.phase
        self.n = len(self.f) - 330000
        assert np.all(self.d[: self.n] < s) and np.all(self.d[self.n :] >= s)
        self.tr = np.flatnonzero(np.isfinite(self.y[: self.n]))
        self.va = slice(self.n, None)
        ref = pl.read_parquet(ROOT / str(s) / "data.parquet")
        self.keep = np.r_[self.tr, np.arange(self.n, len(self.f))]
        assert self.f.select(KEYS)[self.keep].equals(ref.select(KEYS))
        np.testing.assert_array_equal(self.y[self.keep], ref["target"].to_numpy())
        self.w = ref["train_weight"][: len(self.tr)].to_numpy()
        w = (
            pl.read_parquet(OUT / f"weights_{s}.parquet")
            .sort("stock_id")["index_weight"]
            .to_numpy()
        )
        self.mass = w[self.i]
        np.testing.assert_allclose(
            self.mass[self.va], ref["index_weight"].to_numpy()[len(self.tr) :]
        )
        self.x = xy(self.f)

    def file(self, name):
        return self.path / f"{name}.npy"

    def save(self, name, pred, *, centered=False):
        assert pred.shape == (330000,) and np.isfinite(pred).all()
        pred = pred if centered else center(pred, self.mass[self.va])
        f = self.file(name)
        tmp = f.with_suffix(".tmp.npy")
        np.save(tmp, pred.astype(np.float32))
        tmp.replace(f)
        print(
            self.s,
            name,
            round(np.nanmean(abs(pred - self.y[self.va])), 7),
            round(perf_counter() - self.start, 1),
            flush=True,
        )
