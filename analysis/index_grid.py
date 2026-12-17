"""Synchronized stock-by-snapshot arrays for weighted auction experiments."""

import numpy as np
import polars as pl
from numpy.typing import NDArray

from analysis.index_history import STORE
from analysis.optiver_catboost import fold_path, write_json, write_parquet
from analysis.synthetic_index import DATA, KEYS, OUT, TEST_DAYS, TIME, TRAIN_DAYS

A = NDArray[np.floating]
C = pl.col
TICKS = 55
STOCKS = 200
HISTORY = TRAIN_DAYS * TICKS
SHAPE = ((TRAIN_DAYS + TEST_DAYS) * TICKS, STOCKS)


def divide(x: A, d: A) -> A:
    return np.divide(
        x, d, out=np.full(np.broadcast_shapes(x.shape, d.shape), np.nan), where=d > 1e-12
    )


def lag(x: A, ticks: int = 1) -> A:
    """A fixed grid keeps missing observations in place. Never wrap overnight."""
    a = x.reshape(-1, TICKS, x.shape[-1])
    b = np.full_like(a, np.nan, dtype=float)
    b[:, ticks:] = a[:, :-ticks]
    return b.reshape(x.shape)


def change(x: A, ticks: int = 1) -> A:
    return x - lag(x, ticks)


def ret(x: A, ticks: int = 1) -> A:
    return 10000 * (divide(x, lag(x, ticks)) - 1)


def total(x: A) -> A:
    return np.nansum(x, axis=1, keepdims=True)


def mass(x: A, w: A) -> A:
    return total(np.isfinite(x) * w)


def mean(x: A, w: A) -> A:
    return divide(total(x * w), mass(x, w))


def peers(x: A, w: A) -> A:
    own = np.isfinite(x) * w
    return divide(total(x * w) - np.nan_to_num(x) * own, mass(x, w) - own)


def sd(x: A, w: A) -> A:
    return np.sqrt(mean((x - mean(x, w)) ** 2, w))


def quantiles(x: A, w: A, *levels: float) -> list[A]:
    order = np.argsort(x, axis=1)
    v = np.take_along_axis(x, order, axis=1)
    weights = np.take_along_axis(np.where(np.isfinite(x), w, 0.0), order, axis=1)
    cdf = np.cumsum(weights, axis=1)
    size = cdf[:, -1:]
    return [
        np.where(
            size > 0,
            np.take_along_axis(v, (cdf + 1e-12 < p * size).sum(axis=1, keepdims=True), axis=1),
            np.nan,
        )
        for p in levels
    ]


def rank(x: A, w: A) -> A:
    """Mid-weight positions, sharing the same percentile across ties."""
    ix = np.argsort(x, axis=1)
    v = np.take_along_axis(x, ix, axis=1)
    weights = np.take_along_axis(np.where(np.isfinite(x), w, 0.0), ix, axis=1)
    cum = weights.cumsum(axis=1)
    col = np.arange(x.shape[1])[None, :]
    first = np.maximum.accumulate(np.where(v != np.roll(v, 1, axis=1), col, 0), axis=1)
    last = np.minimum.accumulate(
        np.where(v != np.roll(v, -1, axis=1), col, x.shape[1] - 1)[:, ::-1], axis=1
    )[:, ::-1]
    lo = np.take_along_axis(cum - weights, first, axis=1)
    hi = np.take_along_axis(cum, last, axis=1)
    r = np.empty_like(x)
    np.put_along_axis(r, ix, divide(lo + hi, 2 * cum[:, -1:]), axis=1)
    return np.where(np.isfinite(x), r, np.nan)


def sign(x: A) -> A:
    return np.where(np.isfinite(x), np.sign(x) + 2, 0.0)


def state(x: A, low: float | A, high: float | A) -> A:
    return np.where(np.isfinite(x), 1.0 + (x > low) + (x > high), 0.0)


def bins(x: A, p: float = 0.2) -> A:
    history = x[:HISTORY]
    values = history[np.isfinite(history)]
    if not values.size:
        return np.zeros_like(x)
    lo, hi = np.quantile(values, [p, 1 - p])
    return state(x, lo, hi)


def pair(a: A, b: A) -> A:
    return np.where((a > 0) & (b > 0), a * 16 + b, 0.0)


def positive(x: A) -> A:
    return np.where(np.isfinite(x), np.float64(x > 0), np.nan)


def window(x: A, k: int) -> A:
    """Trailing sum over k consecutive finite ticks of the current day."""

    def accumulate(v: A) -> A:
        s = np.cumsum(v.reshape(-1, TICKS, v.shape[-1]), axis=1)
        s[:, k:] = s[:, k:] - s[:, :-k]
        return s.reshape(v.shape)

    return np.where(accumulate(np.isfinite(x)) == k, accumulate(np.nan_to_num(x)), np.nan)


def moments(x: A, y: A, k: int) -> tuple[A, A, A]:
    mx, my = window(x, k) / k, window(y, k) / k
    vx = np.maximum(window(x * x, k) / k - mx * mx, 0)
    vy = np.maximum(window(y * y, k) / k - my * my, 0)
    cov = window(x * y, k) / k - mx * my
    return vx, vy, cov


def grouped(x: A, groups: A, w: A) -> tuple[A, A, A]:
    centers, scales, ranks = [np.full_like(x, np.nan) for _ in range(3)]
    for g in np.unique(groups):
        mask = groups == g
        z = x[:, mask]
        weights = w[:, mask]
        centers[:, mask] = peers(z, weights)
        scales[:, mask] = sd(z, weights)
        ranks[:, mask] = rank(z, weights)
    return centers, scales, ranks


def positions(frame: pl.DataFrame, start: int) -> NDArray[np.int64]:
    slot = ((C("date_id") - start + TRAIN_DAYS) * TICKS + C(TIME) // 10) * STOCKS + C("stock_id")
    if (
        frame.select(KEYS).is_duplicated().any()
        or frame.filter(
            (C(TIME) % 10 != 0)
            | ~C(TIME).is_between(0, 540)
            | ~C("stock_id").is_between(0, 199)
            | ~C("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1)
        ).height
    ):
        raise ValueError("Invalid stock-day grid.")
    return frame.select(slot).to_series().to_numpy()


class Grid:
    def __init__(self, start: int, *, workspace=None):
        self.start = start
        self.path = (STORE if workspace is None else workspace) / str(start)
        self.path.mkdir(parents=True, exist_ok=True)
        raw = (
            pl.scan_parquet(DATA / "snapshots.parquet")
            .filter(C("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1))
            .select(
                *KEYS,
                "wap",
                "book_pressure",
                "signed_auction_share",
                "bid_price",
                "ask_price",
                "near_price",
                "far_price",
                "reference_price",
                "bid_size",
                "ask_size",
                "matched_size",
                "imbalance_size",
                "imbalance_buy_sell_flag",
            )
            .collect()
        )
        pos = positions(raw, start)

        def matrix(name: str) -> A:
            data = np.full(SHAPE, np.nan)
            data.flat[pos] = raw[name].to_numpy()
            return data

        sample = pl.read_parquet(
            fold_path(OUT if workspace is None else workspace, start),
            columns=[*KEYS, "train_weight", "target", "split"],
        )
        self.idx = positions(sample, start)
        self.n = int((sample["split"] == "train").sum())
        if (
            self.n <= 0
            or (self.idx[: self.n] >= HISTORY * STOCKS).any()
            or (self.idx[self.n :] < HISTORY * STOCKS).any()
        ):
            raise ValueError("Unexpected split.")
        self.sample = sample
        self.visible = np.zeros(SHAPE, dtype=bool)
        self.visible.flat[pos] = True
        self.t = np.arange(SHAPE[0])[:, None] % TICKS * 10.0
        self.w = (
            pl.read_parquet(OUT / f"weights_{start}.parquet")
            .sort("stock_id")["index_weight"]
            .to_numpy()[None, :]
        )
        self.equal = np.ones_like(self.w) / STOCKS
        self.wap = matrix("wap")
        self.q = matrix("book_pressure")
        self.u = matrix("signed_auction_share")
        self.mid = (matrix("bid_price") + matrix("ask_price")) / 2
        self.spread = 10000 * divide(matrix("ask_price") - matrix("bid_price"), self.mid)
        self.depth = matrix("bid_size") + matrix("ask_size")
        self.ref = matrix("reference_price")
        self.near = matrix("near_price")
        self.far = matrix("far_price")
        self.h = matrix("matched_size")
        self.i = matrix("imbalance_size")
        self.side = matrix("imbalance_buy_sell_flag")
        self.r = ret(self.wap)
        self.r60 = ret(self.wap, 6)
        self.gap = 10000 * (divide(self.ref, self.wap) - 1)
        typical = np.nanmedian(self.depth[:HISTORY].reshape(-1, TICKS, STOCKS), axis=0)
        self.depth_ratio = divide(self.depth, np.tile(typical, (TRAIN_DAYS + TEST_DAYS, 1)))
        self.depth_median = np.nanmedian(self.depth[:HISTORY], axis=0)
        self.stress_cap = np.nanquantile(divide(self.spread, self.depth_ratio)[:HISTORY], 0.99)
        self.tail_limits = {
            p: np.nanquantile(self.r60[:HISTORY], [p, 1 - p]) for p in (0.01, 0.05, 0.1)
        }
        self.variants: dict[str, dict[str, list[str]]] = {}
        self.blocks: dict[str, pl.Series] = {}

    bins = staticmethod(bins)

    def add(
        self, number: int, recipe: str, numeric: dict[str, A], categories: dict[str, A]
    ) -> None:
        tag = f"{number:02}_{recipe}"
        if tag in self.variants:
            raise ValueError(f"Repeated {tag}")
        self.variants[tag] = {"N": [], "C": []}
        for kind, features in (("N", numeric), ("C", categories)):
            for name, x in features.items():
                label = f"{tag}_{kind}_{name}"
                data = np.broadcast_to(x, SHAPE).ravel()[self.idx]
                if kind == "C":
                    if (
                        not np.isfinite(data).all()
                        or (data < 0).any()
                        or (data != np.floor(data)).any()
                        or data.max() > 32767
                    ):
                        raise ValueError(f"Invalid state in {label}")
                    data = data.astype(np.int16)
                else:
                    data = data.astype(np.float32)
                    if np.isinf(data).any():
                        raise ValueError(f"Infinite value in {label}")
                self.blocks[label] = pl.Series(label, data)
                self.variants[tag][kind].append(label)

    def flush(self, number: int) -> None:
        write_parquet(self.path / f"block_{number:02}.parquet", pl.DataFrame(self.blocks))
        self.blocks.clear()
        write_json(self.path / "recipes.json", self.variants)
        print(f"{self.start} through {number:02}", flush=True)
