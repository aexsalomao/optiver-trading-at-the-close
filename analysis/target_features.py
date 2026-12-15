"""As-of feature blocks for historical labels and predictions made before outcomes."""

import argparse
import warnings

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_grid import (
    HISTORY,
    SHAPE,
    TICKS,
    A,
    divide,
    lag,
    mean,
    positions,
    rank,
    ret,
    window,
)
from analysis.optiver_catboost import write_parquet
from analysis.synthetic_index import DATA, FOLDS, KEYS, OUT, TEST_DAYS, TRAIN_DAYS
from analysis.target_history import ROOT, forecasts
from analysis.target_supervision import learned, networks

C = pl.col
BLOCKS = range(210, 450, TEST_DAYS)


def historical_cells(code: A, y: A, minimum: int = 100) -> dict[str, A]:
    """Fit summaries only to observations from completed days."""
    c = code[:HISTORY].ravel().astype(np.int32)
    z = y.ravel()
    train = pl.DataFrame({"code": c, "value": z}).filter(C("value").is_finite())
    stats = train.group_by("code").agg(
        pl.len().alias("n"),
        C("value").median().alias("median"),
        C("value").mean().alias("avg"),
        C("value").abs().mean().alias("size"),
        (C("value") > 0).mean().alias("up"),
        (C("value").abs() > 20).mean().alias("tail"),
        C("value").sign().mean().alias("gradient"),
    )
    dest = code[HISTORY:].astype(np.int32)
    result = {}
    for key in stats.columns[1:]:
        table = np.full(int(code.max()) + 1, np.nan)
        table[stats["code"].to_numpy()] = stats[key].to_numpy()
        result[key] = table[dest]
    result["n"] = np.nan_to_num(result["n"])
    return {
        k: v if k == "n" else np.where(result["n"] >= minimum, v, np.nan) for k, v in result.items()
    }


def daily_calibration(y: A, p: A, days: int) -> tuple[A, A]:
    """At each day boundary include released labels only through the previous date."""
    result = []
    for end in range(HISTORY, len(y), TICKS):
        sl = slice(end - days * TICKS, end)
        err = y[sl] - p[sl]
        ok = np.isfinite(err)
        bias = np.nansum(err, axis=0) / (ok.sum(axis=0) + 500)
        x = np.where(ok, p[sl], 0.0)
        slope = np.nansum(x * err, axis=0) / (np.sum(x * x, axis=0) + 2000)
        result.append((bias, np.clip(slope, -0.5, 0.5)))
    b, k = np.array(result).transpose(1, 0, 2)
    return np.repeat(b, TICKS, axis=0), np.repeat(k, TICKS, axis=0)


class Panel:
    def __init__(self, start: int):
        self.start = start
        earlier = pl.concat(
            [forecasts(d) for d in range(start - TRAIN_DAYS, start + TEST_DAYS, TEST_DAYS)]
        )
        archive = (
            pl.scan_parquet(DATA / "snapshots.parquet")
            .filter(C("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1))
            .select(
                *KEYS,
                "signed_auction_share",
                "book_pressure",
                "reference_gap",
                "spread_bps",
                "log_depth",
                "wap",
                "auction_share_revision_10s",
                "target",
            )
            .collect()
        )
        data = earlier.join(archive, on=KEYS, how="left", validate="1:1", maintain_order="left")
        if not data["target"].equals(data["target_right"]) or data.height != archive.height:
            raise ValueError("Mismatched historical rows or targets.")
        pos = positions(data, start)

        def grid(name: str) -> A:
            x = np.full(SHAPE, np.nan)
            x.flat[pos] = data[name].to_numpy()
            return x

        self.y = grid("target")
        self.p = grid("baseline")
        self.q = grid("book_pressure")
        self.u = grid("signed_auction_share")
        self.g = grid("reference_gap")
        self.spread = grid("spread_bps")
        self.depth = grid("log_depth")
        self.flow = grid("auction_share_revision_10s")
        self.wap = grid("wap")
        self.r = ret(self.wap)
        self.clock = np.arange(SHAPE[0], dtype=float)[:, None] % TICKS
        self.stock = np.arange(200, dtype=float)[None, :]
        self.phase = np.select(
            [self.clock < 24, self.clock < 30, self.clock < 49], [0, 1, 2], default=3
        )
        self.equal = np.ones((1, 200)) / 200
        self.w = self.equal
        if start >= FOLDS[0]:
            self.w = (
                pl.read_parquet(OUT / f"weights_{start}.parquet")
                .sort("stock_id")["index_weight"]
                .to_numpy()[None, :]
            )
        self.idx = pos[pos >= HISTORY * 200] - HISTORY * 200
        self.keys = data.filter(C("date_id") >= start).select(KEYS)
        self.cols: dict[str, pl.Series] = {}

    def add(self, i: int, variant: str, **fields: A) -> None:
        for key, x in fields.items():
            name = f"f{i:02}_{variant}_{key}"
            if name in self.cols:
                raise ValueError(name)
            z = np.broadcast_to(x, (TEST_DAYS * TICKS, 200)).ravel()[self.idx].astype(np.float32)
            if np.isinf(z).any():
                raise ValueError(name)
            self.cols[name] = pl.Series(name, z)

    def save(self) -> None:
        if not all(
            any(k.startswith(f"f{i:02}_{v}_") for k in self.cols)
            for i in range(1, 26)
            for v in ("main", "alt")
        ):
            raise ValueError("Incomplete feature set.")
        write_parquet(
            ROOT / f"features_{self.start}.parquet", self.keys.hstack(pl.DataFrame(self.cols))
        )
        print(f"Features {self.start} ready, {len(self.cols)} inputs", flush=True)


def profiles(a: Panel) -> None:
    y = a.y[:HISTORY]
    e = y - a.p[:HISTORY]
    cur = slice(HISTORY, None)
    stock = np.broadcast_to(a.stock, SHAPE)
    phase = stock * 4 + a.phase
    for v, k in (("main", 60), ("alt", 20)):
        z = y[-k * TICKS :]
        med = np.nanmedian(z, axis=0)
        a.add(
            1,
            v,
            median=med,
            mad=np.nanmedian(abs(z - med), axis=0),
            up=np.nanmean(np.sign(z), axis=0),
            tail=np.nanmean(np.where(np.isfinite(z), abs(z) > 20, np.nan), axis=0),
            asym=np.nanquantile(z, 0.9, axis=0) + np.nanquantile(z, 0.1, axis=0) - 2 * med,
        )
    for v, c in (("main", phase), ("alt", stock * 55 + a.clock)):
        h = historical_cells(c, y, 30)
        a.add(2, v, median=h["median"], size=h["size"], tail=h["tail"], up=h["up"])
    for v, k in (("main", 5), ("alt", 20)):
        # The short history updates each morning. Training-time reference stays fixed.
        ref = np.nanmean(abs(y[-60 * TICKS :]), axis=0)
        short = np.array(
            [
                np.nanmean(abs(a.y[t - k * TICKS : t]), axis=0)
                for t in range(HISTORY, len(a.y), TICKS)
            ]
        )
        a.add(
            3,
            v,
            ratio=np.repeat(divide(short, ref), TICKS, axis=0),
            level=np.repeat(short, TICKS, axis=0),
        )
    for v, k in (("main", 10), ("alt", 60)):
        stats = historical_cells(phase, e, 100)
        z = y[-k * TICKS :]
        signed = np.nanmedian(z, axis=0)
        delta = np.nanmean(np.sign(z), axis=0)
        a.add(4, v, bias=signed, sign=delta, relative=signed - np.nanmedian(y, axis=0))
        err = e[-k * TICKS :]
        a.add(
            12,
            v,
            bias=np.nanmedian(err, axis=0),
            scale=np.nanmean(abs(err), axis=0),
            phase=stats["median"],
            phase_scale=stats["size"],
        )
    q = np.nan_to_num(np.sign(a.q), nan=-2) + 2
    u = np.nan_to_num(np.sign(a.u), nan=-2) + 2
    for v, b in (("main", 10), ("alt", 5)):
        values = {}
        for name, x in (("book", a.q), ("pressure", a.u), ("gap", a.g)):
            cuts = np.nanquantile(x[:HISTORY], np.arange(1, b) / b)
            code = np.where(np.isfinite(x), 1 + np.searchsorted(cuts, x), 0)
            stats = historical_cells(code, y)
            for k in ("median", "size", "up", "tail"):
                values[name + "_" + k] = stats[k]
        a.add(5, v, **values)
    cell = phase * 4 + u
    parent = historical_cells(a.phase * 4 + u, y)
    child = historical_cells(cell, y, 1)
    for v, alpha in (("main", 500), ("alt", 50)):
        n = child["n"]
        values = {
            k: (np.nan_to_num(child[k]) * n + alpha * parent[k]) / (n + alpha)
            for k in ("avg", "up", "size")
        }
        a.add(6, v, **values, count=n, contrast=values["avg"] - parent["avg"])
    spread = np.nan_to_num(a.spread > np.nanmedian(a.spread[:HISTORY]))
    joint = ((a.phase * 4 + q) * 4 + u) * 2 + spread
    for v, c in (("main", joint), ("alt", cell * 4 + q)):
        stats = historical_cells(c, y, 100)
        a.add(7, v, median=stats["median"], up=stats["up"], tail=stats["tail"], size=stats["size"])
        h = historical_cells(c, e, 100)
        a.add(13, v, gradient=h["gradient"], under=h["up"], gradient_abs=abs(h["gradient"]))
    for v, k in (("main", 120), ("alt", 30)):
        x = np.stack([a.u, a.q, a.g], axis=-1)
        b = np.zeros((200, 3))
        for j in range(200):
            z = x[HISTORY - k * TICKS : HISTORY, j]
            t = y[-k * TICKS :, j]
            ok = np.isfinite(z).all(axis=1) & np.isfinite(t)
            if ok.sum() > 100:
                z = z[ok] - z[ok].mean(axis=0)
                b[j] = np.linalg.solve(z.T @ z + 100 * np.eye(3), z.T @ t[ok])
        effect = x[cur] * b
        a.add(
            8,
            v,
            auction=effect[:, :, 0],
            book=effect[:, :, 1],
            gap=effect[:, :, 2],
            impact=effect.sum(axis=-1),
        )
    for v, k in (("main", 20), ("alt", 5), ("slow", 60)):
        bias, slope = daily_calibration(a.y, a.p, k)
        a.add(25, v, bias=bias, slope=slope, adjustment=bias + slope * a.p[cur])


def live(a: Panel) -> A:
    p = a.p[HISTORY:]
    price = a.wap[HISTORY:]
    r = ret(price, 6)
    z = r - mean(r, a.w)
    eq = r - mean(r, a.equal)
    for v, k in (("main", 6), ("alt", 1)):
        old = lag(z, k)
        a.add(9, v, last=z, previous=old, change=z - old, average=(z + old) / 2)
    a.add(9, "equal", last=eq, previous=lag(eq, 6))
    for v, x in (("main", a.u[HISTORY:]), ("alt", a.q[HISTORY:])):
        a.add(
            10,
            v,
            reversal=np.where(z * x < 0, -z, 0.0),
            product=z * x,
            magnitude=z * abs(x),
            direction=z,
        )
    for v, k in (("main", 3), ("alt", 1), ("long", 5)):
        realized = ret(price, k)
        rel = realized - mean(realized, a.w)
        prior = lag(p, k)
        gap = prior - rel
        a.add(11, v, remaining=gap, agreement=gap * p, surprise=rel - prior * k / 6, old=prior)
    error = z - lag(p, 6)
    for v, k in (("main", 6), ("alt", 1)):
        a.add(
            14,
            v,
            error=error,
            prior=lag(error, k),
            rank=rank(error, a.equal),
            running=window(error, 6) / 6,
            absolute=abs(error),
        )
    a.add(
        14,
        "proxy",
        ret=z,
        prior=lag(z, 6),
        rank=rank(z, a.equal),
        running=window(z, 6) / 6,
        absolute=abs(z),
    )
    a.add(
        0,
        "base",
        prediction=p,
        time=a.clock[HISTORY:],
        auction=a.u[HISTORY:],
        book=a.q[HISTORY:],
        ref=a.g[HISTORY:],
        ret=a.r[HISTORY:],
    )
    return error


def build(start: int) -> None:
    a = Panel(start)
    profiles(a)
    error = live(a)
    networks(a, error)
    learned(a)
    a.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        warnings.filterwarnings("ignore", "Mean of empty slice")
        for start in BLOCKS:
            if not args.resume or not (ROOT / f"features_{start}.parquet").exists():
                build(start)
