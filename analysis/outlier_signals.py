"""Causal anomaly scores, propagation tests and robust peer features."""

import argparse
import gc
import warnings

import numpy as np
import polars as pl
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

from analysis.optiver_catboost import write_parquet
from analysis.outlier_common import KEY, XCOLS, Fold, lookup
from analysis.outlier_inventory import LOCAL, STARTS

SCOPES = (
    "global",
    "stock",
    "phase",
    "cell",
    "clock",
    "liquidity",
    "volatility",
    "change",
    "rolling",
    "xs",
    "weighted",
    "loo",
)
MULTI = ("shrink", "mcd", "pca", "isolation", "local", "autoencoder")
PEERS = ("mean", "index", "median", "trim", "winsor", "huber", "wmedian", "loo")
SOURCES = ("far_gap", "reference_gap", "wap_return_10s", "signed_auction_share")


def grids(z):
    pos = ((z.d - z.s + 120) * 55 + z.t // 10) * 200 + z.i

    def grid(x):
        a = np.full((8250, 200), np.nan, dtype=np.float32)
        a.flat[pos] = x
        return a

    return pos, grid


def temporal(x):
    # Offset dimension is time within this stock and date. Never draw from another session.
    a = x.reshape(150, 55, 200)
    prev = np.full_like(a, np.nan)
    prev[:, 1:] = a[:, :-1]
    avg = np.zeros_like(a)
    cnt = np.zeros_like(a)
    for k in range(1, 7):
        avg[:, k:] += np.nan_to_num(a[:, :-k])
        cnt[:, k:] += np.isfinite(a[:, :-k])
    return (a - prev).reshape(x.shape), np.where(cnt >= 3, a - avg / cnt.clip(1), np.nan).reshape(
        x.shape
    )


def weighted_median(a, weights):
    order = np.argsort(a, axis=1)
    w = np.take_along_axis(weights, order, axis=1)
    k = (w.cumsum(1) < 0.5 * w.sum(1, keepdims=True)).sum(1)
    return a[np.arange(len(a)), order[np.arange(len(a)), k.clip(max=a.shape[1] - 1)]]


def peer_stats(a, w):
    wt = np.where(np.isfinite(a), w, 0)
    med = np.nanmedian(a, axis=1, keepdims=True)
    lo, hi = np.nanquantile(a, [0.1, 0.9], axis=1)
    mad = 1.4826 * np.nanmedian(abs(a - med), axis=1, keepdims=True)
    h = med.copy()
    c = 1.5 * mad.clip(1e-6)
    for _ in range(4):
        h += np.nanmean(np.clip(a - h, -c, c), axis=1, keepdims=True)
    return dict(
        mean=np.nanmean(a, 1),
        index=np.nansum(a * wt, 1) / wt.sum(1).clip(1e-10),
        median=med.ravel(),
        trim=np.nanmean(np.where((a >= lo[:, None]) & (a <= hi[:, None]), a, np.nan), 1),
        winsor=np.nanmean(a.clip(lo[:, None], hi[:, None]), 1),
        huber=h.ravel(),
        wmedian=weighted_median(a, wt),
    )


def peer_features(z, out, grid, pos):
    weight = grid(z.mass)
    changes = []
    for j, name in enumerate(SOURCES):
        a = grid(z.f[name].to_numpy())
        ok = np.isfinite(a)
        sums = np.nansum(a, 1, keepdims=True)
        loo = (sums - np.nan_to_num(a)) / (ok.sum(1, keepdims=True) - ok).clip(1)
        out[f"peer_loo_{j}"] = loo.ravel()[pos]
        before = peer_stats(a, weight)
        for method, b in before.items():
            out[f"peer_{method}_{j}"] = b[pos // 200].astype(np.float32)
        # Replace the largest deviation in every eligible snapshot, observing the same peers.
        v = a[-1650:]
        eligible = np.isfinite(v).sum(1) >= 30
        v = v[eligible].copy()
        med = before["median"][-1650:][eligible]
        row = np.arange(len(v))
        k = np.nanargmax(abs(v - med[:, None]), 1)
        v[row, k] = med
        after = peer_stats(v, weight[-1650:][eligible])
        for key, val in after.items():
            change = abs(val - before[key][-1650:][eligible])
            changes.append(
                dict(
                    start=z.s,
                    field=name,
                    method=key,
                    batches=len(row),
                    mean=np.mean(change),
                    p95=np.quantile(change, 0.95),
                    maximum=np.max(change),
                )
            )
    pl.DataFrame(changes).write_csv(z.path / "propagation.csv")


def scopes(z, out, grid, pos):
    n = z.n
    a = z.f["log_depth"].to_numpy()
    b = z.f["recent_noise"].to_numpy()
    liquidity = lookup(z.i, a, slice(n))[0]
    tier = np.searchsorted(np.nanquantile(liquidity[:n], [0.33, 0.67]), liquidity)
    vol = np.searchsorted(np.nanquantile(b[:n], [0.33, 0.67]), b)
    vol[~np.isfinite(b)] = 3
    groups = dict(stock=z.i, phase=z.phase, cell=z.g, liquidity=tier, volatility=vol)
    weight = grid(z.mass)
    maxima = {k: np.zeros(len(z.f), dtype=np.float32) for k in SCOPES}
    counts = np.zeros(len(z.f), dtype=np.int16)

    def update(key, score):
        np.fmax(maxima[key], abs(score), out=maxima[key])

    for j, name in enumerate(XCOLS):
        x = z.f[name].to_numpy().astype(np.float32)
        if name.endswith("_size"):
            x = np.log1p(x)
        mid = np.nanmedian(x[:n])
        floor = max(0.1 * 1.4826 * np.nanmedian(abs(x[:n] - mid)), 1e-6)
        update("global", (x - mid) / (10 * floor))
        for key, g in groups.items():
            m, s, _ = lookup(g, x, slice(n))
            r = (x - m) / s
            update(key, r)
            if key == "cell":
                out[f"local_{j}"] = r.astype(np.float32)
                counts += abs(r) >= 6
        a = grid(x)
        raw = a[:6600].reshape(120, -1)
        med = np.nanmedian(raw, 0)
        dev = 1.4826 * np.nanmedian(abs(raw - med), 0)
        idt = pos % 11000
        update("clock", (x - med[idt]) / dev[idt].clip(floor))
        for key, gap in zip(("change", "rolling"), temporal(a), strict=True):
            m = np.nanmedian(gap[:6600])
            s = max(floor, 1.4826 * np.nanmedian(abs(gap[:6600] - m)))
            update(key, (gap.ravel()[pos] - m) / s)
        mean = np.nanmean(a, 1, keepdims=True)
        median = np.nanmedian(a, 1, keepdims=True)
        mad = 1.4826 * np.nanmedian(abs(a - median), 1, keepdims=True)
        update("xs", ((a - median) / mad.clip(floor)).ravel()[pos])
        w = np.where(np.isfinite(a), weight, 0)
        mass = w.sum(1, keepdims=True)
        bench = np.nansum(a * w, 1, keepdims=True) / mass.clip(1e-9)
        sd = np.sqrt(np.nansum(w * (a - bench) ** 2, 1, keepdims=True) / mass.clip(1e-9))
        update("weighted", ((a - bench) / sd.clip(floor)).ravel()[pos])
        count = np.isfinite(a).sum(1, keepdims=True)
        # Exact equal-weight leave-one-out moments.
        diff = (a - mean) * count / (count - 1).clip(1)
        variance = (np.nansum((a - mean) ** 2, 1, keepdims=True) - (a - mean) * diff) / (
            count - 1
        ).clip(1)
        update("loo", (diff / np.sqrt(variance.clip(floor**2))).ravel()[pos])
        print(z.s, "scope", name, flush=True)
    out.update(maxima)
    out["exceed_count"] = counts
    flag = grid((maxima["cell"] > 6).astype(np.float32)).reshape(150, 55, 200)
    run = np.nan_to_num(flag)
    since = np.zeros_like(run)
    since[:, 0] = np.where(run[:, 0] > 0, 0, 55)
    for j in range(1, 55):
        run[:, j] *= 1 + run[:, j - 1]
        since[:, j] = np.where(run[:, j] > 0, 0, np.minimum(55, since[:, j - 1] + 1))
    out["run"] = run.ravel()[pos]
    out["since"] = since.ravel()[pos]


def multi(z, out):
    # A common six-dimensional continuously observable subspace, before any stock labels.
    names = [
        "book_pressure",
        "signed_auction_share",
        "reference_gap",
        "spread_bps",
        "log_depth",
        "wap_return_10s",
    ]
    x = z.f.select(names).to_numpy().astype(float, order="C")
    center = np.nanmedian(x[: z.n], axis=0)
    scale = 1.4826 * np.nanmedian(abs(x[: z.n] - center), axis=0)
    scale = np.maximum(scale, 0.1 * np.nanstd(x[: z.n], axis=0))
    x = np.arcsinh(np.nan_to_num((x - center) / scale.clip(1e-6)))
    rng = np.random.default_rng(2041 + z.s)
    sample = x[rng.choice(z.n, 40000, replace=False)]
    out["shrink"] = LedoitWolf().fit(sample).mahalanobis(x).astype(np.float32)
    out["mcd"] = (
        MinCovDet(random_state=27, support_fraction=0.8)
        .fit(sample[:3000])
        .mahalanobis(x)
        .astype(np.float32)
    )
    pca = PCA(n_components=3).fit(sample)
    out["pca"] = ((x - pca.inverse_transform(pca.transform(x))) ** 2).mean(1).astype(np.float32)
    forest = IsolationForest(n_estimators=32, max_samples=512, random_state=27, n_jobs=1).fit(
        sample
    )
    out["isolation"] = -forest.score_samples(x).astype(np.float32)
    auto = MLPRegressor(
        hidden_layer_sizes=(12, 3, 12), activation="tanh", max_iter=30, random_state=27
    ).fit(sample, sample)
    out["autoencoder"] = np.concatenate(
        [((a - auto.predict(a)) ** 2).mean(1) for a in np.array_split(x, 25)]
    ).astype(np.float32)
    lof = LocalOutlierFactor(n_neighbors=15, novelty=True, algorithm="kd_tree", n_jobs=1).fit(
        sample[:2048]
    )
    out["local"] = np.concatenate([-lof.score_samples(a) for a in np.array_split(x, 30)]).astype(
        np.float32
    )


def prepare(s):
    path = LOCAL / str(s) / "signals.parquet"
    if path.exists():
        return
    z = Fold(s)
    out = {}
    pos, grid = grids(z)
    peer_features(z, out, grid, pos)
    scopes(z, out, grid, pos)
    multi(z, out)
    risk = pl.concat(
        [pl.read_parquet(LOCAL / f"risk_{t}.parquet") for t in range(s - 120, s + 30, 30)]
    )
    assert z.f.select(KEY).equals(risk.select(KEY))
    write_parquet(path, risk.hstack(pl.DataFrame(out)))
    print(s, "signals ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dates", type=int, nargs="*")
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        for s in parser.parse_args().dates or STARTS:
            prepare(s)
            gc.collect()
