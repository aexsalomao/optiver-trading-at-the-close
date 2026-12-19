"""Spectrum, nonlinear reconstruction, interactions, negative controls and stress tests."""

import numpy as np
import polars as pl
from scipy.linalg import qr
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from analysis.outlier_inventory import LOCAL
from analysis.selection_data import IDS, NAMES, NOM, NUM, ORIGINS, Data, standard


def structural(data: Data) -> None:
    x = data.get(data.tr, NUM)
    x = standard(np.nan_to_num(x)).clip(-6, 6)
    cov = x.T @ x / len(x)
    values = np.linalg.eigvalsh(cov.astype(float)).clip(0)[::-1]
    p = values / values.sum()
    rank = np.exp(-p @ np.log(p.clip(1e-15)))
    sample = x[np.random.default_rng(63).choice(len(x), 4096, replace=False)]
    r, pivot = qr(sample, mode="r", pivoting=True)
    diagonal = abs(np.diag(r))
    pl.DataFrame(
        dict(
            start=np.repeat(data.s, len(p)),
            component=np.arange(1, len(p) + 1),
            variance=p,
            cumulative=p.cumsum(),
            effective=rank,
            pivot=NUM[pivot],
            relative=diagonal / diagonal[0],
        )
    ).write_csv(data.out / "spectrum.csv")
    wide = pl.read_parquet(
        LOCAL / str(data.s) / "wide.parquet",
        columns=[
            "spread_bps",
            "spread_log",
            "signed_auction_share",
            "unsigned_auction_share",
            "bid_size",
            "ask_size",
            "book_pressure",
            "signed_imbalance",
            "signed_log_notional",
        ],
    )
    rows = []

    def raw(k: str) -> np.ndarray:
        return wide[k].to_numpy()[data.n :].astype(float)

    a = raw("signed_auction_share")
    b = raw("signed_imbalance")
    tests = [
        ("absolute_share", abs(a), raw("unsigned_auction_share")),
        ("signed_log", np.sign(b) * np.log1p(abs(b)), raw("signed_log_notional")),
        ("spread_log", np.log1p(raw("spread_bps").clip(0)), raw("spread_log")),
    ]
    with np.errstate(invalid="ignore", divide="ignore"):
        bid, ask = raw("bid_size"), raw("ask_size")
        tests.append(("pressure", (bid - ask) / (bid + ask), raw("book_pressure")))
    for name, estimate, v in tests:
        diff = abs(estimate - v)
        rows.append(
            dict(
                start=data.s,
                test=name,
                n=np.isfinite(diff).sum(),
                mae=np.nanmean(diff),
                mismatch=(diff > 1e-6).sum(),
                missing_disagreement=(np.isfinite(v) != np.isfinite(estimate)).sum(),
            )
        )
    pl.DataFrame(rows).write_csv(data.out / "identities.csv")


def gain_rows(data: Data) -> None:
    states = np.load(data.out / "states.npy", mmap_mode="r")
    y = data.y[data.tr].clip(-12, 12)
    n = len(y)

    def conditional(key: np.ndarray, shrink: float) -> np.ndarray:
        k = key[:n]
        count = np.bincount(k, minlength=256)
        total = np.bincount(k, weights=y, minlength=256)
        return (total / (count + shrink))[key[n:]]

    out = []

    def score(p: np.ndarray) -> float:
        return float(np.nanmean(abs(data.yval - p)))

    for left, right in [
        ("signed_auction_share", "book_pressure"),
        ("signed_auction_share", "spread_bps"),
        ("signed_auction_share", "seconds_in_bucket"),
        ("book_pressure", "seconds_in_bucket"),
        ("reference_gap", "spread_bps"),
        ("reference_gap", "book_pressure"),
        ("auction_share_revision_10s", "spread_bps"),
        ("reference_gap", "signed_auction_share"),
        ("wap_return_60s", "book_pressure"),
        ("matched_growth", "signed_auction_share"),
        ("f00_base_prediction", "seconds_in_bucket"),
        ("f00_base_prediction", "spread_bps"),
    ]:
        a, b = (states[NAMES.index(k)].astype(int) for k in (left, right))
        pa, pb = conditional(a, 500), conditional(b, 500)
        base = pa + pb - y.mean()
        key = 16 * a + b
        for shrink in (50, 500):
            joint = conditional(key, shrink)
            # Conditional discrete mutual information I(Y;B | A), in nats.
            target = np.searchsorted(np.quantile(y, [0.2, 0.4, 0.6, 0.8]), y)
            p = np.bincount(5 * key[:n] + target, minlength=1280).reshape(16, 16, 5) / n
            mass = p.sum((1, 2), keepdims=True)
            ratio = (p * mass) / (p.sum(2, keepdims=True) * p.sum(1, keepdims=True)).clip(1e-15)
            cmi = (p * np.log(ratio.clip(1e-15))).sum()
            out.append(
                dict(
                    start=data.s,
                    left=left,
                    right=right,
                    shrink=shrink,
                    conditional_mi=cmi,
                    a=score(pa),
                    b=score(pb),
                    add=score(base),
                    joint=score(joint),
                )
            )
    pl.DataFrame(out).write_csv(data.out / "pairs.csv")


def overlap(a: np.ndarray, b: np.ndarray, k: int = 100) -> float:
    return float(len(set(np.argsort(-abs(a))[:k]) & set(np.argsort(-abs(b))[:k])) / k)


def negative(data: Data) -> None:
    # Numeric and frequency-coded nominal scores under the same stock/tick structure.
    x = data.get(data.tr)
    for j in IDS[NOM]:
        ids = x[:, j].astype(int)
        x[:, j] = np.log1p(np.bincount(ids)[ids])
    x = standard(np.nan_to_num(x)).clip(-6, 6)
    y = data.y[data.tr]
    clock = data.ids[data.tr] // 200
    _, index = np.unique(clock, return_index=True)
    count = np.diff(np.r_[index, len(y)])

    def within(a: np.ndarray) -> np.ndarray:
        return a - np.repeat(np.add.reduceat(a, index) / count, count)

    sign = within(np.sign(y))
    observed = abs(x.T @ sign) / len(y)
    rng = np.random.default_rng(8081)
    draws = np.stack([sign[np.lexsort((rng.random(len(y)), clock))] for _ in range(32)], axis=1)
    shadow = abs(x.T @ draws) / len(y)
    maxima = shadow.max(0)
    pl.DataFrame(
        dict(
            id=IDS,
            start=np.full(len(IDS), data.s),
            observed=observed,
            win=(observed[:, None] > maxima).mean(1),
            shadow_mean=shadow.mean(1),
            shadow95=np.quantile(shadow, 0.95, axis=1),
        )
    ).write_csv(data.out / "shadow.csv")
    iid = rng.standard_normal((len(y), 32))
    stock = data.stock[data.tr]
    common = np.repeat(rng.standard_normal((len(count), 32)), count, axis=0)
    ar = np.empty_like(iid)
    argrid = np.zeros((120, 4, 200, 32))
    for j in range(4):
        argrid[:, j] = 0.8 * argrid[:, j - 1] + 0.6 * rng.standard_normal((120, 200, 32))
    ar[:] = argrid.reshape(-1, 200, 32)[np.repeat(np.arange(480), count), stock]
    noise = {
        "gaussian": iid,
        "heavy": rng.standard_t(3, size=iid.shape),
        "stock": rng.normal(size=(200, 32))[stock],
        "categorical": rng.integers(0, 4, size=iid.shape),
        "missing": iid * (rng.random(iid.shape) > 0.75),
        "market": 0.9 * common + 0.1 * iid,
        "ar": ar,
    }
    out = []
    for kind, v in noise.items():
        scores = abs(standard(v).clip(-6, 6).T @ sign) / len(y)
        out.append(
            dict(
                start=data.s,
                kind=kind,
                median=np.median(scores),
                maximum=scores.max(),
                top100=(scores > np.sort(observed)[-100]).sum(),
                above_shadow=(scores > np.median(maxima)).sum(),
                shadow_max=np.median(maxima),
            )
        )
    pl.DataFrame(out).write_csv(data.out / "noise.csv")
    rows = []
    base = x.T @ within(y)
    tests = {
        "sign": x.T @ sign,
        "cap20": x.T @ within(y.clip(-20, 20)),
        "remove_tail": x.T @ within(y * (abs(y) < np.quantile(abs(y), 0.99))),
    }
    for label, level in [("missing", 0.2), ("outliers", 0.002)]:
        changed = np.zeros(len(IDS))
        for a in range(0, len(x), 8000):
            sl = slice(a, a + 8000)
            v = x[sl].copy()
            chosen = rng.random(v.shape) < level
            if label == "missing":
                v[chosen] = 0
            else:
                v[chosen] *= 20
            changed += v.T @ within(y)[sl]
        tests[label] = changed
    for name, t in tests.items():
        rows.append(
            dict(
                start=data.s,
                change=name,
                common=overlap(base, t),
                rho=spearmanr(abs(base), abs(t)).statistic,
            )
        )
    pl.DataFrame(rows).write_csv(data.out / "stress.csv")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for s in ORIGINS:
            data = Data(s)
            for method, tag in [
                (structural, "identities"),
                (gain_rows, "pairs"),
                (negative, "stress"),
            ]:
                if not (data.out / f"{tag}.csv").exists():
                    method(data)
                    print(s, tag, flush=True)
