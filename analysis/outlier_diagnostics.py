"""Forward diagnostics. All outcome-conditioned groups are retrospective and never model inputs."""

import argparse
import gc
import json
import warnings

import numpy as np
import polars as pl
from scipy.stats import genpareto
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import load_data
from analysis.outlier_balance import balanced
from analysis.outlier_common import KEY, RAW, TIME, Fold, lookup
from analysis.outlier_inventory import LOCAL, STARTS
from analysis.outlier_signals import MULTI, SCOPES
from analysis.synthetic_index import RAW as CSV
from analysis.tune_panels import ROOT

NAMES = ("mlp", "tcn", "attention", "gru", "graph")
ARCHIVE = ROOT / "scores"


def predictions(s):
    data = pl.read_parquet(ROOT / str(s) / "data.parquet").filter(pl.col("split") == "validation")
    w = data["index_weight"].to_numpy().reshape(-1, 200)

    def centered(x):
        z = x.reshape(-1, 200)
        return (z - (w * z).sum(1, keepdims=True)).ravel()

    tree = pl.read_parquet(ROOT.parent / "neural" / f"tree_{s}.parquet")
    assert tree.select(KEY).equals(data.select(KEY))
    p = {
        "wide": centered(data["baseline"].to_numpy()),
        "tree": centered(tree["prediction"].to_numpy()),
    }
    for name in NAMES:
        p[name] = np.load(ARCHIVE / f"{s}_full_{name}_A_2026_5.npy")
    p["a5"] = np.mean(
        [np.load(ARCHIVE / f"{s}_clean_tcn_A_{k}_5.npy") for k in (2026, 2027, 2028)],
        axis=0,
        dtype=np.float64,
    )
    p["blend"] = 0.75 * p["tree"] + 0.25 * p["a5"]
    assert all(np.isfinite(v).all() for v in p.values())
    return p


def integrity(raw, z):
    v = raw.filter(pl.col("date_id").is_between(z.s, z.s + 29))
    assert v.select(KEY).equals(z.f.tail(330000).select(KEY))

    def col(k):
        return v[k].to_numpy().reshape(30, 55, 200)

    bid, ask, wap, flag, imb, matched, far, near = [
        col(k)
        for k in (
            "bid_price",
            "ask_price",
            "wap",
            "imbalance_buy_sell_flag",
            "imbalance_size",
            "matched_size",
            "far_price",
            "near_price",
        )
    ]
    px = [bid, ask, wap, col("reference_price"), far, near]
    qty = [imb, matched, col("bid_size"), col("ask_size")]
    inside = [bid, ask, wap, col("reference_price"), *qty]
    t = col(TIME)
    assert np.all(t[:, 6:] - t[:, :-6] == 60)
    assert np.all(col("stock_id") == np.arange(200))
    tests = dict(
        nonpositive_quote=np.logical_or.reduce([a <= 0 for a in px]),
        negative_size=np.logical_or.reduce([a < 0 for a in qty]),
        core_missing=np.logical_or.reduce([~np.isfinite(a) for a in inside]),
        crossed=bid > ask,
        locked=bid == ask,
        wap_outside=(wap < bid - 1e-6) | (wap > ask + 1e-6),
        invalid_side=~np.isin(flag, [-1, 0, 1]),
        neutral_nonzero=(flag == 0) & (imb > 0),
        directional_zero=(flag != 0) & (imb == 0),
        early_indicative=(t < 300) & (np.isfinite(far) | np.isfinite(near)),
        late_far_missing=(t >= 300) & ~np.isfinite(far),
        late_near_missing=(t >= 300) & ~np.isfinite(near),
        matched_decrease=np.diff(matched, axis=1) < 0,
        far_gap_1000=abs(10000 * (far / wap - 1)) > 1000,
    )
    result: dict[str, int | float] = {k: int(a.sum()) for k, a in tests.items()}
    y = col("target")
    w = z.mass[z.va].reshape(30, 55, 200)
    returns = 10000 * (wap[:, 6:] / wap[:, :-6] - 1)
    full = np.isfinite(returns).all(2) & np.isfinite(y[:, :49]).all(2)
    bench = np.sum(w[:, :49] * returns, axis=2)
    residual = abs(returns - bench[:, :, None] - y[:, :49])[full]
    late = np.sum(w[:, 49:] * y[:, 49:], axis=2)
    result.update(
        valid=int(np.isfinite(y).sum()),
        reconstructed=int(full.sum()),
        reconstruction_mae=float(residual.mean()),
        reconstruction_max=float(residual.max()),
        reconstruction_gt01=int((residual > 0.1).sum()),
        late_complete=int(np.isfinite(late).sum()),
        late_neutrality=float(np.nanmean(abs(late))),
    )
    gap = 10000 * (far / wap - 1)
    idx = np.unravel_index(np.nanargmax(abs(gap)), gap.shape)
    d, j, k = idx
    result.update(
        worst_day=int(z.s + d),
        worst_stock=int(k),
        worst_second=int(j * 10),
        worst_far=float(far[idx]),
        worst_gap=float(gap[idx]),
        worst_y=float(y[idx]),
    )
    return result


def raw_stats(raw):
    # Native units. Numeric IDs, the auction clock and side have support checks instead.
    rows = []
    for s in STARTS:
        hist = raw.filter(pl.col("date_id").is_between(s - 120, s - 1))
        valid = raw.filter(pl.col("date_id").is_between(s, s + 29))
        for name in [*RAW, "target"]:
            train = hist[name].drop_nulls()
            value = valid[name].drop_nulls()
            q = np.quantile(train.to_numpy(), [0.001, 0.25, 0.50, 0.75, 0.999])
            rows.append(
                dict(
                    start=s,
                    name=name,
                    train=len(train),
                    missing=len(valid) - len(value),
                    minimum=train.min(),
                    p001=q[0],
                    median=q[2],
                    p999=q[4],
                    maximum=train.max(),
                    iqr=q[3] - q[1],
                    mad=(train - q[2]).abs().median(),
                    skew=train.skew(),
                    excess_kurtosis=train.kurtosis(),
                    zero_rate=(train == 0).mean(),
                    outside=int(((value < q[0]) | (value > q[4])).sum()),
                    valid_min=value.min(),
                    valid_max=value.max(),
                )
            )
    pl.DataFrame(rows).write_csv(LOCAL / "raw.csv")


def episode_stats(tail):
    # Each tick spans 10 s. Combine hits with overlapping or touching horizons.
    days, stock, tick = np.where(tail.reshape(-1, 55, 200).transpose(0, 2, 1))
    start = np.r_[True, (np.diff(days) != 0) | (np.diff(stock) != 0) | (np.diff(tick) > 6)]
    count = np.diff(np.r_[np.flatnonzero(start), len(days)])
    return dict(
        episodes=len(count),
        multi=int((count > 1).sum()),
        largest=int(count.max()),
        multi_hits=int(count[count > 1].sum()),
        max_same_clock=int(tail.reshape(-1, 200).sum(1).max()),
    )


def outcomes(z, signal, forecast):
    y = z.y[z.va]
    good = np.isfinite(y)
    a = abs(y)
    train = abs(z.y[z.tr])
    qs = np.quantile(train, [0.5, 0.9, 0.95, 0.99, 0.999])
    buckets = np.searchsorted(qs, a, side="left")
    m, s, _ = lookup(z.g, z.y, z.tr)
    scaled = abs((z.y - m) / s)
    tail = a > qs[3]
    local = scaled[z.va] > np.quantile(scaled[z.tr], 0.99)
    loss = abs(forecast["blend"] - y)
    summary = dict(
        cut=qs[3],
        n=int(good.sum()),
        tail=int(tail.sum()),
        positive=int((tail & (y > 0)).sum()),
        negative=int((tail & (y < 0)).sum()),
        both_y=int((tail & local).sum()),
        conditional=int(local.sum()),
        p001=np.nanquantile(y, 0.001),
        p999=np.nanquantile(y, 0.999),
        max_abs=np.nanmax(a),
        **episode_stats(tail),
    )
    for q in (0.95, 0.99):
        threshold = np.quantile(train, q)
        excess = train[train > threshold] - threshold
        xi, _, scale = genpareto.fit(excess, floc=0)
        summary[f"xi{q}"] = xi
        summary[f"extrapolated{q}"] = threshold + genpareto.ppf(
            1 - 0.001 / (1 - q), xi, scale=scale
        )
    summary["observed999"] = np.nanquantile(a, 0.999)
    scores = []
    flags = {}
    for key in (*SCOPES, *MULTI, "balanced"):
        value = signal[key].to_numpy()
        threshold = np.quantile(value[: z.n], 0.99)
        flag = value[z.va] > threshold
        flags[key] = flag
        use = good & flag
        scores.append(
            dict(
                method=key,
                threshold=threshold,
                flagged=int(use.sum()),
                tail_hits=int((tail & use).sum()),
                total=good.sum(),
                tail=tail.sum(),
                errors=loss[use].sum(),
                overlap=(use & flags.get("cell", flag)).sum(),
                roc=roc_auc_score(tail[good], value[z.va][good]),
            )
        )
    for row, key in zip(scores, (*SCOPES, *MULTI, "balanced"), strict=True):
        row["overlap"] = (flags[key] & flags["balanced"] & good).sum()
    alarm = flags["balanced"]
    masks = {f"bucket_{i}": buckets == i for i in range(6)}
    masks.update({f"x{i}_y{j}": (alarm == i) & (tail == j) for i in (0, 1) for j in (0, 1)})
    masks.update(
        x_flag=alarm,
        x_normal=~alarm,
        tail=tail,
        body=~tail,
        local=local,
        late=z.t[z.va] >= 490,
        early=z.t[z.va] < 300,
        all=good,
    )
    errors = []
    for group, flag in masks.items():
        use = flag & good
        for name, p in forecast.items():
            r = p[use] - y[use]
            errors.append(
                dict(
                    group=group,
                    model=name,
                    n=use.sum(),
                    absolute=abs(r).sum(),
                    signed=r.sum(),
                    magnitude=a[use].sum(),
                    pred_abs=abs(p[use]).sum(),
                )
            )
    segments = []
    for name in ("stock_id", "date_id", "seconds_in_bucket"):
        for k in np.unique(z.f[name][z.n :].to_numpy()):
            ii = (z.f[name][z.n :].to_numpy() == k) & good
            segments.append(
                dict(
                    axis=name,
                    level=k,
                    n=ii.sum(),
                    tail=tail[ii].sum(),
                    x=alarm[ii].sum(),
                    local=local[ii].sum(),
                    absolute=loss[ii].sum(),
                    max_y=np.max(a[ii]),
                )
            )

    def lorenz(arr):
        v = np.sort(arr[good])[::-1]
        return (
            v.cumsum()[
                np.ceil(
                    len(v) * np.array([0.0001, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1])
                ).astype(int)
                - 1
            ]
            / v.sum()
        )

    curves = pl.DataFrame(
        dict(
            fraction=[0.0001, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0],
            target=lorenz(a),
            error=lorenz(loss),
        )
    )
    curves.write_csv(z.path / "lorenz.csv")
    for key, rows in (("scores", scores), ("errors", errors), ("segments", segments)):
        pl.DataFrame(rows).write_csv(z.path / f"{key}.csv")
    return summary


def auxiliary(z, sig):
    n = z.n
    y = z.y[n:]
    a = abs(y)
    p = sig["tail"][n:].to_numpy()
    sign = sig["positive"][n:].to_numpy() / np.maximum(p, 1e-8)
    rows = []
    # Use exactly the same 60-day event definitions as the probability forecaster.
    data = z.f.filter(pl.col("date_id") >= z.s - 60)
    m = len(data) - 330000
    nxt = data.select(
        pl.col("auction_share_revision_10s", "spread_bps").shift(-1).over("stock_id", "date_id")
    )

    def threshold(name):
        value = abs(nxt[name].to_numpy())
        cutoff = np.nanquantile(value[:m], 0.99)
        return np.where(np.isfinite(value[m:]), value[m:] > cutoff, np.nan)

    for task, outcome in (
        ("tail", a > 20),
        ("shock", threshold("auction_share_revision_10s")),
        ("stress", threshold("spread_bps")),
        (
            "large_error",
            abs(
                pl.read_parquet(ROOT / str(z.s) / "data.parquet")["baseline"]
                .tail(330000)
                .to_numpy()
                - y
            )
            > 20,
        ),
    ):
        use = np.isfinite(y) & np.isfinite(outcome)
        v = sig[task][n:].to_numpy()[use]
        e = outcome[use].astype(int)
        high = v >= np.quantile(v, 0.90)
        rows.append(
            dict(
                task=task,
                n=len(e),
                rate=e.mean(),
                probability=v.mean(),
                top=high.mean(),
                precision=e[high].mean(),
                auc=roc_auc_score(e, v),
                ap=average_precision_score(e, v),
                brier=np.mean((v - e) ** 2),
                oracle_const=e.mean() * (1 - e.mean()),
            )
        )
    pl.DataFrame(rows).write_csv(z.path / "probability_diagnostics.csv")
    val = sig["magnitude"][n:].to_numpy()
    hit = a > 20
    return dict(
        large_count=int(hit.sum()),
        sign_accuracy=np.mean((sign[hit] > 0.5) == (y[hit] > 0)),
        always_positive=np.mean(y[hit] > 0),
        scale_mae=np.nanmean(abs(a - val)),
        scale_ref=np.nanmean(abs(a - np.median(abs(z.y[z.tr])))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dates", type=int, nargs="*")
    args = parser.parse_args()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        source = load_data(CSV).filter(pl.col("date_id").is_between(210, 479)).sort(KEY)
        raw_stats(source)
        for start in args.dates or STARTS:
            import time

            while not (LOCAL / str(start) / "signals.parquet").exists():
                time.sleep(10)
            fold = Fold(start)
            sig, leaders = balanced(pl.read_parquet(fold.path / "signals.parquet"), fold.n)
            leaders.write_csv(fold.path / "leaders.csv")
            assert sig.select(KEY).equals(fold.f.select(KEY))
            pred = predictions(start)
            d = dict(
                start=start,
                **integrity(source, fold),
                **outcomes(fold, sig, pred),
                **auxiliary(fold, sig),
            )
            (fold.path / "checks.json").write_text(json.dumps(d, default=float, indent=2))
            print(start, d["episodes"], d["tail"], d["reconstruction_mae"], flush=True)
            del fold, sig, pred
            gc.collect()
