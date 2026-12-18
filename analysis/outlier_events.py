"""Offline event paths, persistence controls and risk calibration on untouched validation days."""

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.outlier_common import KEY, TIME, read
from analysis.outlier_diagnostics import predictions
from analysis.outlier_inventory import LOCAL, PUBLIC, STARTS
from analysis.outlier_report import check


def first_crossings(a, threshold):
    """First observed crossing per stock-day with room for a 60-second window on each side."""
    mask = np.zeros_like(a, dtype=bool)
    mask[:, 1:] = (a[:, 1:] > threshold) & (a[:, :-1] <= threshold)
    day, tick, stock = np.where(mask & (mask.cumsum(1) == 1))
    keep = (tick >= 6) & (tick < a.shape[1] - 6)
    return day[keep], tick[keep], stock[keep]


def paths(s, f, v):
    limit = np.nanquantile(abs(f["far_gap"].to_numpy()), 0.99)

    def cube(k):
        return v[k].to_numpy().reshape(30, 55, 200)

    a = abs(cube("far_gap"))
    d, t, i = first_crossings(a, limit)
    for step in range(-6, 7):
        for name in ("far_gap", "near_gap", "spread_bps", "wap_return_10s", "target"):
            values = abs(cube(name)[d, t + step, i])
            q = np.nanquantile(values, [0.25, 0.5, 0.75, 0.9])
            yield dict(
                start=s,
                threshold=limit,
                lag=10 * step,
                field=name,
                total=len(d),
                n=np.isfinite(values).sum(),
                q25=q[0],
                median=q[1],
                q75=q[2],
                p90=q[3],
            )


def persist(s, f, v, sig):
    prev = f.filter(pl.col("date_id") >= s - 60)
    for key, field in (("stress", "spread_bps"), ("shock", "auction_share_revision_10s")):
        past = (
            prev.select(pl.col(field).shift(-1).over("stock_id", "date_id")).to_series().to_numpy()
        )
        q = np.nanquantile(abs(past), 0.99)
        series = abs(v[field].to_numpy().reshape(30, 55, 200))
        now = series[:, :-1].ravel()
        nxt = series[:, 1:].ravel()
        pred = sig[key].to_numpy().reshape(30, 55, 200)[:, :-1].ravel()
        valid = np.isfinite(v["target"].to_numpy().reshape(30, 55, 200)[:, :-1].ravel() + nxt + now)
        for group, use in (("all", valid), ("quiet_now", valid & (now <= q))):
            truth = nxt[use] > q
            baseline = now[use] > q
            yield dict(
                start=s,
                task=key,
                group=group,
                n=len(truth),
                threshold=q,
                events=truth.sum(),
                repeats=(truth & baseline).sum(),
                auc_raw=roc_auc_score(truth, now[use]),
                auc_prior=roc_auc_score(truth, pred[use]),
                rate=truth.mean(),
            )


def stratify(s, v, sig):
    y = v["target"].to_numpy()
    p = sig["tail"].to_numpy()
    good = np.isfinite(y)
    pred = predictions(s)["blend"]
    thresholds = np.quantile(p[good], np.arange(1, 10) / 10)
    bins = np.searchsorted(thresholds, p, side="right")
    tail = abs(y) > check(s)["cut"]
    labels = {f"risk_{k + 1}": bins == k for k in range(10)}
    labels.update(body=~tail, tail=tail, all=good, far_1000=abs(v["far_gap"].to_numpy()) > 1000)
    for group, use in labels.items():
        use = use & good
        r = pred[use] - y[use]
        yield dict(
            start=s,
            group=group,
            n=len(r),
            p=p[use].mean(),
            event=(abs(y[use]) > 20).mean(),
            target=abs(y[use]).mean(),
            hit=(y[use] * pred[use] > 0).mean(),
            absolute=abs(r).sum(),
            squared=np.square(r).sum(),
            mae=abs(r).mean(),
            bias=r.mean(),
            median=np.median(abs(r)),
        )


def main():
    out = {name: [] for name in ("events", "persistence", "strata")}
    for s in STARTS:
        a = read(s - 120, s + 29)
        f = a.head(len(a) - 330000)
        v = a.tail(330000)
        sig = pl.read_parquet(
            LOCAL / str(s) / "signals.parquet", columns=[*KEY, "stress", "shock", "tail"]
        ).tail(330000)
        assert sig.select(KEY).equals(v.select(KEY))
        assert (v[TIME].to_numpy().reshape(30, 55, 200) == np.arange(55)[None, :, None] * 10).all()
        out["events"].extend(paths(s, f, v))
        out["persistence"].extend(persist(s, f, v, sig))
        out["strata"].extend(stratify(s, v, sig))
    for key, rows in out.items():
        pl.DataFrame(rows).write_csv(PUBLIC / f"{key}.csv")


if __name__ == "__main__":
    PUBLIC.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1):
        main()
