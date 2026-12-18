"""Recompute every JEPA comparison from forecasts, aggregate by date and publish only totals."""

import json
from dataclasses import replace

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.jepa_data import CLOCK, FOLDS, OUT, PUBLIC, ROOT, STOCKS, TICKS
from analysis.jepa_train import SEED, Trial, design
from analysis.outlier_common import KEY
from analysis.outlier_inventory import LOCAL
from analysis.outlier_report import SEEDS, intervals, neural, tree
from analysis.synthetic_index import RAW


def sums(x: np.ndarray) -> np.ndarray:
    return np.nansum(x.reshape(30, CLOCK), axis=1, dtype=np.float64)


def comparison(
    y: np.ndarray,
    pred: np.ndarray,
    control: np.ndarray,
    long: np.ndarray,
    anchor: np.ndarray,
    tail: float,
) -> dict[str, np.ndarray]:
    row = np.arange(len(y)) // STOCKS % TICKS
    release = (row >= 24) & (row < 30)
    late = row >= 49
    good = np.isfinite(y)
    loss = abs(pred - y)
    diff = abs(control - y) - loss
    rare = abs(y) > tail

    def mix(p: np.ndarray) -> np.ndarray:
        return abs(0.9 * anchor + 0.1 * p - y)

    blended = mix(pred)
    return dict(
        n=sums(good),
        loss=sums(loss),
        gain=sums(diff),
        vs_long=sums(abs(long - y) - loss),
        ref_loss=sums(abs(anchor - y)),
        blend_loss=sums(blended),
        blend_gain=sums(abs(anchor - y) - blended),
        blend_scratch=sums(mix(control) - blended),
        blend_long=sums(mix(long) - blended),
        tail_gain=sums(diff * rare),
        tail_n=sums(rare & good),
        late_gain=sums(diff * late),
        late_n=sums(late & good),
        release_gain=sums(diff * release),
        release_n=sums(release & good),
    )


def fold(s: int, raw: pl.DataFrame) -> tuple[pl.DataFrame, list[dict]]:
    folder = OUT / str(s) / str(SEED)
    panel = pl.read_parquet(ROOT / str(s) / "data.parquet")
    hist = raw.filter(pl.col("date_id").is_between(s - 120, s - 1), pl.col("target").is_finite())
    test = raw.filter(pl.col("date_id").is_between(s, s + 29))
    expected = pl.concat([hist, test])
    assert panel.select(KEY).equals(expected.select(KEY)) and len(test) == 30 * CLOCK
    np.testing.assert_array_equal(panel["target"].to_numpy(), expected["target"].to_numpy())
    y = test["target"].to_numpy()
    tail = np.quantile(abs(hist["target"].to_numpy()), 0.99)
    w = panel["index_weight"].tail(len(test)).to_numpy().reshape(-1, STOCKS)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-10)
    reference = (tree(s) + neural(s, "huber6", "clean", "tcn", SEEDS)) / 2
    metadata = []

    def read(t: Trial) -> np.ndarray:
        return np.load(folder / f"{t.name}.npy").astype(float)

    daily = []
    for t in design():
        info = json.loads((folder / f"{t.name}.json").read_text())
        assert info["train"] == len(hist) and info["labels"] == np.isfinite(y).sum()
        p = read(t)
        assert p.shape == y.shape and np.isfinite(p).all()
        center = float(np.max(abs((w * p.reshape(w.shape)).sum(1))))
        error = abs(float(np.nanmean(abs(p - y))) - info["mae"])
        assert center < 1e-5 and error < 1e-9
        trace = info.pop("objective")
        metadata.append(
            dict(
                arm=t.name,
                **info,
                max_center=center,
                mae_error=error,
                **{f"pre_{j + 1}": x for j, x in enumerate(trace)},
            )
        )
        v = comparison(
            y, p, read(replace(t, task="scratch")), read(replace(t, task="long")), reference, tail
        )
        daily.append(
            pl.DataFrame(v).with_columns(
                date=np.arange(s, s + 30), start=pl.lit(s), arm=pl.lit(t.name)
            )
        )
    return pl.concat(daily), metadata


def stats(d: pl.DataFrame) -> dict:
    d = d.sort("date")
    n = int(d["n"].sum())

    def rate(k: str) -> float:
        return float(d[k].sum()) / n

    out = dict(n=int(n), mae=rate("loss"), reference=rate("ref_loss"), blend=rate("blend_loss"))
    for k in ("gain", "vs_long", "blend_gain", "blend_scratch", "blend_long"):
        v = d[k].to_numpy()
        lo, hi = intervals(v, d["n"].to_numpy())
        out[k] = rate(k)
        out[k + "_lo"] = lo
        out[k + "_hi"] = hi
        out[k + "_wins"] = int((v.reshape(-1, 30).sum(1) > 0).sum())
        out[k + "_days"] = int((v > 0).sum())
    for k in ("late", "release", "tail"):
        out[k] = float(d[k + "_gain"].sum()) / int(d[k + "_n"].sum())
    return out


def contrasts(d: pl.DataFrame) -> pl.DataFrame:
    base = "13_tcn_"
    pairs = [
        (base + "future", base + "shuffle"),
        (base + "future", base + "raw"),
        (base + "release", base + "placebo"),
        (base + "release", base + "future"),
        (base + "multi", base + "future"),
        (base + "fast", base + "future"),
        (base + "mid", base + "future"),
        (base + "masked", base + "future"),
        (base + "views", base + "future"),
        (base + "views", base + "masked"),
        (base + "relative", base + "future"),
        ("13_auction_hierarchy", "13_auction_future"),
        ("13_graph_peer", "13_graph_future"),
    ]
    rows = []
    for a, b in pairs:
        x = d.filter(pl.col("arm") == a).sort("date")
        y = d.filter(pl.col("arm") == b).sort("date")
        assert a.rsplit("_", 1)[0] == b.rsplit("_", 1)[0]
        for k in ("loss", "blend_loss", "release", "late", "tail"):
            if k in ("loss", "blend_loss"):
                gains = (y[k] - x[k]).to_numpy()
                n = x["n"].to_numpy()
            else:
                # The common S4 control cancels on the paired slice.
                gains = (x[k + "_gain"] - y[k + "_gain"]).to_numpy()
                n = x[k + "_n"].to_numpy()
            lo, hi = intervals(gains, n)
            rows.append(
                dict(
                    candidate=a,
                    control=b,
                    metric=k,
                    gain=gains.sum() / n.sum(),
                    lo=lo,
                    hi=hi,
                    wins=int((gains.reshape(4, 30).sum(1) > 0).sum()),
                )
            )
    return pl.DataFrame(rows)


def family_bounds(days: pl.DataFrame) -> pl.DataFrame:
    """Common resamples, adjusted across the pretrained alternatives for each estimand."""
    use = [t.name for t in design() if t.task not in ("scratch", "long")]
    by_arm = days.filter(pl.col("arm").is_in(use)).sort(["arm", "date"])
    m = len(use)
    n = by_arm["n"].to_numpy()[:120].reshape(24, 5).sum(1)
    freq = (
        np.random.default_rng(5527)
        .multinomial(6, np.full(6, 1 / 6), size=(5000, 4))
        .reshape(-1, 24)
    )
    rows = []
    for name in ("gain", "vs_long", "blend_gain", "blend_scratch", "blend_long"):
        loss = by_arm[name].to_numpy().reshape(m, 24, 5).sum(2)
        est = loss.sum(1) / n.sum()
        reps = (freq @ loss.T) / (freq @ n)[:, None]
        std = reps.std(0, ddof=1)
        width = std * np.quantile(np.max(abs(reps - est) / std.clip(1e-12), axis=1), 0.95)
        for j, k in enumerate(sorted(use)):
            rows.append(
                dict(
                    metric=name,
                    arm=k,
                    gain=est[j],
                    lower=est[j] - width[j],
                    upper=est[j] + width[j],
                )
            )
    return pl.DataFrame(rows)


def transfer(start: int) -> pl.DataFrame:
    """Compare the fixed tree with and without frozen random and pretrained features."""
    frame = pl.read_parquet(ROOT / str(start) / "data.parquet").tail(30 * CLOCK)
    y = frame["target"].to_numpy()
    w = frame["index_weight"].to_numpy().reshape(-1, STOCKS)
    folder = OUT / str(start) / str(SEED)
    data = dict(date=np.arange(start, start + 30), n=sums(np.isfinite(y)))
    for name, path in (
        ("base", LOCAL / str(start) / "tree_base.npy"),
        ("random", folder / "tree_scratch.npy"),
        ("future", folder / "tree_future.npy"),
    ):
        p = np.load(path).astype(float)
        assert p.shape == y.shape and np.isfinite(p).all()
        np.testing.assert_allclose((w * p.reshape(w.shape)).sum(1), 0, atol=1e-5)
        data[name] = sums(abs(y - p))
    return pl.DataFrame(data)


def tree_summary(days: pl.DataFrame) -> pl.DataFrame:
    rows = []
    n = days["n"].to_numpy()
    for a, b in (("future", "base"), ("random", "base"), ("future", "random")):
        x = days[a].to_numpy()
        y = days[b].to_numpy()
        delta = y - x
        lo, hi = intervals(delta, n)
        per = delta.reshape(-1, 30).sum(1) / n.reshape(-1, 30).sum(1)
        rows.append(
            dict(
                candidate=a,
                control=b,
                mae=x.sum() / n.sum(),
                baseline=y.sum() / n.sum(),
                gain=delta.sum() / n.sum(),
                lo=lo,
                hi=hi,
                days=int((delta > 0).sum()),
                **{f"d{s}": v for s, v in zip(FOLDS, per, strict=True)},
            )
        )
    return pl.DataFrame(rows)


def clock_control(start: int, table: pl.DataFrame) -> pl.DataFrame:
    """Compare surprise with a historical tick risk and quantify phase selection."""
    history = pl.read_parquet(ROOT / str(start) / "data.parquet").filter(
        pl.col("date_id") < start,
        pl.col("seconds_in_bucket") >= 60,
        pl.col("target").is_finite(),
    )
    rates = (
        history.group_by("seconds_in_bucket")
        .agg((pl.col("target").abs() > 20).mean().alias("risk"))
        .sort("seconds_in_bucket")
    )
    np.testing.assert_array_equal(rates["seconds_in_bucket"].to_numpy(), np.arange(60, 550, 10))
    rows = []
    for (signal, rule), v in table.filter(pl.col("start") == start).group_by("signal", "transform"):
        v = v.sort("second")
        np.testing.assert_array_equal(v["second"].to_numpy(), rates["seconds_in_bucket"].to_numpy())
        n = v["n"].to_numpy()
        hits = v["events"].to_numpy()
        count = v["flagged"].to_numpy()
        # Each tick has tied positive and negative cases. Weight by the actual held-out counts.
        weights = np.r_[hits, n - hits]
        y = np.repeat([1, 0], len(v))
        score = np.tile(rates["risk"].to_numpy(), 2)
        rows.append(
            dict(
                start=start,
                signal=signal,
                transform=rule,
                n=n.sum(),
                flagged=count.sum(),
                hits=v["hits"].sum(),
                expected_by_tick=(count * hits / n).sum(),
                clock_auc=roc_auc_score(y, score, sample_weight=weights),
                clock_ap=average_precision_score(y, score, sample_weight=weights),
            )
        )
    return pl.DataFrame(rows).sort("signal", "transform")


def report() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    raw = (
        pl.scan_csv(RAW, schema_overrides={"target": pl.Float64})
        .select(*KEY, pl.col("target").fill_nan(None))
        .filter(pl.col("date_id").is_between(210, 449))
        .sort(KEY)
        .collect()
    )
    dates = []
    fits = []
    for start in FOLDS:
        d, info = fold(start, raw)
        dates.append(d)
        fits.extend(info)
    days = pl.concat(dates)
    days.write_csv(PUBLIC / "daily.csv")
    pl.DataFrame(fits, infer_schema_length=None).write_csv(PUBLIC / "fits.csv")
    totals = []
    splits = []
    for t in design():
        subset = days.filter(pl.col("arm") == t.name)
        totals.append(dict(arm=t.name, kind=t.kind, size=t.size, task=t.task, **stats(subset)))
        for s in FOLDS:
            splits.append(dict(arm=t.name, start=s, **stats(subset.filter(pl.col("start") == s))))
    pl.DataFrame(totals).write_csv(PUBLIC / "summary.csv")
    pl.DataFrame(splits).write_csv(PUBLIC / "folds.csv")
    contrasts(days).write_csv(PUBLIC / "contrasts.csv")
    family_bounds(days).write_csv(PUBLIC / "bands.csv")
    tree_days = pl.concat([transfer(s) for s in FOLDS])
    tree_days.write_csv(PUBLIC / "tree_days.csv")
    tree_summary(tree_days).write_csv(PUBLIC / "trees.csv")
    for name in ("probes", "geometry", "surprise", "history", "clock"):
        tab = pl.concat(
            [
                pl.read_csv(OUT / str(s) / str(SEED) / f"{name}.csv", infer_schema_length=None)
                for s in FOLDS
            ],
            how="vertical_relaxed",
        )
        tab.write_csv(PUBLIC / f"{name}.csv")
        if name == "clock":
            pl.concat([clock_control(s, tab) for s in FOLDS]).write_csv(
                PUBLIC / "clock_control.csv"
            )
    print(
        len(fits),
        "fits checked",
        totals[0]["n"],
        "scored labels",
        totals[0]["reference"],
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report()
