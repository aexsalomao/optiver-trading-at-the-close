"""Score frozen outlier trials against the same untouched finite validation targets."""

import argparse
import json
from functools import lru_cache

import numpy as np
import polars as pl

from analysis.index_screen import center
from analysis.outlier_diagnostics import ARCHIVE, NAMES, predictions
from analysis.outlier_inventory import LOCAL, PUBLIC, STARTS
from analysis.tune_panels import FOLDS, LATER, ROOT

SEEDS = (2026, 2027, 2028)


def records(key, dates=STARTS):
    frames = []
    for s in dates:
        df = pl.read_csv(LOCAL / str(s) / f"{key}.csv", infer_schema_length=None)
        frames.append(df.with_columns(start=pl.lit(s)))
    return pl.concat(frames, how="diagonal_relaxed")


def check(s):
    return json.loads((LOCAL / str(s) / "checks.json").read_text())


def diagnostics(keys):
    pl.read_csv(LOCAL / "raw.csv").write_csv(PUBLIC / "raw.csv")
    pl.DataFrame([check(s) for s in STARTS]).write_csv(PUBLIC / "checks.csv")
    for key in keys:
        records(key).write_csv(PUBLIC / f"{key}.csv")


@lru_cache(maxsize=5)
def window(s):
    v = pl.read_parquet(
        ROOT / str(s) / "data.parquet", columns=["target", "seconds_in_bucket"]
    ).tail(330000)
    y = v["target"].to_numpy().astype(np.float64)
    return y, np.isfinite(y), abs(y) > check(s)["cut"], v["seconds_in_bucket"].to_numpy() >= 490


def daily(values):
    return np.nansum(values.reshape(30, 11000), axis=1, dtype=np.float64)


def paired(y, good, tail, late, baseline, candidate):
    assert baseline.shape == candidate.shape == y.shape
    assert np.isfinite(baseline).all() and np.isfinite(candidate).all()
    a = abs(y - baseline)
    b = abs(y - candidate)
    gap = a - b
    body = good & ~tail
    return dict(
        n=daily(good),
        ref=daily(a),
        loss=daily(b),
        gain=daily(gap),
        tail_n=daily(good & tail),
        tail_gain=daily(np.where(tail, gap, 0)),
        late_n=daily(good & late),
        late_gain=daily(np.where(late, gap, 0)),
        changed=daily(good & (baseline != candidate)),
        movement=daily(np.where(body, abs(candidate - baseline), 0)),
    )


def intervals(gain, n, days=5, draws=5000):
    """Resample contiguous non-overlapping blocks within each forecast month, in pairs."""
    assert 30 % days == 0
    k = 30 // days
    shape = (len(n) // 30, k, days)
    size = n.reshape(shape).sum(2)
    delta = gain.reshape(shape).sum(2)
    counts = np.random.default_rng(5527).multinomial(k, np.ones(k) / k, size=(draws, len(size)))
    r = (counts * delta).sum((1, 2)) / (counts * size).sum((1, 2))
    return np.quantile(r, [0.025, 0.975])


def summary(data, dates):
    n, ref, gains = (data[key] for key in ("n", "ref", "gain"))
    q = intervals(gains, n)
    v = gains.reshape(-1, 30).sum(1) / n.reshape(-1, 30).sum(1)
    return dict(
        n=int(n.sum()),
        control=ref.sum() / n.sum(),
        mae=data["loss"].sum() / n.sum(),
        delta=gains.sum() / n.sum(),
        lo=q[0],
        hi=q[1],
        **{f"d{s}": p for s, p in zip(dates, v, strict=True)},
        wins=int((v > 0).sum()),
        days=int((gains > 0).sum()),
        changed=int(data["changed"].sum()),
        tail=data["tail_gain"].sum() / data["tail_n"].sum(),
        body=(gains.sum() - data["tail_gain"].sum()) / (n.sum() - data["tail_n"].sum()),
        late=data["late_gain"].sum() / data["late_n"].sum(),
        shift=data["movement"].sum() / (n.sum() - data["tail_n"].sum()),
    )


def family(name):
    if name.startswith("y_"):
        return "labels"
    if name.startswith(("drop", "random")):
        return "influence"
    if name.startswith(("w_", "loss_")):
        return "objective"
    if name.startswith("x_") and name != "x_cell_split":
        return "inputs"
    if name.startswith(("upper", "lower")):
        return "specialist"
    if name.startswith(("hard", "soft")):
        return "gate"
    if name.startswith("peer_"):
        return "peers"
    if name.startswith("risk_") and name != "risk_scores":
        return "risk"
    if name.startswith("mix_"):
        return "joint"
    return "indicators"


def load_mean(paths):
    return np.mean([np.load(f) for f in paths], axis=0, dtype=np.float64)


def neural(s, cap, panel, name, seeds):
    path = ARCHIVE if cap == "6" else LOCAL / "neural" / cap
    return load_mean(path / f"{s}_{panel}_{name}_A_{k}_5.npy" for k in seeds)


@lru_cache(maxsize=5)
def tree(s):
    return predictions(s)["tree"].astype(np.float64)


def matched_shares(high, slope):
    flag = np.asarray(high, dtype=float).reshape(-1, 200)
    return (0.5 + slope * (flag - flag.mean(1, keepdims=True))).ravel()


def gates(s, keep):
    """Vary the existing 25% TCN allocation using scores observable at prediction time."""
    forecasts = predictions(s)
    tree_p = forecasts["tree"]
    spread = forecasts["a5"] - tree_p
    ref = forecasts["blend"]
    mass = pl.read_parquet(ROOT / str(s) / "data.parquet", columns=["index_weight"]).tail(330000)
    w = mass["index_weight"].to_numpy()
    for share in (0.0, 0.25, 0.30, 0.35, 0.40, 0.45, 0.5, 0.55, 0.6, 0.75, 1.0):
        if not keep or share == 0.5:
            yield "fixed", str(share), ref, ref if share == 0.25 else tree_p + share * spread
    scores = pl.read_parquet(LOCAL / str(s) / "signals.parquet", columns=["tail", "mcd", "shrink"])
    for score in scores.columns:
        a = scores[score].to_numpy()
        for q in (0.8, 0.9, 0.95, 0.99):
            high = a[-330000:] > np.quantile(a[:-330000], q)
            for share in (0.0, 0.5, 1.0):
                name = f"{score}_{q}_{share}"
                if keep and name not in keep:
                    continue
                candidate = tree_p + np.where(high, share, 0.25) * spread
                yield "allocation", name, ref, center(candidate, w)
            for slope in (-0.25, 0.25, 0.5):
                name = f"tilt_{score}_{q}_{slope}"
                if keep and name not in keep:
                    continue
                candidate = tree_p + matched_shares(high, slope) * spread
                yield "tilt", name, tree_p + 0.5 * spread, center(candidate, w)


def trials(s, group, seeds, keep=None):
    root = LOCAL / str(s)
    if group == "contrasts":
        # Same-date loss gaps isolate the second intervention in a joint change.
        t = tree(s)
        ref = neural(s, "6", "clean", "tcn", seeds)
        robust = neural(s, "huber6", "clean", "tcn", seeds)
        yield "combined", "half_huber", 0.75 * t + 0.25 * ref, (t + robust) / 2
        yield "combined", "weight_given_huber", 0.75 * t + 0.25 * robust, (t + robust) / 2
        yield "combined", "loss_given_half", (t + ref) / 2, (t + robust) / 2
        for name, control, arm in [
            ("excess", "x_cell_add", "x_cell_split"),
            ("joint", "loss_huber6", "mix_xyfr"),
        ]:
            yield (
                "combined",
                name,
                load_mean(root / f"screen_{k}" / f"{control}.npy" for k in seeds),
                load_mean(root / f"screen_{k}" / f"{arm}.npy" for k in seeds),
            )
    elif group == "placebo":
        for name, control, arm in [
            ("x", "random_x", "drop_x"),
            ("y", "random_rows", "drop_y"),
            ("dates", "random_days", "drop_days"),
            ("cluster", "random_cluster", "drop_cluster"),
            ("median", "peer_mean", "peer_median"),
            ("trim", "peer_mean", "peer_trim"),
            ("winsor", "peer_mean", "peer_winsor"),
            ("huber", "peer_mean", "peer_huber"),
            ("loo", "peer_mean", "peer_loo"),
            ("index", "peer_mean", "peer_index"),
        ]:
            yield (
                "paired",
                name,
                np.load(root / "screen_2026" / f"{control}.npy"),
                np.load(root / "screen_2026" / f"{arm}.npy"),
            )
    elif group == "screen":

        def read(name):
            return load_mean(root / f"screen_{k}" / f"{name}.npy" for k in seeds)

        ref = read("base")
        for name in keep or sorted(f.stem for f in (root / "screen_2026").glob("*.npy")):
            if name != "base":
                yield "screen", name, ref, read(name)
    elif group == "allocation":
        yield from gates(s, keep)
    elif group == "transfer":
        original = neural(s, "6", "clean", "tcn", seeds)
        padding = neural(s, "padding", "clean", "tcn", seeds)
        extra = neural(s, "local13", "clean", "tcn", seeds)
        for key, base, alt in [
            ("padding", original, padding),
            ("local13", original, extra),
            ("matched", padding, extra),
            ("huber6", original, neural(s, "huber6", "clean", "tcn", seeds)),
            ("open", original, neural(s, "open", "clean", "tcn", seeds)),
        ]:
            for fraction in (1.0, 0.25, 0.5):
                offset = (1 - fraction) * tree(s)
                yield f"share_{fraction}", key, offset + fraction * base, offset + fraction * alt
    elif group == "tree":
        ref = np.load(root / "tree_base.npy")
        for name in ("tree_cap", "tree_y20", "tree_risk", "tree_robust"):
            yield "tree", name, ref, np.load(root / f"{name}.npy")
    else:
        if group == "initial":
            for name in NAMES:
                yield (
                    "full",
                    name,
                    neural(s, "6", "full", name, seeds),
                    neural(s, "3", "full", name, seeds),
                )
        ref = neural(s, "6", "clean", "tcn", seeds)
        options = keep or (
            ["3", "4", "y20"] if group == "initial" else ["3", "4", "8", "12", "open", "y20"]
        )
        for cap in options:
            pred = neural(s, cap, "clean", "tcn", seeds)
            yield "tcn", cap, ref, pred
            yield "blend", cap, 0.75 * tree(s) + 0.25 * ref, 0.75 * tree(s) + 0.25 * pred


def evaluate(group, dates, seeds, keep=None):
    stats = {}
    for s in dates:
        keys = []
        for model, name, ref, candidate in trials(s, group, seeds, keep):
            k = (model, name)
            keys.append(k)
            stats.setdefault(k, []).append(paired(*window(s), ref, candidate))
        if set(keys) != set(stats):
            raise ValueError(f"Incomplete {s}")
    rows, by_day = [], []
    for (model, name), values in stats.items():
        assert len(values) == len(dates)
        data = {k: np.concatenate([v[k] for v in values]) for k in values[0]}
        meta = dict(
            model=model,
            arm=name,
            family=family(name) if model == "screen" else model,
            seeds=len(seeds),
            period="later" if dates[0] == LATER else "four",
        )
        rows.append({**meta, **summary(data, dates)})
        by_day.append(
            pl.DataFrame(
                dict(date=np.concatenate([np.arange(s, s + 30) for s in dates]), **data)
            ).with_columns(**{k: pl.lit(v) for k, v in meta.items()})
        )
    return pl.DataFrame(rows), pl.concat(by_day)


def walk_forward(daily_scores):
    # Only use previous out-of-sample losses to select a trial. The control wins ties.
    runs = daily_scores.filter(
        (pl.col("model") == "screen")
        & (pl.col("seeds") == 1)
        & ~pl.col("family").is_in(["specialist", "influence"])
    )
    rows = []
    for s in FOLDS:
        prior = (
            runs.filter(pl.col("date") < s)
            .group_by("arm")
            .agg(pl.col("gain").sum())
            .sort(["gain", "arm"], descending=[True, False])
        )
        choice = "base" if prior.is_empty() or prior["gain"][0] <= 0 else prior["arm"][0]
        block = runs.filter(pl.col("date").is_between(s, s + 29))
        group = block.filter(pl.col("arm") == choice) if choice != "base" else block.head(30)
        ref = group["ref"].sum()
        n = group["n"].sum()
        g = 0 if choice == "base" else group["gain"].sum()
        rows.append(
            dict(start=s, choice=choice, n=int(n), ref=ref / n, mae=(ref - g) / n, delta=g / n)
        )
    return pl.DataFrame(rows)


def finalists(metrics):
    # Limit additional seed replays to four distinct, deployable comparisons.
    def best(group):
        sub = metrics.filter(pl.col("family").is_in(group)).sort(["mae", "arm"])
        return sub["arm"][0]

    return dict(
        cap=best_cap(metrics),
        transfer=best_transfer(metrics),
        keep=[
            best(g)
            for g in (
                ["inputs"],
                ["labels", "objective"],
                ["indicators", "peers"],
                ["risk", "joint", "gate"],
            )
        ],
    )


def best_cap(metrics):
    return metrics.filter(
        (pl.col("model") == "blend") & pl.col("arm").is_in(["3", "4", "8", "12", "open"])
    ).sort(["mae", "arm"])["arm"][0]


def best_transfer(metrics):
    return metrics.filter(
        (pl.col("model") == "blend") & pl.col("arm").is_in(["huber6", "asinh3"])
    ).sort(["mae", "arm"])["arm"][0]


def replay_names(names):
    extra = []
    for name in names:
        if name.startswith(("hard", "soft")):
            extra.extend(["upper" + name[4:], "lower" + name[4:]])
    return names + extra


def simultaneous(days):
    """Approximate simultaneous bands using common centered, standardized block resamples."""
    groups = days.filter(pl.col("period") == "four").partition_by("model", "seeds")
    rows = []
    for frame in groups:
        group = frame.sort(["arm", "date"])
        names = group["arm"].unique(maintain_order=True)
        sizes = group["n"].to_numpy().reshape(-1, 120)
        assert np.all(sizes == sizes[0])
        n = sizes[0]
        gain = group["gain"].to_numpy().reshape(-1, 120)
        point = gain.sum(1) / n.sum()
        row = dict(model=group["model"][0], seeds=group["seeds"][0])
        for length in (1, 5, 10):
            k = 30 // length
            freq = np.random.default_rng(5527).multinomial(k, np.ones(k) / k, size=(5000, 4))
            draw = freq.reshape(5000, -1).astype(float)
            trials = draw @ gain.reshape(len(names), -1, length).sum(2).T
            trials /= (draw @ n.reshape(-1, length).sum(1))[:, None]
            se = trials.std(axis=0, ddof=1)
            maximum = np.max(abs(trials - point) / np.maximum(se, 1e-12), axis=1)
            width = np.quantile(maximum, 0.95) * se
            for i, name in enumerate(names):
                rows.append(
                    dict(
                        **row,
                        arm=name,
                        block=length,
                        count=len(names),
                        delta=point[i],
                        lower=point[i] - width[i],
                        upper=point[i] + width[i],
                    )
                )
    return pl.DataFrame(rows)


def allocation():
    earlier, daily_scores = evaluate("allocation", FOLDS, SEEDS)
    best = earlier.filter(pl.col("model") == "allocation").sort(["mae", "arm"])["arm"][0]
    tilt = earlier.filter(pl.col("model") == "tilt").sort(["mae", "arm"])["arm"][0]
    later, later_daily = evaluate("allocation", (LATER,), SEEDS, [best, tilt])
    pl.concat([earlier, later], how="diagonal_relaxed").write_csv(PUBLIC / "allocation.csv")
    pl.concat([daily_scores, later_daily]).write_csv(PUBLIC / "allocation_days.csv")
    simultaneous(daily_scores).write_csv(PUBLIC / "allocation_bands.csv")


def transfer():
    four, days = evaluate("transfer", FOLDS, SEEDS)
    later, late_days = evaluate("transfer", (LATER,), SEEDS)
    pl.concat([four, later], how="diagonal_relaxed").write_csv(PUBLIC / "transfer.csv")
    pl.concat([days, late_days]).write_csv(PUBLIC / "transfer_days.csv")
    simultaneous(days).write_csv(PUBLIC / "transfer_bands.csv")


def contrasts():
    earlier, days = evaluate("contrasts", FOLDS, SEEDS)
    later, late_days = evaluate("contrasts", (LATER,), SEEDS)
    paired_results, comparison = evaluate("placebo", FOLDS, SEEDS[:1])
    pl.concat([earlier, paired_results, later], how="diagonal_relaxed").write_csv(
        PUBLIC / "contrasts.csv"
    )
    pl.concat([days, comparison, late_days]).write_csv(PUBLIC / "contrast_days.csv")


def main(mode):
    PUBLIC.mkdir(exist_ok=True, parents=True)
    if mode in ("contrasts", "all"):
        contrasts()
    if mode == "contrasts":
        return
    if mode in ("transfer", "all"):
        transfer()
    if mode == "transfer":
        return
    if mode in ("allocation", "all"):
        allocation()
    if mode == "allocation":
        return
    if mode in ("diagnostics", "all"):
        diagnostics(
            [
                "scores",
                "leaders",
                "errors",
                "lorenz",
                "segments",
                "propagation",
                "probability_diagnostics",
            ]
        )
    if mode in ("fields", "all"):
        records("fields").write_csv(PUBLIC / "fields.csv")
    if mode in ("fields", "diagnostics"):
        return
    results = [evaluate("initial", FOLDS, SEEDS[:1])]
    if mode != "initial":
        results.append(evaluate("screen", FOLDS, SEEDS[:1]))
    if mode in ("select", "all"):
        results.append(evaluate("caps", FOLDS, SEEDS[:1], ["8", "12", "open", "asinh3", "huber6"]))
        choice = finalists(pl.concat([x for x, _ in results]))
        print(choice, replay_names(choice["keep"]))
        if mode == "all":
            for dates in (FOLDS, (LATER,)):
                results.extend(
                    [
                        evaluate("final", dates, SEEDS, [choice["cap"], choice["transfer"]]),
                        evaluate("screen", dates, SEEDS, choice["keep"]),
                        evaluate("tree", dates, SEEDS[:1]),
                    ]
                )
    metrics = pl.concat([x for x, _ in results], how="diagonal_relaxed")
    days = pl.concat([d for _, d in results])
    path = PUBLIC if mode == "all" else LOCAL
    metrics.write_csv(path / "ablations.csv")
    days.write_csv(path / "daily.csv")
    if mode != "initial":
        walk_forward(days).write_csv(path / "sequential.csv")
        simultaneous(days).write_csv(path / "bands.csv")
    for item in metrics.filter((pl.col("model") != "screen") | (pl.col("seeds") == 3)).iter_rows(
        named=True
    ):
        print(
            item["model"],
            item["arm"],
            item["period"],
            item["seeds"],
            *[round(item[k], 7) for k in ("control", "mae", "delta", "lo", "hi", "tail")],
            item["wins"],
            item["changed"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "mode",
        choices=[
            "initial",
            "diagnostics",
            "fields",
            "screen",
            "select",
            "allocation",
            "transfer",
            "contrasts",
            "all",
        ],
        default="all",
        nargs="?",
    )
    main(p.parse_args().mode)
