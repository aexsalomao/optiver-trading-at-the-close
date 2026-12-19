"""Recompute forward MAE, fixed-weight mixtures, paired errors and aggregate-only evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.outlier_inventory import LOCAL
from analysis.outlier_report import SEEDS, neural, tree
from analysis.selection_data import ORIGINS, PUBLIC, WORK, Data
from analysis.selection_stability import turnover
from analysis.synthetic_index import RAW

JEPA = Path("artifacts/jepa")
SPECIAL = [
    "special_order",
    "special_imbalance",
    "market_only",
    "special_temporal",
    "expert_history",
    "special_risk",
]
S8 = ["tree", "tree200", "mrmr", "neural", "stable", "residual", "plus"]
CHECK = [
    "s8_wide_2026",
    "s8_wide_mean",
    "s8_plus_mean",
    "s8_tree_mean",
    "s8_random0_2026",
    "path_full",
    "path_unique",
    "path_clean",
    "path_wide",
    "path_raw",
    "path_derived",
    "path_numeric",
    "path_nominal",
    "path_lag_short",
    "path_lag_long",
    "path_top_residual",
    *["path_" + k for k in SPECIAL],
    *["s8_" + k + "_2026" for k in S8],
]


def anchor(s: int) -> np.ndarray:
    return 0.5 * (tree(s) + neural(s, "huber6", "clean", "tcn", SEEDS))


def regimes(data: Data) -> dict[str, np.ndarray]:
    wide = pl.read_parquet(
        LOCAL / str(data.s) / "wide.parquet", columns=["spread_bps", "recent_noise"]
    )
    t = data.t[data.n :]
    y = data.yval
    slices = dict(
        early=t < 24,
        release=(t >= 24) & (t < 30),
        middle=(t >= 30) & (t < 49),
        late=t >= 49,
        tail=abs(y) > np.quantile(abs(data.y[: data.n]), 0.99),
        major=data.mass.ravel() >= 0.02,
    )
    for name, k in [("spread", "spread_bps"), ("noise", "recent_noise")]:
        raw = wide[k].to_numpy()
        a, b = np.nanquantile(raw[: data.n], [0.25, 0.75])
        slices[name + "_low"] = raw[data.n :] <= a
        slices[name + "_high"] = raw[data.n :] >= b
    return slices


def totals(x: np.ndarray) -> np.ndarray:
    return np.nansum(x.reshape(30, 11000), axis=1, dtype=float)


def save_selection(data: Data, arm: str, ids: list[int]) -> dict:
    return dict(start=data.s, arm=arm, k=len(ids), ids=" ".join(map(str, ids)))


def review(data: Data, early: bool) -> tuple:
    s = data.s
    f = data.out
    pool = {
        p.stem: p
        for p in f.glob("*.npy")
        if p.stem.startswith(("path_", "wrap_", "s8_", "cb_", "a5_"))
    }
    if early:
        pool = {
            k: v
            for k, v in pool.items()
            if k.startswith(("path_", "wrap_", "s8_wide", "s8_random", "s8_compact", "s8_anchored"))
        }
    if not early:
        for key in [
            "cb_tree",
            "cb_plus",
            "cb_stacked",
            "cb_random0",
            "cb_wide",
            "a5_plus",
            "a5_tree",
            "a5_wide",
            *["s8_" + k + "_2026" for k in S8],
            *[f"s8_{v}_{seed}" for v in ("wide", "plus", "tree") for seed in SEEDS[1:]],
        ]:
            assert key in pool, key
    for k, v in [
        ("s8_wide_2026", "101_tcn_long"),
        ("s8_raw_2026", "13_tcn_long"),
        ("s8_full_2026", "1384_tcn_long"),
        ("s4_wide", "101_tcn_scratch"),
        ("s4_full", "1384_tcn_scratch"),
        ("s4_raw", "13_tcn_scratch"),
    ]:
        pool[k] = JEPA / str(s) / "2026" / (v + ".npy")

    def pred(key: str) -> np.ndarray:
        return np.load(pool[key]).astype(float)

    old = anchor(s)
    baseline = pred("s8_wide_2026")
    ref = 0.9 * old + 0.1 * baseline
    y = data.yval
    good = np.isfinite(y)
    error = abs(ref - y)
    base = np.nanmean(error)
    print(s, "reference", round(base, 7), len(pool), flush=True)
    maps = json.loads((f / "sets.json").read_text())
    choices = [save_selection(data, "path_" + k, lst) for k, lst in maps.items()]
    choices.extend(pl.read_csv(f / "extension.csv").to_dicts())
    choices.extend(pl.read_csv(f / "sensitivity.csv").to_dicts())
    mixed = {
        "s8_wide_mean": np.mean([pred("s8_wide_" + str(r)) for r in SEEDS], axis=0),
        "path_specialists": np.mean([pred("path_" + k) for k in SPECIAL], axis=0),
    }
    for variant in ("tree", "plus"):
        keys = [f"s8_{variant}_{seed}" for seed in SEEDS]
        if all(k in pool for k in keys):
            mixed[f"s8_{variant}_mean"] = np.mean([pred(k) for k in keys], axis=0)
    slices = regimes(data)
    train_99 = np.quantile(abs(data.y[: data.n]), 0.99)
    daily = []
    details = []
    segment = []
    stocks = []
    allocation = []
    for key in sorted([*pool, *mixed]):
        p = mixed[key] if key in mixed else pred(key)
        assert p.shape == (330000,) and np.isfinite(p).all()
        center = float(np.max(abs((p.reshape(-1, 200) * data.mass).sum(1))))
        if center > 1e-5:
            raise ValueError((s, key, center))
        loss = abs(p - y)
        blend = abs(0.9 * old + 0.1 * p - y)
        meta = f / (key + ".json")
        if meta.exists():
            info = json.loads(meta.read_text())
            recorded = info["mae"] if not key.startswith("a5_") else info["mae"]["5"]
            assert abs(np.nanmean(loss) - recorded) < 1e-5 and info["n"] == data.n
            choices.append(save_selection(data, key, info["items"]))
            details.append(
                dict(
                    start=s,
                    arm=key,
                    n=data.n,
                    mae=float(np.nanmean(loss)),
                    center=center,
                    parameters=info.get("parameters"),
                    seconds=info["seconds"],
                )
            )
        daily.append(
            pl.DataFrame(
                dict(
                    start=np.full(30, s),
                    date=np.arange(s, s + 30),
                    arm=[key] * 30,
                    n=totals(good).astype(int),
                    loss=totals(loss),
                    blend=totals(blend),
                    reference=totals(error),
                    product=totals((p - y) * (old - y)),
                    square=totals((p - y) ** 2),
                    old_square=totals((old - y) ** 2),
                )
            )
        )
        if key in CHECK:
            if key.startswith("s8_"):
                for share in (0.05, 0.10, 0.20):
                    trial = (1 - share) * old + share * p
                    fixed = (1 - share) * old + share * baseline
                    allocation.append(
                        dict(
                            start=s,
                            arm=key,
                            share=share,
                            n=int(good.sum()),
                            loss=float(np.nansum(abs(trial - y))),
                            matched=float(np.nansum(abs(fixed - y))),
                            reference=float(np.nansum(error)),
                        )
                    )
            for phase, take in slices.items():
                keep = take & good
                segment.append(
                    dict(
                        start=s,
                        arm=key,
                        slice=phase,
                        n=int(keep.sum()),
                        loss=loss[keep].sum(),
                        blended=blend[keep].sum(),
                        reference=error[keep].sum(),
                        tail_cut=train_99,
                    )
                )
            for i in range(200):
                by_stock = loss[i::200]
                stocks.append(
                    dict(
                        start=s,
                        arm=key,
                        stock=i,
                        n=int(good[i::200].sum()),
                        loss=np.nansum(by_stock),
                        blend=np.nansum(blend[i::200]),
                        reference=np.nansum(error[i::200]),
                    )
                )
    return (
        pl.concat(daily),
        pl.DataFrame(choices),
        pl.DataFrame(details, infer_schema_length=None),
        pl.DataFrame(segment),
        pl.DataFrame(stocks),
        pl.DataFrame(allocation),
    )


def summary(d: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    d = d.sort("arm", "date")
    arms = d["arm"].unique().sort().to_list()
    assert d.height == len(arms) * 120
    a = d["loss"].to_numpy().reshape(-1, 120)
    b = d["blend"].to_numpy().reshape(-1, 120)
    n = d["n"].to_numpy()[:120]
    ref = d["reference"].to_numpy()[:120]
    assert n.sum() == 1319944 and abs(ref.sum() / n.sum() - 6.09594794223) < 1e-8
    freq = (
        np.random.default_rng(5527).multinomial(6, np.ones(6) / 6, size=(5000, 4)).reshape(-1, 24)
    )
    denom = freq @ n.reshape(24, 5).sum(1)
    out = []
    splits = []
    for i, k in enumerate(arms):
        base = {
            "path": "path_wide",
            "s8": "s8_wide_2026",
            "s4": "s4_wide",
            "cb": "cb_wide",
            "a5": "a5_wide",
            "wrap": "wrap_static",
        }[k.split("_")[0]]
        diff = a[arms.index(base)] - a[i]
        daily = ref - b[i]
        loss = diff.reshape(4, 30).sum(1)
        gain = daily.reshape(4, 30).sum(1)

        def limits(values: np.ndarray) -> tuple:
            vals = (freq @ values.reshape(24, 5).sum(1)) / denom
            return tuple(np.quantile(vals, [0.025, 0.975]))

        lo, hi = limits(diff)
        blo, bhi = limits(daily)
        rows = d.slice(i * 120, 120)
        cosine = float(rows["product"].sum()) / np.sqrt(
            float(rows["square"].sum()) * float(rows["old_square"].sum())
        )
        out.append(
            dict(
                arm=k,
                control=base,
                mae=a[i].sum() / n.sum(),
                gain=diff.sum() / n.sum(),
                lo=lo,
                hi=hi,
                wins=int((loss > 1e-9).sum()),
                days=int((diff > 1e-9).sum()),
                blend=b[i].sum() / n.sum(),
                blend_gain=daily.sum() / n.sum(),
                blend_lo=blo,
                blend_hi=bhi,
                blend_wins=int((gain > 1e-9).sum()),
                blend_days=int((daily > 1e-9).sum()),
                error_cosine=cosine,
            )
        )
        for j, s in enumerate(ORIGINS):
            sl = slice(j * 30, (j + 1) * 30)
            splits.append(
                dict(
                    arm=k,
                    start=s,
                    n=n[sl].sum(),
                    mae=a[i, sl].sum() / n[sl].sum(),
                    gain=loss[j] / n[sl].sum(),
                    blend=b[i, sl].sum() / n[sl].sum(),
                    blend_gain=gain[j] / n[sl].sum(),
                )
            )
    return pl.DataFrame(out), pl.DataFrame(splits)


def prior(folds: pl.DataFrame) -> pl.DataFrame:
    """Freeze each 10% slot candidate before scoring its destination window."""
    candidates = ["s8_wide_2026", *["s8_" + k + "_2026" for k in S8]]
    rows = []
    for s in ORIGINS:
        hist = folds.filter(pl.col("start") < s, pl.col("arm").is_in(candidates))
        for rule in ("mae", "blend"):
            name = candidates[0]
            if hist.height:
                name = (
                    hist.group_by("arm")
                    .agg(((pl.col(rule) * pl.col("n")).sum() / pl.col("n").sum()).alias("v"))
                    .sort("v", "arm")["arm"][0]
                )
            row = folds.filter(pl.col("arm") == name, pl.col("start") == s).row(0, named=True)
            rows.append(dict(rule=rule, **row))
    return pl.DataFrame(rows)


def simultaneous(d: pl.DataFrame) -> pl.DataFrame:
    """Centered maximum bootstrap deviations for the fixed-slot comparison, three block lengths."""
    t = d.sort("arm", "date")
    arms = t["arm"].unique().sort().to_list()
    gain = (t["reference"] - t["blend"]).to_numpy().reshape(-1, 120)
    counts = t["n"].to_numpy()[:120]
    mean = gain.sum(1) / counts.sum()
    out = []
    for length in [1, 5, 10]:
        k = 30 // length
        freq = (
            np.random.default_rng(5527)
            .multinomial(k, np.ones(k) / k, size=(5000, 4))
            .reshape(-1, k * 4)
        )
        draws = (gain.reshape(len(arms), k * 4, length).sum(2) @ freq.T) / (
            freq @ counts.reshape(-1, length).sum(1)
        )
        radius = float(np.quantile(abs(draws - mean[:, None]).max(0), 0.95))
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=1)
        for i, arm in enumerate(arms):
            out.append(
                dict(
                    arm=arm,
                    block=length,
                    gain=mean[i],
                    lo=lo[i],
                    hi=hi[i],
                    family_lo=mean[i] - radius,
                    family_hi=mean[i] + radius,
                )
            )
    return pl.DataFrame(out)


def report(early: bool) -> None:
    folder = WORK / "preview" if early else PUBLIC
    folder.mkdir(exist_ok=True, parents=True)
    raw = (
        pl.scan_csv(RAW, schema_overrides={"target": pl.Float64})
        .filter(pl.col("date_id").is_between(210, 449))
        .select("date_id", "seconds_in_bucket", "stock_id", "target")
        .sort("date_id", "seconds_in_bucket", "stock_id")
        .collect()
    )
    pieces = []
    for s in ORIGINS:
        data = Data(s)
        rows = raw.filter(
            pl.col("date_id").is_between(s - 120, s + 29),
            (pl.col("date_id") >= s) | pl.col("target").is_finite(),
        )
        assert rows.select("date_id", "seconds_in_bucket", "stock_id").equals(
            data.frame.select("date_id", "seconds_in_bucket", "stock_id")
        )
        np.testing.assert_array_equal(rows["target"].to_numpy(), data.y)
        pieces.append(review(data, early))
    for i, name in enumerate(["daily", "subsets", "fits", "segments", "stocks", "allocation"]):
        t = pl.concat([z[i] for z in pieces], how="vertical_relaxed")
        t.write_csv(folder / f"{name}.csv")
        if not i:
            overall, folds = summary(t)
            overall.write_csv(folder / "summary.csv")
            folds.write_csv(folder / "windows.csv")
            if not early:
                prior(folds).write_csv(folder / "policy.csv")
                simultaneous(t).write_csv(folder / "bands.csv")
    for name in [
        "ranks",
        "wrappers",
        "permutation",
        "pairs",
        "identities",
        "stress",
        "shadow",
        "spectrum",
        "noise",
        "equivalence",
    ]:
        tabs = []
        for s in ORIGINS:
            f = WORK / str(s)
            if early and not (f / f"{name}.csv").exists():
                break
            t = pl.read_csv(f / f"{name}.csv", infer_schema_length=None)
            if name == "ranks":
                t = t.with_columns(
                    conditional_score=np.load(f / "conditional.npy"),
                    **{f"month{j + 1}": v for j, v in enumerate(np.load(f / "blocks.npy"))},
                )
            tabs.append(t)
        if len(tabs) == 4:
            pl.concat(tabs, how="vertical_relaxed").write_csv(folder / f"{name}.csv")
    turnover(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        report(args.preview)
