"""Recompute keyed MAE and causal blends without training or loading any networks."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_metrics import resampling
from analysis.index_screen import Evaluation, center, sample
from analysis.neural_extras import PUBLIC, ROOT
from analysis.optiver_catboost import write_json
from analysis.synthetic_index import FOLDS, KEYS
from analysis.target_history import ROOT as TARGET
from analysis.target_report import bands, intervals

MODELS = ("mlp", "tcn", "attention", "gru", "graph")
NAMES = {
    "mlp": "Residual MLP",
    "tcn": "Causal TCN",
    "attention": "Transformer",
    "gru": "GRU",
    "graph": "GNN",
    "five": "Five-model mean",
}
SEEDS = (2026, 2027, 2028)
TREES = ("wide", "compact", "tree")
VARIANTS = ("clean", "all")
GRID = (0, 25, 50, 75, 100)
CONTROLS = {
    "mlp": ("no_id",),
    "tcn": ("short", "flat"),
    "attention": ("pool", "weighted"),
    "gru": ("day", "reset"),
    "graph": ("random", "fixed"),
}
ABLATIONS = tuple(x for values in CONTROLS.values() for x in values)


def choose(prior: list[dict], labels: list[str]) -> int:
    """Minimize pooled centered MAE on completed earlier windows, tie to smaller share."""
    if not prior:
        return 50
    loss = [sum(sum(f["loss"][k]["daily"]) for f in prior) for k in labels]
    return GRID[int(np.argmin(loss))]


def checked(path: Path, keys: pl.DataFrame) -> np.ndarray:
    frame = pl.read_parquet(path)
    if not frame.select(KEYS).equals(keys):
        raise ValueError(f"Keys changed in {path}")
    pred = frame["prediction"].to_numpy().astype(float)
    if not np.isfinite(pred).all():
        raise ValueError(f"Invalid predictions in {path}")
    return pred


def measure(start: int, prior: list[dict]) -> dict:
    folder = ROOT / str(start)
    ev = Evaluation(start)
    keys = sample(start).slice(ev.n).select(KEYS)
    trees = {
        "wide": ev.baseline,
        "compact": checked(TARGET / f"compact_{start}.parquet", keys),
        "tree": checked(ROOT / f"tree_{start}.parquet", keys),
    }
    groups = {**ev.groups, "ordinary": ~ev.groups["tail"]}
    counts = {k: int((v & ev.ok).sum()) for k, v in groups.items()}
    scores = {}
    choices = {}
    timing = {}

    def record(name: str, p: np.ndarray) -> None:
        err = np.abs(ev.y - center(p, ev.w))
        scores[name] = dict(
            raw=float(np.nansum(abs(ev.y - p))),
            daily=np.bincount(ev.day[ev.ok], weights=err[ev.ok]).tolist(),
            **{k: float(np.nansum(err[v])) for k, v in groups.items()},
        )

    def load(label: str) -> np.ndarray:
        p = checked(folder / f"{label}.parquet", keys)
        timing[label] = json.loads((folder / f"{label}.json").read_text("utf8"))
        np.testing.assert_allclose(np.nanmean(np.abs(p - ev.y)), timing[label]["mae"], atol=1e-7)
        record(label, p)
        return p

    for key, value in trees.items():
        record(key, value)
    # Check whether averaging existing trees alone can explain the blend improvement.
    for ref in ("wide", "compact"):
        record(f"tree+{ref}@50", (trees["tree"] + trees[ref]) / 2)
    record("trees_mean", np.mean(list(trees.values()), axis=0))
    for k in ABLATIONS:
        load(f"{k}_all_2026")
    load("mlp_wide_2026")
    for variant in VARIANTS:
        predictions = {}
        for model in MODELS:
            label = f"{model}_{variant}"
            runs = [load(f"{label}_{i}") for i in SEEDS]
            predictions[label] = np.mean(runs, axis=0)
            if variant == "all":
                for seed, run in zip(SEEDS, runs, strict=True):
                    record(f"tree+{label}_{seed}@50", (trees["tree"] + run) / 2)
        predictions[f"five_{variant}"] = np.mean(list(predictions.values()), axis=0)
        for label, p in predictions.items():
            record(label, p)
            for b, t in trees.items():
                prefix = f"{b}+{label}"
                grid = [b]
                for share in GRID[1:-1]:
                    tag = f"{prefix}@{share}"
                    record(tag, t + (p - t) * (share / 100))
                    grid.append(tag)
                grid.append(label)
                alpha = choose(prior, grid)
                scores[prefix + "@past"] = scores[grid[GRID.index(alpha)]]
                choices[prefix] = alpha
    result = dict(
        start=start, rows=ev.rows, counts=counts, loss=scores, choices=choices, timing=timing
    )
    write_json(folder / "results.json", result)
    return result


def tabulate(folds: list[dict]) -> None:
    keys = list(folds[0]["loss"])
    idx = {k: i for i, k in enumerate(keys)}
    draws = resampling()
    counts = np.array([f["rows"] for f in folds])
    n = counts.sum()
    if n != 1319944:
        raise ValueError("Unexpected score coverage")
    daily = np.array([[f["loss"][k]["daily"] for f in folds] for k in keys])
    overall, boot = intervals(daily, counts, draws)
    np.testing.assert_allclose(overall[idx["wide"]], 6.122189608, atol=1e-8, rtol=0)
    np.testing.assert_allclose(overall[idx["compact"]], 6.117410036, atol=1e-8, rtol=0)
    grouped = {}
    for segment in folds[0]["counts"]:
        grouped[segment] = np.array(
            [sum(f["loss"][k][segment] for f in folds) for k in keys]
        ) / sum(f["counts"][segment] for f in folds)
    per_fold = daily.sum(2) / counts.sum(1)
    raw = np.array([sum(f["loss"][k]["raw"] for f in folds) / n for k in keys])
    rows = []
    windows = []
    for i, k in enumerate(keys):
        metrics = dict(design=k, rows=int(n), raw_mae=raw[i], mae=overall[i])
        for ref in TREES:
            j = idx[ref]
            delta = boot[j] - boot[i]
            metrics[f"gain_{ref}"] = overall[j] - overall[i]
            metrics[f"wins_{ref}"] = int((per_fold[j] > per_fold[i] + 1e-12).sum())
            metrics[f"lo_{ref}"], metrics[f"hi_{ref}"] = np.quantile(delta, [0.025, 0.975])
        for segment, vals in grouped.items():
            metrics[segment] = vals[i]
        rows.append(metrics)
        for w, f in enumerate(folds):
            windows.append(
                dict(
                    design=k,
                    start=f["start"],
                    rows=int(counts[w].sum()),
                    mae=per_fold[i, w],
                    raw_mae=f["loss"][k]["raw"] / counts[w].sum(),
                    **{f"gain_{ref}": per_fold[idx[ref], w] - per_fold[i, w] for ref in TREES},
                )
            )
    contrasts = []

    def compare(family: str, pairs: list[tuple[str, str]], adjust: bool = False) -> None:
        left = [idx[a] for a, _ in pairs]
        right = [idx[b] for _, b in pairs]
        diff = overall[right] - overall[left]
        sim = boot[right] - boot[left]
        radius = bands(diff, sim)
        for i, (a, b) in enumerate(pairs):
            changes = per_fold[idx[b]] - per_fold[idx[a]]
            lo, hi = np.quantile(sim[i], [0.025, 0.975])
            contrasts.append(
                dict(
                    family=family,
                    candidate=a,
                    reference=b,
                    gain=diff[i],
                    low=lo,
                    high=hi,
                    simultaneous_low=(diff[i] - radius[i]) if adjust else None,
                    simultaneous_high=(diff[i] + radius[i]) if adjust else None,
                    wins=int((changes > 1e-12).sum()),
                    **{f"d{s}": changes[j] for j, s in enumerate(FOLDS)},
                )
            )

    primary = []
    for variant in VARIANTS:
        for m in MODELS:
            primary.extend([(m + "_" + variant, "tree"), (f"tree+{m}_{variant}@50", "tree")])
    compare("primary", primary, True)
    compare(
        "architecture",
        [
            (f"{m}_all_2026", f"{alt}_all_2026")
            for m, settings in CONTROLS.items()
            for alt in settings
        ],
    )
    compare("more_inputs", [("mlp_clean_2026", "mlp_wide_2026"), ("mlp_all_2026", "mlp_wide_2026")])
    compare("forecast_inputs", [(m + "_all", m + "_clean") for m in (*MODELS, "five")])
    compare("context", [(m + "_all", "mlp_all") for m in MODELS[1:]])
    compare("no_edges", [("graph_all_2026", "mlp_all_2026")])
    compare("equal_blend", [(f"{ref}+five_{v}@50", ref) for ref in TREES for v in VARIANTS])
    compare(
        "tree_ensemble",
        [(name, "tree") for name in ("tree+wide@50", "tree+compact@50", "trees_mean")]
        + [(f"tree+{m}_all@50", "trees_mean") for m in (*MODELS, "five")],
    )
    # Post-hoc checks on the strongest grid entry. Keep separate from primary contrasts.
    compare(
        "exploratory_tcn",
        [
            ("tree+tcn_clean@25", other)
            for other in (
                "tree+tcn_all@25",
                "tree+tcn_clean@50",
                "tree+mlp_clean@25",
                "tree+five_clean@25",
                "tree+compact@50",
                "tree+tcn_clean@past",
            )
        ],
    )
    choices = [
        dict(pair=k, **{f"share_{f['start']}": f["choices"][k] for f in folds})
        for k in folds[0]["choices"]
    ]
    costs = [dict(start=f["start"], design=k, **v) for f in folds for k, v in f["timing"].items()]
    for label, values in (
        ("scores", rows),
        ("windows", windows),
        ("paired", contrasts),
        ("shares", choices),
        ("fits", costs),
    ):
        pl.DataFrame(values, infer_schema_length=None).write_csv(PUBLIC / f"{label}.csv")
    print(f"{len(keys)} designs, {len(costs)} fits, {n:,} labels per design")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--through", type=int, default=420)
    args = parser.parse_args()
    folds = []
    for s in FOLDS:
        if s > args.through:
            break
        path = ROOT / str(s) / "results.json"
        f = json.loads(path.read_text("utf8")) if args.resume and path.exists() else {}
        if "trees_mean" not in f.get("loss", {}):
            f = measure(s, folds)
        folds.append(f)
        print(
            s,
            {
                k: round(sum(f["loss"][k]["daily"]) / sum(f["rows"]), 6)
                for k in (*TREES, "five_clean", "five_all", "tree+five_all@50")
            },
            flush=True,
        )
    if len(folds) == len(FOLDS):
        tabulate(folds)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
