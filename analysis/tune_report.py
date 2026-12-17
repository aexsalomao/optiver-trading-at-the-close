"""Publish aggregate diagnostics for the five-architecture tuning experiment."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import polars as pl

from analysis.neural_models import MODELS
from analysis.optiver_catboost import write_json
from analysis.tune_models import PROFILES
from analysis.tune_panels import FOLDS, LATER, ROOT
from analysis.tune_select import CANDIDATES, REFERENCE, choose, labels, lock, prediction, read
from analysis.tune_train import SEEDS, checkpoints, tag

PUBLIC = Path("docs/wiki/assets/neural/tuning")
NAMES = dict(
    mlp="Residual MLP", tcn="Causal TCN", attention="Attention", gru="GRU", graph="Peer GNN"
)


def code(key):
    return f"{key[0]}{key[1]}"


def stop_only(kind, start):
    prior = tuple(s for s in FOLDS if s < start)
    return choose(kind, prior, [p for p in CANDIDATES if p[0] == "A"])


def compare(ref, test, y):
    """Descriptive paired uncertainty with nonoverlapping five-day blocks per window."""
    r = np.abs(ref - y)
    v = np.abs(test - y)
    days = np.nansum((r - v).reshape(-1, 11000), axis=1)
    counts = np.isfinite(y).reshape(-1, 11000).sum(1)
    delta = days.reshape(-1, 6, 5).sum(2)
    n = counts.reshape(-1, 6, 5).sum(2)
    draw = np.random.default_rng(7701).integers(6, size=(5000, len(delta), 6))
    f = np.arange(len(delta))[None, :, None]
    samples = delta[f, draw].sum((1, 2)) / n[f, draw].sum((1, 2))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(
        reference=float(np.nanmean(r)),
        mae=float(np.nanmean(v)),
        improvement=days.sum() / counts.sum(),
        lower=lo,
        upper=hi,
        positive_days=int((days > 0).sum()),
        win_windows=int((delta.sum(1) > 0).sum()),
    )


def archive(start):
    """Rebuild the original three-seed 75/25 benchmark on exactly these rows."""
    folder = Path("artifacts/neural")
    data = pl.read_parquet(ROOT / str(start) / "data.parquet").filter(
        pl.col("split") == "validation"
    )
    keys = ["stock_id", "date_id", "seconds_in_bucket"]
    w = data["index_weight"].to_numpy().reshape(-1, 200)

    def centered(path):
        frame = pl.read_parquet(path)
        assert data.select(keys).equals(frame.select(keys))
        x = frame["prediction"].to_numpy().astype(float).reshape(-1, 200)
        assert np.isfinite(x).all()
        return (x - (x * w).sum(1, keepdims=True)).ravel()

    tree = centered(folder / f"tree_{start}.parquet")
    nets = [centered(folder / str(start) / f"tcn_clean_{seed}.parquet") for seed in SEEDS]
    return tree, 0.75 * tree + 0.25 * np.mean(nets, axis=0)


def blend_comparisons(kind, panel, base, original, y, forecasts):
    """The same tree and fixed share isolate the effect of replacing the neural forecast."""
    dates = FOLDS if len(y) == len(FOLDS) * 330000 else (LATER,)
    control = 0.75 * base + 0.25 * forecasts["reference"]
    for role, pred in forecasts.items():
        blend = 0.75 * base + 0.25 * pred
        errors = abs(blend - y).reshape(len(dates), 330000)
        yield dict(
            model=kind,
            panel=panel,
            role=role,
            **{f"d{s}": np.nanmean(row) for s, row in zip(dates, errors, strict=True)},
            **compare(original, blend, y),
            **{f"tree_{k}": v for k, v in compare(base, blend, y).items()},
            **{f"a5_{k}": v for k, v in compare(control, blend, y).items()},
        )


def screen(decisions):
    rows = []
    selected: list[dict] = []
    diagnostics = []
    y = np.concatenate([labels(s) for s in FOLDS])
    assert np.isfinite(y).sum() == 1319944
    blends = []
    base, original = (np.concatenate(a) for a in zip(*(archive(s) for s in FOLDS), strict=True))
    assert abs(np.nanmean(abs(y - base)) - 6.114594) < 1e-6
    assert abs(np.nanmean(abs(y - original)) - 6.110462) < 1e-6
    for kind in MODELS:
        ref = np.concatenate([prediction(s, kind, REFERENCE) for s in FOLDS])
        for name, profile in PROFILES.items():
            info = [read(tag(s, "full", kind, name, 2026)) for s in FOLDS]
            for e in checkpoints(profile):
                forecasts = [prediction(s, kind, (name, e)) for s in FOLDS]
                x = np.concatenate(forecasts)
                row = dict(
                    model=kind,
                    profile=name,
                    epoch=e,
                    parameters_at_330=info[0]["parameters"],
                    full_run_seconds_all_windows=sum(f["seconds"] for f in info),
                    **compare(ref, x, y),
                    **{f"d{s}": v["mae"][str(e)] for s, v in zip(FOLDS, info, strict=True)},
                )
                rows.append(row)
        picks = decisions[kind]
        chosen = np.concatenate([prediction(s, kind, picks[str(s)]) for s in FOLDS])
        earlier = np.concatenate([prediction(s, kind, stop_only(kind, s)) for s in FOLDS])
        blends.extend(
            blend_comparisons(
                kind, "full", base, original, y, dict(reference=ref, stop=earlier, selected=chosen)
            )
        )
        selected.append(
            dict(
                model=kind,
                **{f"choice{s}": code(picks[str(s)]) for s in (*FOLDS, LATER)},
                **compare(ref, chosen, y),
                **{f"early_{k}": v for k, v in compare(earlier, chosen, y).items()},
                **{f"stop{s}": code(stop_only(kind, s)) for s in (*FOLDS, LATER)},
                **{
                    f"d{s}": read(tag(s, "full", kind, picks[str(s)][0], 2026))["mae"][
                        str(picks[str(s)][1])
                    ]
                    for s in FOLDS
                },
            )
        )
        for s in FOLDS:
            for name in PROFILES:
                meta = read(tag(s, "full", kind, name, 2026))
                diagnostics.append(
                    {
                        "model": kind,
                        "profile": name,
                        "start": s,
                        **{k: v for k, v in meta.items() if k != "mae"},
                    }
                )
    pl.DataFrame(rows).write_csv(PUBLIC / "curves.csv", float_precision=9)
    pl.DataFrame(diagnostics).write_csv(PUBLIC / "fits.csv", float_precision=5)
    pl.DataFrame(selected).write_csv(PUBLIC / "forward.csv", float_precision=9)
    pl.DataFrame(blends).write_csv(PUBLIC / "forward_blends.csv", float_precision=9)
    print("forward", [(a["model"], a["choice450"], round(a["mae"], 6)) for a in selected])
    write_json(PUBLIC / "profiles.json", {k: asdict(v) for k, v in PROFILES.items()})


def confirmation(decisions):
    scores = []
    results: list[dict] = []
    y = labels(LATER)
    blends = []
    base, original = archive(LATER)
    assert abs(np.nanmean(abs(y - base)) - 5.8382895739495995) < 1e-7
    assert abs(np.nanmean(abs(y - original)) - 5.835927182474134) < 1e-7
    for kind in MODELS:
        for variant in ("full", "clean"):
            winner = decisions[kind][str(LATER)]
            predictions = []
            for role, key in (
                ("reference", REFERENCE),
                ("selected", winner),
                ("stop", stop_only(kind, LATER)),
            ):
                z = []
                for seed in SEEDS:
                    x = prediction(LATER, kind, key, variant, seed)
                    z.append(x)
                    run = read(tag(LATER, variant, kind, key[0], seed))
                    scores.append(
                        dict(
                            model=kind,
                            panel=variant,
                            role=role,
                            setting=code(key),
                            seed=seed,
                            mae=float(np.nanmean(abs(y - x))),
                            n=run["n"],
                            valid=run["valid"],
                            parameters=run["parameters"],
                            full_run_seconds=run["seconds"],
                        )
                    )
                predictions.append(np.mean(z, axis=0, dtype=np.float64))
            ref, net, earlier = predictions
            blends.extend(
                blend_comparisons(
                    kind,
                    variant,
                    base,
                    original,
                    y,
                    dict(reference=ref, stop=earlier, selected=net),
                )
            )
            blend = 0.75 * base + 0.25 * net
            results.append(
                dict(
                    model=kind,
                    panel=variant,
                    choice=code(winner),
                    **compare(ref, net, y),
                    early_choice=code(stop_only(kind, LATER)),
                    **{f"early_{k}": v for k, v in compare(earlier, net, y).items()},
                    **{f"blend_{k}": v for k, v in compare(base, blend, y).items()},
                )
            )
    pl.DataFrame(results).write_csv(PUBLIC / "confirmation.csv", float_precision=9)
    pl.DataFrame(scores).write_csv(PUBLIC / "seeds.csv", float_precision=9)
    pl.DataFrame(blends).write_csv(PUBLIC / "later_blends.csv", float_precision=9)
    print(
        "later",
        [(a["model"], a["panel"], round(a["mae"], 6), round(a["blend_mae"], 6)) for a in results],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    PUBLIC.mkdir(exist_ok=True, parents=True)
    d = lock()
    screen(d)
    if not args.screen_only:
        confirmation(d)
