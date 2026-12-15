"""Compare one trailing return as a number or a training-defined category."""

import argparse

import numpy as np
import polars as pl

from analysis.feature_eda_discoveries import RELEASE, DailyLoss, Fold, summarize
from analysis.optiver_catboost import WIDE, build_model, cat_pool, fold_path, write_parquet
from analysis.synthetic_index import ASSETS, FOLDS, KEYS, OUT, TIME

C = pl.col


def lag_state(x: pl.Expr, low: float, high: float) -> pl.Expr:
    """Separate missing history from lower, middle and upper returns."""
    return (
        pl.when(~x.is_finite().fill_null(False))
        .then(0)
        .when(x <= low)
        .then(1)
        .when(x > high)
        .then(3)
        .otherwise(2)
        .cast(pl.Int8)
    )


def compare(
    start: int, device: str, threads: int, reuse: bool
) -> tuple[Fold, list[dict[str, int | float | str]]]:
    data = pl.read_parquet(fold_path(OUT, start))
    train = data.filter(C("split") == "train")
    valid = data.filter(C("split") == "validation")
    original = pl.read_parquet(OUT / f"predictions_{start}.parquet")
    if not original.select(*KEYS, "target").equals(valid.select(*KEYS, "target")):
        raise ValueError("Baseline keys or labels differ.")
    output = OUT / f"lag_predictions_{start}.parquet"
    predictions = original.select(*KEYS, "baseline")
    if reuse:
        cached = pl.read_parquet(output)
        if not predictions.equals(cached.select(predictions.columns)):
            raise ValueError("Cached predictions have a different baseline.")
        predictions = cached
    counts = []
    for method in ("equal", "index"):
        feature = f"{method}_rel_trailing_60"
        x = C(feature)
        low, high = (
            train.filter(x.is_finite())
            .select(x.quantile(0.2).alias("low"), x.quantile(0.8).alias("high"))
            .row(0)
        )
        state = f"{method}_lag_state"
        train = train.with_columns(lag_state(x, low, high).alias(state))
        valid = valid.with_columns(lag_state(x, low, high).alias(state))
        for code in range(4):
            counts.append(
                {
                    "start": start,
                    "method": method,
                    "code": code,
                    "low": low,
                    "high": high,
                    "train_rows": int((train[state] == code).sum()),
                    "validation_rows": int((valid[state] == code).sum()),
                }
            )
        if reuse:
            continue
        for kind, name in (("number", feature), ("category", state)):
            variant = f"{method}_{kind}"
            columns = (*WIDE, name)
            categories = ("stock_id", state) if name == state else ("stock_id",)
            fit = cat_pool(train, columns, threads, training=True, categories=categories)
            test = cat_pool(valid, columns, threads, training=False, categories=categories)
            model = build_model(device, threads, 2400, 7, verbose=False)
            model.fit(fit, use_best_model=False)
            predictions = predictions.with_columns(
                pl.Series(variant, model.predict(test, thread_count=threads))
            )
            print(f"{start} {variant} complete.", flush=True)
    if not reuse:
        write_parquet(output, predictions)
    scored = predictions.with_columns(valid["target"]).filter(C("target").is_finite())
    day = scored["date_id"].to_numpy() - start
    early = scored[TIME].to_numpy() < RELEASE
    y = scored["target"].to_numpy()
    base = np.abs(scored["baseline"].to_numpy() - y)
    losses: dict[str, DailyLoss] = {}
    for name in predictions.drop(KEYS).columns:
        error = np.abs(scored[name].to_numpy() - y)
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite model output.")
        gain = base - error
        losses[name] = {
            "rows": np.bincount(day).tolist(),
            "absolute_error": np.bincount(day, weights=error).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        print(f"{start} {name} MAE {error.mean():.7f}", flush=True)
    return {
        "start": start,
        "training_rows": train.height,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--reuse-predictions", action="store_true")
    args = parser.parse_args()
    folds, counts = [], []
    for start in FOLDS:
        fold, cutoffs = compare(start, args.device, args.threads, args.reuse_predictions)
        folds.append(fold)
        counts.extend(cutoffs)
    rows = []
    for reference, variants in (
        ("baseline", None),
        ("equal_number", ("index_number",)),
        ("equal_category", ("index_category",)),
        ("index_number", ("index_category",)),
    ):
        for name, result in summarize(folds, reference, variants=variants).items():
            rows.append(
                {
                    "reference": reference,
                    "variant": name,
                    "mae": result["mae"],
                    **dict(zip((f"gain_{s}" for s in FOLDS), result["fold_gains"], strict=True)),
                    "gain": result["gain"],
                    "lo": result["interval"][0],
                    "hi": result["interval"][1],
                }
            )
    ASSETS.mkdir(exist_ok=True, parents=True)
    pl.DataFrame(rows).write_csv(ASSETS / "lag-refits.csv", float_precision=9)
    pl.DataFrame(counts).write_csv(ASSETS / "lag-states.csv", float_precision=9)


if __name__ == "__main__":
    main()
