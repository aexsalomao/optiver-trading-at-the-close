"""Aggregate forward category support, target distributions and lookup transfer."""

from pathlib import Path

import polars as pl

from analysis.auction_states import SIDE, STATES, bin_edges, interval, signed
from analysis.feature_eda_categories import OUTPUT, read_fold, read_states
from analysis.feature_eda_deepdive import FOLDS, KEYS, MIN_TRAIN_ROWS, TIME
from analysis.optiver_catboost import WIDE

ASSETS = Path("docs/wiki/assets/features/categories")
C = pl.col
EXACT = {
    "stock_id",
    TIME,
    SIDE,
    "minute",
    "auction_phase",
    f"{SIDE}_lag_10s",
    "forecast_spans_release",
    "forecast_ends_at_cross",
}


def probes(name: str, x: pl.Series) -> dict[str, tuple[pl.Expr, list[float]]]:
    """Preserve natural categories. Otherwise distinguish absent and zero from magnitude."""
    if name in EXACT:
        return {"exact": (C(name), [])}
    nonzero = x.filter(x != 0)
    column = C(name)
    result = {"sign": (signed(column), [])}
    for key in ("q5", "width5"):
        cuts = bin_edges(nonzero, 5, width=key == "width5")
        value = pl.when(column == 0).then(0).otherwise(1 + interval(column, cuts))
        result[key] = (value, cuts)
    return result


def describe(
    data: pl.DataFrame,
    n: int,
    fallback: float,
) -> tuple[pl.DataFrame, dict[str, float | int]]:
    """Score a frozen lookup against the constant training median on the same rows."""
    train, valid = data.head(n), data.slice(n)
    y = C("target")
    fit = train.group_by("code").agg(pl.len().alias("train_n"), y.median().alias("train_med"))
    med = pl.when(C("train_n") >= MIN_TRAIN_ROWS).then(C("train_med")).otherwise(fallback)
    gains = ((y - fallback).abs() - (y - med).abs()).alias("gain")
    train_gain = train.join(fit, on="code", how="left").select(gains.mean()).item()
    scored = valid.join(fit, on="code", how="left")
    cells = (
        scored.group_by("code")
        .agg(
            pl.len().alias("valid_n"),
            C("date_id").n_unique().alias("days"),
            y.quantile(0.1, interpolation="linear").alias("p10"),
            y.median().alias("median"),
            y.quantile(0.9, interpolation="linear").alias("p90"),
            y.mean().alias("mean"),
            (y > 0).mean().alias("positive"),
            y.abs().mean().alias("mean_abs"),
            (y.abs() > 20).mean().alias("tail20"),
            C("residual").median().alias("resid_med"),
            gains.sum().alias("saved"),
        )
        .join(fit, on="code", how="full", coalesce=True)
        .with_columns(C("train_n", "valid_n", "days").fill_null(0))
        .with_columns((C("valid_n") / valid.height).alias("frequency"))
        .sort("code")
    )
    supported = cells.filter((C("valid_n") >= 1000) & (C("train_n") >= MIN_TRAIN_ROWS))
    score = {
        "levels": int((cells["valid_n"] > 0).sum()),
        "min_count": int(cells.filter(C("valid_n") > 0).select(C("valid_n").min()).item()),
        "unsupported": int(cells.filter(C("train_n") < MIN_TRAIN_ROWS)["valid_n"].sum()),
        "tv": float((cells["frequency"] - cells["train_n"] / n).abs().sum() / 2),
        "train_gain": float(train_gain),
        "gain": float(cells["saved"].sum() / valid.height),
        "med_range": float(supported.select(C("median").max() - C("median").min()).item())
        if supported.height
        else 0.0,
    }
    return cells, score


def profile(start: int) -> None:
    data, n = read_fold(start)
    states = read_states(start, data)
    base = pl.read_parquet(OUTPUT / "lightgbm" / f"baseline_{start}.parquet")
    if not data.slice(n).select(*KEYS, "target").equals(base.select(*KEYS, "target")):
        raise ValueError("Baseline validation rows have changed.")
    residual = pl.concat(
        [pl.Series([None] * n, dtype=pl.Float64), base["target"] - base["prediction"]]
    )
    keys = data.select("target", "date_id").with_columns(residual.alias("residual"))
    fallback = float(data.head(n).select(C("target").median()).item())
    tables = []
    summary = []
    for name in (*WIDE, *STATES):
        source = states if name in STATES else data
        valid = source[name][n:]
        checks = {"state": (C(name), [])} if name in STATES else probes(name, source[name][:n])
        for kind, (expression, edges) in checks.items():
            codes = source.select(expression.cast(pl.Int32).fill_null(-1000).alias("code"))
            cells, score = describe(keys.hstack(codes), n, fallback)
            # Retain all detailed state cells and all original column screens.
            tables.append(
                cells.with_columns(
                    start=pl.lit(start), feature=pl.lit(name), method=pl.lit(kind)
                ).select("start", "feature", "method", pl.exclude("start", "feature", "method"))
            )
            summary.append(
                {
                    "start": start,
                    "feature": name,
                    "method": kind,
                    "rows": len(valid),
                    "distinct_finite": valid.drop_nulls().n_unique(),
                    "nulls": valid.null_count(),
                    "zeros": int((valid == 0).sum()),
                    "cuts": " ".join(f"{e:.12g}" for e in edges),
                    **score,
                }
            )
    pl.concat(tables).write_parquet(OUTPUT / f"cells_{start}.parquet")
    pl.DataFrame(summary).write_parquet(OUTPUT / f"screen_{start}.parquet")
    print(f"{start}: {len(summary)} screens", flush=True)


def publish() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for kind in ("cells", "screen"):
        table = pl.concat([pl.read_parquet(OUTPUT / f"{kind}_{s}.parquet") for s in FOLDS])
        if kind == "cells":
            # Keep the support audit even for singletons, without publishing their labels.
            outcomes = (
                "p10",
                "median",
                "p90",
                "mean",
                "positive",
                "mean_abs",
                "tail20",
                "resid_med",
                "saved",
            )
            table = table.with_columns(
                pl.when(C("train_n") >= MIN_TRAIN_ROWS).then(C("train_med")).alias("train_med"),
                *(pl.when(C("valid_n") >= MIN_TRAIN_ROWS).then(C(k)).alias(k) for k in outcomes),
            )
        table.write_csv(ASSETS / f"{kind}.csv", float_precision=9)


if __name__ == "__main__":
    for start in FOLDS:
        profile(start)
    publish()
