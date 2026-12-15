"""Measure how each raw Optiver input relates to the supplied 60-second target."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import plotly.graph_objects as go
import polars as pl

from optiver.features import RAW_FEATURES

TIME = "seconds_in_bucket"
SNAPSHOT = ["date_id", TIME]
KEYS = ["stock_id", *SNAPSHOT]
CATEGORICAL = {"stock_id", TIME, "imbalance_buy_sell_flag"}
ZERO_BINS = {"imbalance_size", "bid_size", "ask_size"}
FOLDS = (330, 360, 390, 420)
TRAIN_DAYS = 120
TEST_DAYS = 30
MIN_TRAIN_ROWS = 50
MISSING_BIN = -1000


class FeatureScore(TypedDict):
    gain_sum: float
    early_gain_sum: float
    late_gain_sum: float
    supported: int


class FoldResult(TypedDict):
    test_start: int
    test_end: int
    rows: int
    early_rows: int
    late_rows: int
    time_mae: float
    global_mae: float
    results: dict[str, FeatureScore]


def load_data(path: Path) -> pl.DataFrame:
    """Read only model inputs and keys, typing late arrivals before CSV inference."""
    schema: dict[str, pl.DataType] = {name: pl.Float64() for name in (*RAW_FEATURES, "target")}
    for name in (*KEYS, "imbalance_buy_sell_flag"):
        schema[name] = pl.Int64()
    return (
        pl.scan_csv(path, schema_overrides=schema)
        .select("date_id", *RAW_FEATURES, "target")
        .with_columns(
            pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)
            for name in (*RAW_FEATURES, "target")
        )
        .collect()
    )


def target_summary() -> list[pl.Expr]:
    """Summaries distinguish direction from move size."""
    y = pl.col("target")
    return [
        pl.len().alias("rows"),
        y.mean().alias("mean"),
        y.median().alias("median"),
        y.abs().mean().alias("mean_abs"),
        (y > 0).mean().alias("positive_share"),
        (y.abs() > 20).mean().alias("tail_share"),
    ]


def cut_points(values: pl.Series, separate_zero: bool, *, bucket_count: int = 5) -> list[float]:
    """Use distinct empirical quantile cuts and keep ties together."""
    observed = values.drop_nulls()
    if separate_zero:
        observed = observed.filter(observed != 0)
    if observed.is_empty():
        return []
    return sorted(
        {
            float(cut)
            for i in range(1, bucket_count)
            if (cut := observed.quantile(i / bucket_count, interpolation="linear")) is not None
        }
    )


def bins(column: str, cuts: list[float], *, separate_zero: bool = False) -> pl.Expr:
    """Encode missing values and any structural zero separately from finite bins."""
    x = pl.col(column)
    if column in CATEGORICAL:
        return x.fill_null(MISSING_BIN).cast(pl.Int16).alias("bin")
    interval = (
        1 + pl.sum_horizontal((x > cut).cast(pl.Int16) for cut in cuts) if cuts else pl.lit(1)
    )
    if column in ZERO_BINS or separate_zero:
        interval = pl.when(x == 0).then(0).otherwise(interval)
    return pl.when(x.is_null()).then(MISSING_BIN).otherwise(interval).cast(pl.Int16).alias("bin")


def describe_feature(labeled: pl.DataFrame, column: str) -> dict[str, object]:
    view = labeled.select(*dict.fromkeys([*SNAPSHOT, column, "target"]))
    cuts = cut_points(view[column], column in ZERO_BINS) if column not in CATEGORICAL else []
    groups = (
        view.with_columns(bins(column, cuts))
        .group_by("bin")
        .agg(
            pl.col(column).min().alias("min"), pl.col(column).max().alias("max"), *target_summary()
        )
        .sort("bin")
        .to_dicts()
    )
    correlations = None
    if column not in CATEGORICAL:
        paired = view.drop_nulls(column).with_columns(
            pl.col("target").abs().alias("abs_y"),
            (pl.col(column) - pl.col(column).mean().over(SNAPSHOT)).alias("snapshot_x"),
            (pl.col("target") - pl.col("target").mean().over(SNAPSHOT)).alias("snapshot_y"),
        )
        correlations = paired.select(
            pl.corr(column, "target").alias("pearson"),
            pl.corr(column, "target", method="spearman").alias("spearman"),
            pl.corr(column, "abs_y", method="spearman").alias("spearman_abs"),
            pl.corr("snapshot_x", "snapshot_y").alias("within_snapshot"),
        ).to_dicts()[0]
        correlations["by_phase"] = (
            paired.group_by((pl.col(TIME) >= 300).alias("late"))
            .agg(pl.corr(column, "target", method="spearman").alias("signed_spearman"), pl.len())
            .sort("late")
            .to_dicts()
        )
    availability = (
        view.with_columns(
            (pl.col(TIME) >= 300).alias("late"), pl.col(column).is_not_null().alias("available")
        )
        .group_by("late", "available")
        .agg(*target_summary())
        .sort(["late", "available"])
        .to_dicts()
    )
    return {"groups": groups, "correlations": correlations, "availability": availability}


def compare_fold(labeled: pl.DataFrame, start: int) -> FoldResult:
    """Fit one conditional-median lookup per feature without using test-day labels."""
    train = labeled.filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start - 1))
    test = labeled.filter(pl.col("date_id").is_between(start, start + TEST_DAYS - 1))
    if train["date_id"].n_unique() != TRAIN_DAYS or test["date_id"].n_unique() != TEST_DAYS:
        raise ValueError(f"Missing date IDs around evaluation start {start}.")
    global_median = train["target"].median()
    time_medians = train.group_by(TIME).agg(pl.col("target").median().alias("prediction"))
    test = test.join(time_medians, on=TIME, how="left", validate="m:1").with_columns(
        (pl.col("target") - pl.col("prediction")).abs().alias("time_error"),
        (pl.col("target") - global_median).abs().alias("global_error"),
    )
    if test["prediction"].null_count():
        raise ValueError(f"Missing training seconds for evaluation start {start}.")

    results: dict[str, FeatureScore] = {}
    for column in RAW_FEATURES:
        if column == TIME:
            gains = pl.col("global_error") - pl.col("time_error")
            evaluated = test
            supported = pl.lit(True)
        else:
            cuts = (
                cut_points(train[column], column in ZERO_BINS) if column not in CATEGORICAL else []
            )
            lookup = (
                train.select(TIME, bins(column, cuts), "target")
                .group_by(TIME, "bin")
                .agg(pl.len().alias("n_train"), pl.col("target").median().alias("candidate"))
                .filter(pl.col("n_train") >= MIN_TRAIN_ROWS)
            )
            evaluated = test.select(
                TIME, bins(column, cuts), "target", "prediction", "time_error"
            ).join(lookup, on=[TIME, "bin"], how="left", validate="m:1")
            supported = pl.col("candidate").is_not_null()
            gains = (
                pl.col("time_error")
                - (pl.col("target") - pl.coalesce("candidate", "prediction")).abs()
            )
        score = evaluated.select(
            gains.sum().alias("gain_sum"),
            gains.filter(pl.col(TIME) < 300).sum().alias("early_gain_sum"),
            gains.filter(pl.col(TIME) >= 300).sum().alias("late_gain_sum"),
            supported.cast(pl.UInt32).sum().alias("supported"),
        ).to_dicts()[0]
        results[column] = {
            "gain_sum": float(score["gain_sum"]),
            "early_gain_sum": float(score["early_gain_sum"]),
            "late_gain_sum": float(score["late_gain_sum"]),
            "supported": test.height if column == TIME else int(score["supported"]),
        }
    return {
        "test_start": start,
        "test_end": start + TEST_DAYS - 1,
        "rows": test.height,
        "early_rows": test.filter(pl.col(TIME) < 300).height,
        "late_rows": test.filter(pl.col(TIME) >= 300).height,
        "time_mae": float(test.select(pl.col("time_error").mean()).item()),
        "global_mae": float(test.select(pl.col("global_error").mean()).item()),
        "results": results,
    }


def extreme_far_gaps(labeled: pl.DataFrame) -> dict[str, object]:
    """Aggregate extreme late gaps without publishing individual competition records."""
    gaps = labeled.filter(
        (pl.col(TIME) >= 300) & pl.col("far_price").is_not_null() & (pl.col("wap") > 0)
    ).select(
        *KEYS, "target", (10_000 * (pl.col("far_price") / pl.col("wap") - 1)).abs().alias("gap")
    )
    extreme = gaps.filter(pl.col("gap") > 1000)
    before = extreme.select(
        *KEYS[:2], (pl.col(TIME) + 10).alias(TIME), pl.lit(True).alias("previous")
    )
    after = extreme.select(*KEYS[:2], (pl.col(TIME) - 10).alias(TIME), pl.lit(True).alias("next"))
    neighbors = extreme.join(before, on=KEYS, how="left").join(after, on=KEYS, how="left")
    return {
        "paired": gaps.height,
        "p999_bps": gaps["gap"].quantile(0.999, interpolation="linear"),
        "max_bps": gaps["gap"].max(),
        "rows_over_1000_bps": extreme.height,
        "stock_days_over_1000_bps": extreme.select(KEYS[:2]).unique().height,
        "stocks_over_1000_bps": extreme["stock_id"].n_unique(),
        "with_extreme_neighbor": neighbors.select(
            (pl.col("previous").fill_null(False) | pl.col("next").fill_null(False)).sum()
        ).item(),
        "target_by_gap": gaps.group_by((pl.col("gap") > 1000).alias("over_1000"))
        .agg(*target_summary())
        .sort("over_1000")
        .to_dicts(),
    }


def make_chart(folds: list[FoldResult], path: Path) -> None:
    """Plot paired signed MAE gains; price bins and medians are fitted in training."""
    labels = [f"{fold['test_start']}-{fold['test_end']}" for fold in folds]
    features = [f"{name}*" if name == TIME else name for name in RAW_FEATURES]
    gains = [
        [fold["results"][name]["gain_sum"] / fold["rows"] for fold in folds]
        for name in RAW_FEATURES
    ]
    extent = max(abs(gain) for row in gains for gain in row)
    chart = go.Figure(
        go.Heatmap(
            x=labels,
            y=features,
            z=gains,
            zmin=-extent,
            zmax=extent,
            colorscale=[[0, "#b84438"], [0.5, "#f5f4ef"], [1, "#246b79"]],
            texttemplate="%{z:+.3f}",
            hovertemplate="%{y}<br>Days %{x}<br>MAE gain %{z:+.4f} bps<extra></extra>",
            colorbar={"title": "Gain (bps)"},
        )
    )
    chart.update_layout(
        title="Optiver | One-input MAE gains across forward windows",
        template="plotly_white",
        xaxis_title="Evaluation date IDs",
        yaxis_autorange="reversed",
        margin={"l": 210, "r": 80, "t": 75, "b": 65},
        font={"size": 14},
        width=1020,
        height=580,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    chart.write_image(str(path), scale=2)
    chart.write_html(str(path.with_suffix(".html")), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/feature_eda_deepdive.json"))
    parser.add_argument("--chart", type=Path)
    args = parser.parse_args()
    raw = load_data(args.data)
    if raw.select(KEYS).is_duplicated().any():
        raise ValueError("Expected one observation per stock, day and auction second.")
    labeled = raw.drop_nulls("target")
    metrics = {column: describe_feature(labeled, column) for column in RAW_FEATURES}
    folds = [compare_fold(labeled, start) for start in FOLDS]
    result = {
        "archive_rows": raw.height,
        "finite_targets": labeled.height,
        "days": labeled["date_id"].n_unique(),
        "target": labeled.select(*target_summary()).to_dicts()[0],
        "features": metrics,
        "extreme_far_gaps": extreme_far_gaps(labeled),
        "folds": folds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} for {len(RAW_FEATURES)} feature columns and {len(FOLDS)} windows.")
    if args.chart is not None:
        make_chart(folds, args.chart)


if __name__ == "__main__":
    main()
