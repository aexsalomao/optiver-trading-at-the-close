"""Compare auction-motivated feature transforms against the original Optiver inputs."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from analysis.feature_eda_deepdive import (
    CATEGORICAL,
    FOLDS,
    KEYS,
    MIN_TRAIN_ROWS,
    MISSING_BIN,
    TEST_DAYS,
    TIME,
    TRAIN_DAYS,
    ZERO_BINS,
    bins,
    cut_points,
    load_data,
)
from optiver.features import RAW_FEATURES

CANDIDATES = {
    "stock_id": ["stock_shrunk"],
    TIME: ["minute", "auction_phase"],
    "imbalance_size": ["unsigned_auction_share", "signed_auction_share"],
    "imbalance_buy_sell_flag": ["signed_log_notional"],
    "reference_price": ["reference_gap"],
    "matched_size": ["matched_relative"],
    "far_price": ["far_gap", "far_gap_capped"],
    "near_price": ["near_gap"],
    "bid_price": ["bid_gap"],
    "bid_size": ["book_pressure", "bid_relative"],
    "ask_price": ["ask_gap"],
    "ask_size": ["ask_relative"],
    "wap": ["wap_change_30s"],
}
LABELS = {
    "stock_shrunk": "Shrunk stock median",
    "minute": "Minute pool",
    "auction_phase": "Auction phase pool",
    "unsigned_auction_share": "Unsigned imbalance share",
    "signed_auction_share": "Signed imbalance share",
    "signed_log_notional": "Signed log notional",
    "reference_gap": "Reference-to-WAP gap",
    "matched_relative": "Stock-relative matched size",
    "far_gap": "Far-to-WAP gap",
    "far_gap_capped": "Far gap capped at 1,000 bps",
    "near_gap": "Near-to-WAP gap",
    "bid_gap": "Bid-to-WAP gap",
    "book_pressure": "Bid vs. ask queue pressure",
    "bid_relative": "Stock-relative bid size",
    "ask_gap": "Ask-to-WAP gap",
    "ask_relative": "Stock-relative ask size",
    "wap_change_30s": "Trailing 30-second WAP return",
}
PRIMARY = {"imbalance_size": "signed_auction_share"}
HISTORICAL_SIZE = {
    "matched_size": "matched_relative",
    "bid_size": "bid_relative",
    "ask_size": "ask_relative",
}
EXACT = {"minute", "auction_phase", *CATEGORICAL}
SEPARATE_ZERO = {
    *ZERO_BINS,
    "unsigned_auction_share",
    "signed_auction_share",
    "signed_log_notional",
}
STOCK_SHRINK_ROWS = 200
FAR_GAP_CAP = 1000


class Loss(TypedDict):
    total: float
    late: float


class Fold(TypedDict):
    start: int
    rows: int
    late_rows: int
    baseline: Loss
    losses: dict[str, Loss]


class Curve(TypedDict):
    label: str
    x: list[str | int]
    y: list[float]
    counts: list[int]


def ratio(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    return pl.when(denominator > 0).then(numerator / denominator)


def add_wap_change(frame: pl.DataFrame, lag: int) -> pl.DataFrame:
    """Match the exact earlier second in the same stock and day."""
    history = frame.select(
        *KEYS[:2],
        (pl.col(TIME) + lag).alias(TIME),
        pl.col("wap").alias("previous_wap"),
    )
    return (
        frame.join(history, on=KEYS, how="left", validate="1:1")
        .with_columns(
            (10_000 * (ratio(pl.col("wap"), pl.col("previous_wap")) - 1)).alias(
                f"wap_change_{lag}s"
            )
        )
        .drop("previous_wap")
    )


def current_transforms(raw: pl.DataFrame) -> pl.DataFrame:
    """Add current-row transforms and exact earlier WAP before filtering labels."""
    if raw.select(KEYS).is_duplicated().any():
        raise ValueError("Expected one row per stock, day and auction second.")
    amount = pl.col("imbalance_size")
    side = pl.col("imbalance_buy_sell_flag")
    bid, ask = pl.col("bid_size"), pl.col("ask_size")
    share = ratio(amount, amount + pl.col("matched_size"))
    phase = (
        pl.when(pl.col(TIME) < 240)
        .then(0)
        .when(pl.col(TIME) < 300)
        .then(1)
        .when(pl.col(TIME) < 480)
        .then(2)
        .otherwise(3)
    )
    return (
        add_wap_change(raw, 30)
        .with_columns(
            (pl.col(TIME) // 60).alias("minute"),
            phase.alias("auction_phase"),
            share.alias("unsigned_auction_share"),
            (side * share).alias("signed_auction_share"),
            (side * amount.log1p()).alias("signed_log_notional"),
            ratio(bid - ask, bid + ask).alias("book_pressure"),
            *[
                (10_000 * (ratio(pl.col(f"{name}_price"), pl.col("wap")) - 1)).alias(f"{name}_gap")
                for name in ("reference", "far", "near", "bid", "ask")
            ],
        )
        .with_columns(pl.col("far_gap").clip(-FAR_GAP_CAP, FAR_GAP_CAP).alias("far_gap_capped"))
    )


def training_size_reference(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Estimate typical notional by stock and second using training X only."""
    reference = train.group_by("stock_id", TIME).agg(
        pl.when(pl.col(name).count() >= MIN_TRAIN_ROWS)
        .then(pl.col(name).median())
        .alias(f"{name}_stock_median")
        for name in HISTORICAL_SIZE
    )
    fallback = train.group_by(TIME).agg(
        pl.col(name).median().alias(f"{name}_time_median") for name in HISTORICAL_SIZE
    )
    return reference, fallback


def relative_sizes(
    frame: pl.DataFrame, reference: pl.DataFrame, fallback: pl.DataFrame
) -> pl.DataFrame:
    adjusted = frame.join(reference, on=["stock_id", TIME], how="left", validate="m:1").join(
        fallback, on=TIME, how="left", validate="m:1"
    )
    return adjusted.with_columns(
        (
            pl.col(name).log1p()
            - pl.coalesce(f"{name}_stock_median", f"{name}_time_median").log1p()
        ).alias(output)
        for name, output in HISTORICAL_SIZE.items()
    ).select(*frame.columns, *HISTORICAL_SIZE.values())


def bucket(feature: str, train: pl.DataFrame, *, bucket_count: int = 5) -> pl.Expr:
    if feature in EXACT:
        return pl.col(feature).fill_null(MISSING_BIN).cast(pl.Int16).alias("bin")
    separate_zero = feature in SEPARATE_ZERO
    return bins(
        feature,
        cut_points(train[feature], separate_zero, bucket_count=bucket_count),
        separate_zero=separate_zero,
    )


def clock_only(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    medians = train.group_by(TIME).agg(pl.col("target").median().alias("time_prediction"))
    scored = test.join(medians, on=TIME, how="left", validate="m:1")
    if scored["time_prediction"].null_count():
        raise ValueError("Every test snapshot must have a training clock median.")
    return scored


def fit_lookup(
    train: pl.DataFrame, test: pl.DataFrame, feature: str, *, bucket_count: int = 5
) -> pl.DataFrame:
    feature_bin = bucket(feature, train, bucket_count=bucket_count)
    # Clock pools replace the exact second. Other features refine it.
    keys = ["bin"] if feature in {"minute", "auction_phase"} else [TIME, "bin"]
    lookup = (
        train.select(TIME, feature_bin, "target")
        .group_by(keys)
        .agg(pl.len().alias("support"), pl.col("target").median().alias("cell_prediction"))
        .filter(pl.col("support") >= MIN_TRAIN_ROWS)
    )
    return (
        test.select(TIME, feature_bin, "target", "time_prediction")
        .join(lookup, on=keys, how="left", validate="m:1")
        .with_columns(pl.coalesce("cell_prediction", "time_prediction").alias("prediction"))
    )


def shrink_stock_lookup(scored: pl.DataFrame, prior_rows: int | None) -> pl.DataFrame:
    """Blend a stock-second lookup with the clock median."""
    if prior_rows is None:
        return scored.with_columns(pl.col("time_prediction").alias("shrunk"))
    if prior_rows == 0:
        return scored.with_columns(pl.col("prediction").alias("shrunk"))
    support = pl.col("support").fill_null(0)
    time = pl.col("time_prediction")
    return scored.with_columns(
        (time + (pl.col("prediction") - time) * support / (support + prior_rows)).alias("shrunk")
    )


def absolute_errors(scored: pl.DataFrame, prediction: str = "prediction") -> Loss:
    error = (pl.col("target") - pl.col(prediction)).abs()
    total, late = scored.select(
        error.sum().alias("total"), error.filter(pl.col(TIME) >= 300).sum().alias("late")
    ).row(0)
    return {"total": float(total), "late": float(late)}


def numeric_curve(scored: pl.DataFrame, label: str, is_flag: bool) -> Curve:
    groups = (
        scored.filter(pl.col("bin") != MISSING_BIN)
        .group_by("bin")
        .agg(pl.col("target").median().alias("median"), pl.len().alias("rows"))
        .sort("bin")
    )
    levels = {-1: "Sell", 0: "Flat", 1: "Buy"}
    return {
        "label": label,
        "x": [levels[n] if is_flag else "Zero" if n == 0 else f"Q{n}" for n in groups["bin"]],
        "y": groups["median"].to_list(),
        "counts": groups["rows"].to_list(),
    }


def stock_curves(scored: pl.DataFrame) -> list[Curve]:
    profile = (
        scored.with_columns(
            (pl.col("support").fill_null(0) // 20 * 20).alias("support_band"),
            (pl.col("prediction") - pl.col("time_prediction")).abs().alias("raw_shift"),
            (pl.col("shrunk") - pl.col("time_prediction")).abs().alias("shrunk_shift"),
        )
        .group_by("support_band")
        .agg(pl.col("raw_shift", "shrunk_shift").median(), pl.len().alias("rows"))
        .sort("support_band")
    )
    return [
        {
            "label": label,
            "x": [
                str(n) if n == TRAIN_DAYS else f"{n} to {min(n + 19, TRAIN_DAYS)}"
                for n in profile["support_band"]
            ],
            "y": profile[column].to_list(),
            "counts": profile["rows"].to_list(),
        }
        for column, label in (
            ("raw_shift", "Raw adjustment"),
            ("shrunk_shift", LABELS["stock_shrunk"]),
        )
    ]


def clock_curves(scored_minute: pl.DataFrame) -> list[Curve]:
    profiles = (
        scored_minute.group_by(TIME)
        .agg(
            pl.col("target").median().alias("observed"),
            pl.col("time_prediction", "prediction").first(),
            pl.len().alias("rows"),
        )
        .sort(TIME)
    )
    return [
        {
            "label": label,
            "x": profiles[TIME].to_list(),
            "y": profiles[column].to_list(),
            "counts": profiles["rows"].to_list(),
        }
        for column, label in (
            ("observed", "Observed median"),
            ("time_prediction", "Exact second"),
            ("prediction", "Minute pool"),
        )
    ]


def run_fold(frame: pl.DataFrame, start: int) -> tuple[Fold, dict[str, list[Curve]]]:
    train = frame.filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start - 1))
    test = frame.filter(pl.col("date_id").is_between(start, start + TEST_DAYS - 1))
    if train["date_id"].n_unique() != TRAIN_DAYS or test["date_id"].n_unique() != TEST_DAYS:
        raise ValueError(f"Missing trading days around {start}.")
    reference, fallback = training_size_reference(train)
    train = relative_sizes(train, reference, fallback)
    test = clock_only(train, relative_sizes(test, reference, fallback))
    baseline = absolute_errors(test, "time_prediction")
    losses = {TIME: baseline}
    curves: dict[str, list[Curve]] = {}
    capture = start == FOLDS[-1]

    for source, variants in CANDIDATES.items():
        if source != TIME:
            raw = fit_lookup(train, test, source)
            losses[source] = absolute_errors(raw)
        if source == "stock_id":
            shrink = shrink_stock_lookup(raw, STOCK_SHRINK_ROWS)
            losses["stock_shrunk"] = absolute_errors(shrink, "shrunk")
            if capture:
                curves[source] = stock_curves(shrink)
            continue
        for variant in variants:
            scored = fit_lookup(train, test, variant)
            losses[variant] = absolute_errors(scored)
            if capture and source == TIME and variant == "minute":
                curves[source] = clock_curves(scored)
            if capture and source != TIME and variant == PRIMARY.get(source, variants[0]):
                curves[source] = [
                    numeric_curve(raw, "Raw input", source == "imbalance_buy_sell_flag"),
                    numeric_curve(scored, LABELS[variant], False),
                ]
    return {
        "start": start,
        "rows": test.height,
        "late_rows": test.filter(pl.col(TIME) >= 300).height,
        "baseline": baseline,
        "losses": losses,
    }, curves


def make_figure(source: str, curves: list[Curve], folds: list[Fold]) -> go.Figure:
    if source == TIME:
        left_title, x_title, y_title = (
            "Signed target around the auction",
            "Auction second",
            "Median (bps)",
        )
    elif source == "stock_id":
        left_title, x_title, y_title = (
            "How much does stock ID change the forecast?",
            "Training rows per stock-second",
            "Median absolute adjustment (bps)",
        )
    else:
        left_title, x_title, y_title = (
            "What do the feature buckets separate?",
            "Raw or transformed bucket",
            "Median target (bps)",
        )
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.16,
        subplot_titles=[left_title, "Does the transform beat the raw input?"],
    )
    variant_colors = {
        LABELS[candidate]: color
        for candidate, color in zip(CANDIDATES[source], ("#287789", "#c77531"), strict=False)
    }
    for curve in curves:
        fig.add_trace(
            go.Scatter(
                x=curve["x"],
                y=curve["y"],
                name=curve["label"],
                mode="lines+markers",
                line={
                    "color": variant_colors.get(curve["label"], "#555f76"),
                    "dash": "dot" if curve["label"] == "Observed median" else "solid",
                },
                legendgroup=curve["label"],
                customdata=curve["counts"],
                hovertemplate=(
                    "%{x}<br>%{y:.3f} bps<br>%{customdata:,} rows<extra>%{fullData.name}</extra>"
                ),
            ),
            row=1,
            col=1,
        )
    for candidate in CANDIDATES[source]:
        fig.add_trace(
            go.Bar(
                x=[f"{fold['start']}-{fold['start'] + TEST_DAYS - 1}" for fold in folds],
                y=[
                    (fold["losses"][source]["total"] - fold["losses"][candidate]["total"])
                    / fold["rows"]
                    for fold in folds
                ],
                name=LABELS[candidate],
                showlegend=not any(c["label"] == LABELS[candidate] for c in curves),
                marker_color=variant_colors[LABELS[candidate]],
                legendgroup=LABELS[candidate],
                hovertemplate="%{x}<br>%{y:+.4f} bps vs. raw<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
    fig.add_hline(y=0, line_color="#6c7682", line_width=1, row=1, col=2)
    if source == TIME:
        fig.add_vline(x=300, line_dash="dot", line_color="#6c7682", row=1, col=1)
    if source != "stock_id":
        fig.add_hline(y=0, line_color="#bac2c9", line_width=1, row=1, col=1)
    fig.update_xaxes(title_text=x_title, row=1, col=1)
    if source != TIME:
        categories = list(dict.fromkeys(x for curve in curves for x in curve["x"]))
        fig.update_xaxes(
            type="category",
            categoryorder="array",
            categoryarray=categories,
            tickmode="array",
            tickvals=categories,
            ticktext=categories,
            row=1,
            col=1,
        )
    fig.update_yaxes(title_text=y_title, row=1, col=1)
    fig.update_xaxes(title_text="Evaluation date IDs", type="category", row=1, col=2)
    fig.update_yaxes(title_text="MAE reduction vs. raw (bps)", tickformat=".4f", row=1, col=2)
    fig.update_layout(
        template="plotly_white",
        title={
            "text": f"{source} | Optiver transform exploration",
            "x": 0.06,
            "y": 0.97,
            "yanchor": "top",
        },
        barmode="group",
        width=1100,
        height=460,
        margin={"l": 75, "r": 25, "t": 113, "b": 65},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.12},
        font={"size": 13},
    )
    return fig


def write_plots(path: Path, folds: list[Fold], curves: dict[str, list[Curve]]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    figures = [make_figure(source, curves[source], folds) for source in RAW_FEATURES]
    pio.write_images(
        [figure.to_dict() for figure in figures],
        [path / f"{source}.png" for source in RAW_FEATURES],
        scale=1.4,
    )
    fragments = [
        fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, fig in enumerate(figures)
    ]
    gallery = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>"
        "Optiver feature transform plots</title></head><body>"
        "<h1>Optiver feature transform plots</h1>"
        "<p>Left panels summarize date IDs 420-449; right panels compare MAE against the "
        "raw-feature benchmark. Positive bars favor the transform.</p>"
        + "\n".join(fragments)
        + "</body></html>"
    )
    (path / "index.html").write_text(gallery, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/feature_eda_transforms.json")
    )
    parser.add_argument("--plots", type=Path)
    args = parser.parse_args()
    frame = current_transforms(load_data(args.data)).drop_nulls("target")
    folds: list[Fold] = []
    curves: dict[str, list[Curve]] = {}
    for start in FOLDS:
        fold, profile = run_fold(frame, start)
        folds.append(fold)
        curves.update(profile)
        print(
            f"Scored date IDs {start}-{start + TEST_DAYS - 1}, {fold['rows']:,} rows.", flush=True
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"folds": folds, "curves": curves}, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.plots is not None:
        write_plots(args.plots, folds, curves)


if __name__ == "__main__":
    main()
