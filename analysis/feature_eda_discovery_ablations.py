"""Sweep the second-pass Optiver transforms one setting at a time."""

import argparse
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS, load_data
from analysis.feature_eda_discoveries import (
    CONTRA_FLOOR,
    FAR_SCALE,
    HORIZON,
    RELEASE,
    ROUNDS,
    SPREAD_CAP,
    TRAIN_ROWS,
    Fold,
    previous,
    run_fold,
    snapshot_transforms,
    summarize,
    with_history,
)
from analysis.feature_eda_transforms import current_transforms, ratio
from optiver.features import RAW_FEATURES

Value = int | float | str | None
RELEASE_PHASE = "release_phase"


@dataclass(frozen=True)
class Setting:
    label: str
    column: str
    original: bool


@dataclass(frozen=True)
class Sweep:
    source: str
    key: str
    label: str
    original: str
    settings: tuple[Setting, ...]


@dataclass(frozen=True)
class Profile:
    column: str
    input_name: str
    days: int = TRAIN_DAYS
    grouping: str = "auction_phase"
    minimum: int = 50


class Score(TypedDict):
    label: str
    original: bool
    coverage: float
    gain: float
    delta: float
    common_delta: float
    fold_deltas: list[float]
    interval: list[float]


class Study(TypedDict):
    source: str
    key: str
    label: str
    common_rows: int
    scores: list[Score]


def clip(expr: pl.Expr, cap: int | None) -> pl.Expr:
    return expr if cap is None else expr.clip(-cap, cap)


def log_return(price: str, lag: int) -> pl.Expr:
    return 10_000 * ratio(pl.col(price), previous(price, lag)).log()


def spread_at(lag: int) -> pl.Expr:
    return previous("ask_price", lag) - previous("bid_price", lag)


def quote_move(side: str, lag: int, cap: int | None) -> pl.Expr:
    price = f"{side}_price"
    return clip(ratio(pl.col(price) - previous(price, lag), spread_at(lag)), cap)


def queue(side: str, lag: int) -> pl.Expr:
    size, price = f"{side}_size", f"{side}_price"
    return (
        ratio(previous(size, lag), previous(price, lag))
        if lag
        else ratio(pl.col(size), pl.col(price))
    )


def queue_update(side: str, lag: int, current_weight: float) -> pl.Expr:
    price = f"{side}_price"
    movement = (pl.col(price) - previous(price, lag)) * (1 if side == "bid" else -1)
    update = queue(side, 0) * (movement >= 0) - queue(side, lag) * (movement <= 0)
    depth = (queue("bid", 0) + queue("ask", 0)) * current_weight + (
        queue("bid", lag) + queue("ask", lag)
    ) * (1 - current_weight)
    return ratio(update, depth)


def log_change(now: pl.Expr, earlier: pl.Expr, scale: int) -> pl.Expr:
    return (now / scale).log1p() - (earlier / scale).log1p()


def same_quote_growth(side: str, lag: int, scale: int) -> pl.Expr:
    price = f"{side}_price"
    return pl.when(pl.col(price) == previous(price, lag)).then(
        log_change(queue(side, 0), queue(side, lag), scale)
    )


def relative_wap(lag: int, center: str) -> pl.Expr:
    ret = 10_000 * (ratio(pl.col("wap"), previous("wap", lag)) - 1)
    snapshot = ["date_id", TIME]
    if center == "median":
        center_value = ret.median().over(snapshot)
    elif center == "mean":
        center_value = ret.mean().over(snapshot)
    else:
        center_value = pl.col(f"_winsor_{lag}").mean().over(snapshot)
    return ret - center_value


def definitions() -> tuple[list[Sweep], list[pl.Expr], list[Profile]]:
    sweeps: list[Sweep] = []
    expressions: list[pl.Expr] = []
    profiles: list[Profile] = []

    def sweep(
        source: str,
        feature: str,
        key: str,
        label: str,
        values: Sequence[Any],
        original: Value,
        expression: Callable[[Any], pl.Expr] | None = None,
        *,
        existing: dict[Value, str] | None = None,
        profile: Callable[[str, Any], Profile] | None = None,
    ) -> None:
        settings = []
        for index, value in enumerate(values):
            used = value == original
            column = feature if used else (existing or {}).get(value, "")
            if not column:
                column = f"{key}_{index}"
                if profile is not None:
                    profiles.append(profile(column, value))
                elif expression is not None:
                    expr = expression(value)
                    expressions.append(
                        pl.when(expr.is_finite()).then(expr).cast(pl.Float32).alias(column)
                    )
            settings.append(Setting("Uncapped" if value is None else str(value), column, used))
        sweeps.append(Sweep(source, key, label, feature, tuple(settings)))

    for feature, input_name, label in (
        ("typical_wap_noise", "profile_noise_10", "WAP noise"),
        ("typical_depth", "log_depth", "Displayed depth"),
    ):
        sweep(
            "stock_id",
            feature,
            f"{feature}_lookback",
            f"{label} lookback (days)",
            (30, 60, 120),
            120,
            profile=lambda col, value, name=input_name: Profile(col, name, days=value),
        )
        sweep(
            "stock_id",
            feature,
            f"{feature}_support",
            f"{label} minimum rows",
            (50, 250, 1000),
            50,
            profile=lambda col, value, name=input_name: Profile(col, name, minimum=value),
        )
        sweep(
            "stock_id",
            feature,
            f"{feature}_clock",
            f"{label} clock grouping",
            ("release_phase", "auction_phase", TIME),
            "auction_phase",
            profile=lambda col, value, name=input_name: Profile(col, name, grouping=value),
        )
    sweep(
        "stock_id",
        "typical_wap_noise",
        "profile_noise_lag",
        "WAP noise lag (s)",
        (10, 30, 60),
        10,
        profile=lambda col, value: Profile(col, f"profile_noise_{value}"),
    )

    sec = pl.col(TIME)
    overlap = ((sec + HORIZON - RELEASE) / HORIZON).clip(0, 1)
    sweep(
        TIME,
        "release_crossing_pressure",
        "release_shape",
        "Release weight exponent",
        (0, 0.5, 1, 2),
        1,
        lambda p: (
            pl.col("book_pressure")
            * pl.when((sec < RELEASE) & (overlap > 0)).then(overlap.pow(p)).otherwise(0)
        ),
    )
    sweep(
        TIME,
        "urgency_scaled_imbalance",
        "urgency_power",
        "Urgency exponent",
        (0, 0.25, 0.5, 1),
        0.5,
        lambda p: pl.col("signed_auction_share") / ((600 - sec) / HORIZON).pow(p),
        existing={0: "baseline"},
    )

    flag_name = "imbalance_buy_sell_flag"
    flag = pl.col(flag_name)
    imbalance = pl.col("imbalance_size")
    contra = pl.when(flag > 0).then(pl.col("ask_size")).otherwise(pl.col("bid_size"))
    sweep(
        "imbalance_size",
        "imbalance_vs_contra",
        "contra_floor",
        "Contra depth floor",
        (0, 250, CONTRA_FLOOR, 5000, 25000),
        CONTRA_FLOOR,
        lambda floor: flag * ratio(imbalance, contra + floor).log1p(),
    )
    sweep(
        "imbalance_size",
        "auction_share_revision",
        "auction_revision_lag",
        "Signed share revision lag (s)",
        (10, 20, 30, 60, 120),
        30,
        lambda lag: pl.col("signed_auction_share") - previous("signed_auction_share", lag),
    )
    sweep(
        flag_name,
        "trailing_side",
        "side_window",
        "Trailing sign window (s)",
        (10, 20, 30, 60),
        30,
        lambda lag: (
            pl.sum_horizontal(
                [previous(flag_name, t) for t in range(10, lag + 1, 10)], ignore_nulls=False
            )
            / (lag // 10)
        ),
    )
    sweep(
        flag_name,
        "side_flip",
        "flip_lag",
        "Side flip lag (s)",
        (10, 20, 30, 60),
        10,
        lambda lag: flag * (flag * previous(flag_name, lag) < 0),
    )

    bid, ask = pl.col("bid_price"), pl.col("ask_price")
    for name in ("reference", "near"):
        sweep(
            f"{name}_price",
            f"{name}_in_spreads",
            f"{name}_spread_cap",
            "Gap cap (spreads)",
            (5, SPREAD_CAP, 100, None),
            SPREAD_CAP,
            lambda cap, price=f"{name}_price": clip(
                ratio(pl.col(price) - (bid + ask) / 2, ask - bid), cap
            ),
        )
        gap = f"{name}_gap"
        sweep(
            f"{name}_price",
            f"{name}_revision",
            f"{name}_revision_lag",
            "Gap revision lag (s)",
            (10, 30, 60, 120),
            30,
            lambda lag, column=gap: pl.col(column) - previous(column, lag),
        )

    matched = pl.col("matched_size")
    depth = pl.col("bid_size") + pl.col("ask_size")
    sweep(
        "matched_size",
        "matched_growth",
        "matched_growth_lag",
        "Matched growth lag (s)",
        (10, 30, 60, 120),
        30,
        lambda lag: log_change(matched, previous("matched_size", lag), 1),
    )
    sweep(
        "matched_size",
        "matched_growth",
        "matched_growth_scale",
        "Growth log offset",
        (1, 1000, 100000),
        1,
        lambda scale: log_change(matched, previous("matched_size", 30), scale),
    )
    sweep(
        "matched_size",
        "matched_vs_displayed",
        "matched_depth_scale",
        "Depth ratio log offset",
        (1, 1000, 100000),
        1,
        lambda scale: log_change(matched, depth, scale),
    )

    far_wedge = 10_000 * (ratio(pl.col("far_price"), pl.col("near_price")) - 1)
    far_revision = pl.col("far_gap") - previous("far_gap", 30)
    for name, label, expr in (
        ("far_near_wedge", "Far-to-near wedge scale (bps)", far_wedge),
        ("far_revision", "Far revision scale (bps)", far_revision),
    ):
        sweep(
            "far_price",
            name,
            f"{name}_scale",
            label,
            (5, FAR_SCALE, 100, "Raw"),
            FAR_SCALE,
            lambda scale, gap=expr: gap if scale == "Raw" else (gap / scale).arcsinh(),
        )
    sweep(
        "far_price",
        "far_revision",
        "far_revision_lag",
        "Far revision lag (s)",
        (10, 30, 60, 120),
        30,
        lambda lag: ((pl.col("far_gap") - previous("far_gap", lag)) / FAR_SCALE).arcsinh(),
    )

    for side in ("bid", "ask"):
        price, size = f"{side}_price", f"{side}_size"
        sweep(
            price,
            f"{side}_move",
            f"{side}_move_lag",
            "Quote log move lag (s)",
            (10, 30, 60),
            10,
            lambda lag, name=price: log_return(name, lag),
        )
        sweep(
            price,
            f"{side}_move_in_spreads",
            f"{side}_spread_lag",
            "Scaled quote lag (s)",
            (10, 30, 60),
            10,
            lambda lag, book_side=side: quote_move(book_side, lag, SPREAD_CAP),
        )
        sweep(
            price,
            f"{side}_move_in_spreads",
            f"{side}_spread_cap",
            "Scaled move cap (spreads)",
            (5, SPREAD_CAP, 100, None),
            SPREAD_CAP,
            lambda cap, book_side=side: quote_move(book_side, 10, cap),
        )
        sweep(
            size,
            f"{side}_queue_update",
            f"{side}_queue_lag",
            "Queue update lag (s)",
            (10, 20, 30, 60),
            10,
            lambda lag, book_side=side: queue_update(book_side, lag, 0.5),
        )
        sweep(
            size,
            f"{side}_queue_update",
            f"{side}_queue_weight",
            "Current depth weight",
            (0, 0.5, 1),
            0.5,
            lambda w, book_side=side: queue_update(book_side, 10, w),
        )
        sweep(
            size,
            f"{side}_same_quote_growth",
            f"{side}_growth_lag",
            "Same-quote growth lag (s)",
            (10, 20, 30, 60),
            10,
            lambda lag, book_side=side: same_quote_growth(book_side, lag, 1),
        )
        sweep(
            size,
            f"{side}_same_quote_growth",
            f"{side}_growth_scale",
            "Same-quote log offset",
            (1, 1000, 100000),
            1,
            lambda scale, book_side=side: same_quote_growth(book_side, 10, scale),
        )

    sweep(
        "wap",
        "wap_return_10s",
        "wap_log_lag",
        "WAP log return lag (s)",
        (10, 20, 30, 60, 120),
        10,
        lambda lag: log_return("wap", lag),
        existing={60: "wap_return_60s"},
    )
    sweep(
        "wap",
        "wap_relative_30s",
        "wap_relative_lag",
        "Batch-relative return lag (s)",
        (10, 30, 60, 120),
        30,
        lambda lag: relative_wap(lag, "median"),
    )
    sweep(
        "wap",
        "wap_relative_30s",
        "wap_relative_center",
        "Batch center",
        ("median", "mean", "winsorized mean"),
        "median",
        lambda center: relative_wap(30, center),
    )
    return sweeps, expressions, profiles


def build_frame(raw: pl.DataFrame, expressions: list[pl.Expr]) -> pl.DataFrame:
    quotes = ("bid_price", "ask_price", "bid_size", "ask_size")
    prices = ("wap", "reference_gap", "near_gap", "far_gap")
    auction = ("matched_size", "signed_auction_share")
    side = ("imbalance_buy_sell_flag",)
    history = {
        10: (*quotes, *prices, *auction, *side),
        20: (*quotes, "wap", "signed_auction_share", *side),
        30: (*quotes, *prices, *auction, *side),
        40: side,
        50: side,
        60: (*quotes, *prices, *auction, *side),
        120: (*prices, *auction),
    }
    original = snapshot_transforms(raw)
    snapshots = current_transforms(raw).drop("target")
    prior = with_history(snapshots, lags=history)
    del snapshots
    # The only winsorized setting uses 30s. Materialize before the second window
    # aggregation to support the version of Polars on Kaggle.
    ret = 10_000 * (ratio(pl.col("wap"), previous("wap", 30)) - 1)
    low = ret.quantile(0.1, interpolation="linear").over("date_id", TIME)
    high = ret.quantile(0.9, interpolation="linear").over("date_id", TIME)
    prior = prior.with_columns(ret.clip(low, high).alias("_winsor_30"))
    alt = prior.select(
        *KEYS,
        (pl.col(TIME) >= RELEASE).cast(pl.Int8).alias(RELEASE_PHASE),
        *(
            pl.when(log_return("wap", lag).is_finite())
            .then(log_return("wap", lag).abs())
            .alias(f"profile_noise_{lag}")
            for lag in (10, 30, 60)
        ),
        *expressions,
    )
    return original.join(alt, on=KEYS, how="left", validate="1:1")


def augment_profiles(
    history: pl.DataFrame,
    train: pl.DataFrame,
    test: pl.DataFrame,
    profiles: list[Profile],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    last_day = history["date_id"].max()
    if not isinstance(last_day, int):
        raise ValueError("Expected nonempty integer trading dates.")
    for profile in profiles:
        key = profile.grouping
        sample = history.filter(pl.col("date_id") > last_day - profile.days)
        value = pl.col(profile.input_name)
        pooled = sample.group_by(key).agg(value.median().alias("pooled"))
        by_stock = (
            sample.group_by("stock_id", key)
            .agg(pl.when(value.count() >= profile.minimum).then(value.median()).alias("stock"))
            .join(pooled, on=key, how="left", validate="m:1")
            .select("stock_id", key, pl.coalesce("stock", "pooled").alias(profile.column))
        )
        train = train.join(by_stock, on=["stock_id", key], how="left", validate="m:1")
        test = test.join(by_stock, on=["stock_id", key], how="left", validate="m:1")
        # The by-stock lookup lacks rows for unheard-of stocks or phases.
        if train[profile.column].null_count() or test[profile.column].null_count():
            pooled = pooled.rename({"pooled": f"{profile.column}_pooled"})
            train = fill_profile(train, pooled, key, profile.column)
            test = fill_profile(test, pooled, key, profile.column)
    return train, test


def fill_profile(frame: pl.DataFrame, pooled: pl.DataFrame, key: str, column: str) -> pl.DataFrame:
    fallback = f"{column}_pooled"
    return (
        frame.join(pooled, on=key, how="left", validate="m:1")
        .with_columns(pl.coalesce(column, fallback).alias(column))
        .drop(fallback)
    )


def study_results(sweeps: list[Sweep], folds: list[Fold]) -> list[Study]:
    baseline = summarize(folds)
    total_rows = sum(sum(fold["losses"]["baseline"]["rows"]) for fold in folds)
    results: list[Study] = []
    for sweep in sweeps:
        keys = tuple(s.column for s in sweep.settings)
        versus_original = summarize(folds, sweep.original, variants=keys)
        common = [fold["common"][sweep.key] for fold in folds]
        common_rows = sum(part[sweep.original]["rows"] for part in common)
        if common_rows == 0:
            raise ValueError(f"No common support for {sweep.key}.")
        scores: list[Score] = []
        for setting in sweep.settings:
            name = setting.column
            paired = versus_original[name]
            observed = sum(
                sum(fold["losses"]["baseline"]["rows"]) * fold["feature_coverage"].get(name, 1)
                for fold in folds
            )
            common_gain = (
                sum(
                    part[sweep.original]["absolute_error"] - part[name]["absolute_error"]
                    for part in common
                )
                / common_rows
            )
            scores.append(
                {
                    "label": setting.label,
                    "original": setting.original,
                    "coverage": observed / total_rows,
                    "gain": baseline[name]["gain"],
                    "delta": paired["gain"],
                    "common_delta": common_gain,
                    "fold_deltas": paired["fold_gains"],
                    "interval": paired["interval"],
                }
            )
        results.append(
            {
                "source": sweep.source,
                "key": sweep.key,
                "label": sweep.label,
                "common_rows": common_rows,
                "scores": scores,
            }
        )
    return results


def write_plots(path: Path, studies: list[Study]) -> None:
    titles = {
        "release_phase": "2 phases",
        "auction_phase": "4 phases",
        TIME: "Exact second",
        "winsorized mean": "Winsorized",
    }
    path.mkdir(parents=True, exist_ok=True)
    for source in RAW_FEATURES:
        subset = [study for study in studies if study["source"] == source]
        if not subset:
            continue
        rows = (len(subset) + 1) // 2
        height = 155 + rows * 205
        figure = make_subplots(
            rows=rows,
            cols=2,
            subplot_titles=[study["label"] for study in subset],
            vertical_spacing=0.13 if rows < 4 else 0.1,
            horizontal_spacing=0.13,
        )
        for index, study in enumerate(subset):
            row, col = index // 2 + 1, index % 2 + 1
            scores = study["scores"]
            labels = [titles.get(s["label"], s["label"]) for s in scores]
            full = [s["delta"] for s in scores]
            figure.add_trace(
                go.Scatter(
                    x=labels,
                    y=full,
                    name="All test rows",
                    mode="markers",
                    marker={
                        "color": ["#183252" if s["original"] else "#2a7f79" for s in scores],
                        "size": [10 if s["original"] else 8 for s in scores],
                    },
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": [max(0, s["interval"][1] - s["delta"]) for s in scores],
                        "arrayminus": [max(0, s["delta"] - s["interval"][0]) for s in scores],
                        "color": "#829696",
                        "width": 3,
                    },
                    customdata=[[s["coverage"], s["gain"]] for s in scores],
                    hovertemplate=(
                        "%{x}<br>Delta vs original %{y:+.5f} bps<br>"
                        "Finite %{customdata[0]:.1%}<br>Gain vs benchmark %{customdata[1]:+.5f} bps"
                        "<extra></extra>"
                    ),
                    showlegend=index == 0,
                ),
                row=row,
                col=col,
            )
            figure.add_trace(
                go.Scatter(
                    x=labels,
                    y=[s["common_delta"] for s in scores],
                    name="Common support",
                    mode="markers",
                    marker={"color": "#a25e11", "symbol": "diamond-open", "size": 9},
                    customdata=[study["common_rows"]] * len(scores),
                    hovertemplate=(
                        "%{x}<br>Delta vs original %{y:+.5f} bps<br>"
                        "Common rows %{customdata:,}<extra></extra>"
                    ),
                    showlegend=index == 0,
                ),
                row=row,
                col=col,
            )
            figure.add_hline(y=0, line_color="#a7b2bb", line_width=1, row=row, col=col)
            figure.update_xaxes(type="category", row=row, col=col)
            lower = min(
                0.0, *(min(s["interval"][0], s["common_delta"], s["delta"]) for s in scores)
            )
            upper = max(
                0.0, *(max(s["interval"][1], s["common_delta"], s["delta"]) for s in scores)
            )
            pad = max(0.00008, (upper - lower) * 0.08)
            figure.update_yaxes(
                tickformat=".4f", range=[lower - pad, upper + pad], row=row, col=col
            )
        figure.update_layout(
            title={
                "text": f"{source} parameter ablations | MAE gain vs original (bps)",
                "x": 0.065,
                "y": 0.974,
                "yanchor": "top",
            },
            template="plotly_white",
            width=1000,
            height=height,
            margin={"l": 67, "r": 42, "t": 115, "b": 40},
            legend={
                "orientation": "h",
                "x": 0,
                "y": 1 + 40 / (height - 155),
                "yanchor": "bottom",
            },
        )
        figure.write_image(str(path / f"{source}.png"), scale=1.5)
        figure.write_html(str(path / f"{source}.html"), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/feature_eda_discovery_ablations.json")
    )
    parser.add_argument("--plots", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1:
        parser.error("Threads and workers must be positive.")
    if args.plot_only:
        if args.plots is None:
            parser.error("--plot-only requires --plots.")
        write_plots(args.plots, json.loads(args.output.read_text(encoding="utf-8"))["studies"])
        return

    sweeps, expressions, profiles = definitions()
    variants: dict[str, tuple[str, ...]] = {"baseline": ()}
    cohorts = {}
    for sweep in sweeps:
        cohorts[sweep.key] = tuple(setting.column for setting in sweep.settings)
        for setting in sweep.settings:
            if setting.column != "baseline":
                variants[setting.column] = (setting.column,)

    raw = load_data(args.data).filter(
        pl.col("date_id").is_between(FOLDS[0] - TRAIN_DAYS, FOLDS[-1] + TEST_DAYS - 1)
    )
    frame = build_frame(raw, expressions)
    del raw
    print(f"Built {len(sweeps)} sweeps with {len(variants)} model configurations.", flush=True)

    def evaluate(start: int) -> Fold:
        return run_fold(
            frame,
            start,
            args.threads,
            TRAIN_ROWS,
            ROUNDS,
            variants,
            cohorts=cohorts,
            augment=lambda history, train, test: augment_profiles(history, train, test, profiles),
        )

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        folds = list(pool.map(evaluate, FOLDS))
    results = study_results(sweeps, folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "settings": len(variants),
                "folds": folds,
                "studies": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.plots is not None:
        write_plots(args.plots, results)


if __name__ == "__main__":
    main()
