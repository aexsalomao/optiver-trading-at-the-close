"""Measure the incremental value of auction and order-book transforms on Optiver."""

import argparse
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NotRequired, TypedDict

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from numpy.typing import NDArray

from analysis.feature_eda_deepdive import (
    FOLDS,
    KEYS,
    MIN_TRAIN_ROWS,
    TEST_DAYS,
    TIME,
    TRAIN_DAYS,
    load_data,
)
from analysis.feature_eda_transforms import (
    HISTORICAL_SIZE,
    current_transforms,
    ratio,
    relative_sizes,
    training_size_reference,
)
from optiver.features import RAW_FEATURES

BLOCKS = {
    "stock_id": ("typical_wap_noise", "typical_depth"),
    TIME: ("release_crossing_pressure", "urgency_scaled_imbalance"),
    "imbalance_size": ("imbalance_vs_contra", "auction_share_revision"),
    "imbalance_buy_sell_flag": ("trailing_side", "side_flip"),
    "reference_price": ("reference_in_spreads", "reference_revision"),
    "matched_size": ("matched_growth", "matched_vs_displayed"),
    "far_price": ("far_near_wedge", "far_revision"),
    "near_price": ("near_in_spreads", "near_revision"),
    "bid_price": ("bid_move", "bid_move_in_spreads"),
    "bid_size": ("bid_queue_update", "bid_same_quote_growth"),
    "ask_price": ("ask_move", "ask_move_in_spreads"),
    "ask_size": ("ask_queue_update", "ask_same_quote_growth"),
    "wap": ("wap_return_10s", "wap_return_60s", "wap_relative_30s"),
}
BASE = (
    *RAW_FEATURES,
    "spread",
    "signed_imbalance",
    "wap_reference_gap",
    "minute",
    "auction_phase",
    "unsigned_auction_share",
    "signed_auction_share",
    "signed_log_notional",
    "book_pressure",
    "reference_gap",
    "far_gap",
    "far_gap_capped",
    "near_gap",
    "bid_gap",
    "ask_gap",
    "wap_change_30s",
    *HISTORICAL_SIZE.values(),
)
ALL = tuple(name for block in BLOCKS.values() for name in block)
VARIANTS = {"baseline": (), **BLOCKS, "all_blocks": ALL}
SNAPSHOT_LAGS = {
    10: ("wap", "bid_price", "ask_price", "bid_size", "ask_size", "imbalance_buy_sell_flag"),
    20: ("imbalance_buy_sell_flag",),
    30: (
        "imbalance_buy_sell_flag",
        "matched_size",
        "signed_auction_share",
        "reference_gap",
        "far_gap",
        "near_gap",
    ),
    60: ("wap",),
}
HISTORY = (
    *(f"{name}_lag_{lag}s" for lag, names in SNAPSHOT_LAGS.items() for name in names),
    "wap_snapshot_median_30s",
    *BLOCKS["stock_id"],
)
HISTORY_VARIANTS = {
    "baseline": (),
    "direct_history": HISTORY,
    "engineered_history": tuple(dict.fromkeys((*HISTORY, *ALL))),
}
SENSITIVITY = {
    "imbalance_vs_contra_floor_250": ("imbalance_vs_contra_floor_250",),
    "imbalance_vs_contra_floor_5000": ("imbalance_vs_contra_floor_5000",),
    "auction_share_revision_10s": ("auction_share_revision_10s",),
    "auction_share_revision_60s": ("auction_share_revision_60s",),
}
COMPONENT_VARIANTS: dict[str, tuple[str, ...]] = {
    "baseline": (),
    **{name: (name,) for name in ALL},
    **SENSITIVITY,
}
TRAIN_ROWS = 250_000
SEED = 2026
ROUNDS = 64
RELEASE = 300
HORIZON = 60
CONTRA_FLOOR = 1_000
SPREAD_CAP = 20
FAR_SCALE = 20
BOOTSTRAP_DAYS = 5
BOOTSTRAP_DRAWS = 1999


class DailyLoss(TypedDict):
    rows: list[int]
    absolute_error: list[float]
    early_gain: float
    late_gain: float


class CohortLoss(TypedDict):
    rows: int
    absolute_error: float


class Fold(TypedDict):
    start: int
    training_rows: int
    early_rows: int
    late_rows: int
    feature_coverage: dict[str, float]
    losses: dict[str, DailyLoss]
    common: NotRequired[dict[str, dict[str, CohortLoss]]]


class Result(TypedDict):
    mae: float
    gain: float
    interval: list[float]
    fold_gains: list[float]
    early_gain: float
    late_gain: float


def previous(name: str, lag: int) -> pl.Expr:
    return pl.col(f"{name}_lag_{lag}s")


def with_history(
    snapshots: pl.DataFrame,
    *,
    sensitivity: bool = False,
    lags: Mapping[int, tuple[str, ...]] = SNAPSHOT_LAGS,
) -> pl.DataFrame:
    frame = snapshots
    for lag, names in lags.items():
        if sensitivity and lag in (10, 60):
            names = (*names, "signed_auction_share")
        history = snapshots.select(
            *KEYS[:2],
            (pl.col(TIME) + lag).alias(TIME),
            *(pl.col(name).alias(f"{name}_lag_{lag}s") for name in names),
        )
        frame = frame.join(history, on=KEYS, how="left", validate="1:1")
    return frame


def snapshot_transforms(raw: pl.DataFrame, *, sensitivity: bool = False) -> pl.DataFrame:
    frame = with_history(current_transforms(raw), sensitivity=sensitivity)
    sec = pl.col(TIME)
    flag = pl.col("imbalance_buy_sell_flag")
    previous_flag = previous("imbalance_buy_sell_flag", 10)
    imbalance = pl.col("imbalance_size")
    matched = pl.col("matched_size")
    bid_size, ask_size = pl.col("bid_size"), pl.col("ask_size")
    depth = bid_size + ask_size
    bid, ask, wap = pl.col("bid_price"), pl.col("ask_price"), pl.col("wap")
    spread = ask - bid
    mid = (ask + bid) / 2
    contra = pl.when(flag > 0).then(ask_size).otherwise(bid_size)
    # Weight pressure only when a forecast straddles the release boundary.
    crossing_share = (
        pl.when(sec < RELEASE).then(((sec + HORIZON - RELEASE) / HORIZON).clip(0, 1)).otherwise(0)
    )
    expressions = [
        spread.alias("spread"),
        (flag.cast(pl.Float64) * imbalance).alias("signed_imbalance"),
        (wap - pl.col("reference_price")).alias("wap_reference_gap"),
        depth.log1p().alias("log_depth"),
        (crossing_share * pl.col("book_pressure")).alias("release_crossing_pressure"),
        (pl.col("signed_auction_share") / ((600 - sec) / HORIZON).sqrt()).alias(
            "urgency_scaled_imbalance"
        ),
        (flag * ratio(imbalance, contra + CONTRA_FLOOR).log1p()).alias("imbalance_vs_contra"),
        (pl.col("signed_auction_share") - previous("signed_auction_share", 30)).alias(
            "auction_share_revision"
        ),
        (
            (
                previous_flag
                + previous("imbalance_buy_sell_flag", 20)
                + previous("imbalance_buy_sell_flag", 30)
            )
            / 3
        ).alias("trailing_side"),
        (flag * (flag * previous_flag < 0)).alias("side_flip"),
        (matched.log1p() - previous("matched_size", 30).log1p()).alias("matched_growth"),
        (matched.log1p() - depth.log1p()).alias("matched_vs_displayed"),
        ((10_000 / FAR_SCALE) * (ratio(pl.col("far_price"), pl.col("near_price")) - 1))
        .arcsinh()
        .alias("far_near_wedge"),
        (10_000 * ratio(wap, previous("wap", 10)).log()).alias("wap_return_10s"),
        (10_000 * ratio(wap, previous("wap", 60)).log()).alias("wap_return_60s"),
    ]
    for name in ("reference", "near", "far"):
        gap = f"{name}_gap"
        revision = pl.col(gap) - previous(gap, 30)
        if name == "far":
            revision = (revision / FAR_SCALE).arcsinh()
        else:
            expressions.append(
                ratio(pl.col(f"{name}_price") - mid, spread)
                .clip(-SPREAD_CAP, SPREAD_CAP)
                .alias(f"{name}_in_spreads")
            )
        expressions.append(revision.alias(f"{name}_revision"))

    old_spread = previous("ask_price", 10) - previous("bid_price", 10)
    queues = {
        side: ratio(pl.col(f"{side}_size"), pl.col(f"{side}_price")) for side in ("bid", "ask")
    }
    old_queues = {
        side: ratio(previous(f"{side}_size", 10), previous(f"{side}_price", 10)) for side in queues
    }
    mean_depth = (queues["bid"] + queues["ask"] + old_queues["bid"] + old_queues["ask"]) / 2
    for side in queues:
        price = pl.col(f"{side}_price")
        old_price = previous(f"{side}_price", 10)
        queue, old_queue = queues[side], old_queues[side]
        towards_market = (price - old_price) * (1 if side == "bid" else -1)
        update = queue * (towards_market >= 0) - old_queue * (towards_market <= 0)
        expressions.extend(
            [
                (10_000 * ratio(price, old_price).log()).alias(f"{side}_move"),
                ratio(price - old_price, old_spread)
                .clip(-SPREAD_CAP, SPREAD_CAP)
                .alias(f"{side}_move_in_spreads"),
                ratio(update, mean_depth).alias(f"{side}_queue_update"),
                pl.when(price == old_price)
                .then(queue.log1p() - old_queue.log1p())
                .alias(f"{side}_same_quote_growth"),
            ]
        )

    if sensitivity:
        expressions.extend(
            (flag * ratio(imbalance, contra + floor).log1p()).alias(
                f"imbalance_vs_contra_floor_{floor}"
            )
            for floor in (250, 5000)
        )
        expressions.extend(
            (pl.col("signed_auction_share") - previous("signed_auction_share", lag)).alias(
                f"auction_share_revision_{lag}s"
            )
            for lag in (10, 60)
        )
    frame = frame.with_columns(expressions)
    # This comparison is deployable only when the current cross-section is visible.
    # The cross-sectional median includes the current stock.
    frame = (
        frame.with_columns(
            pl.col("wap_change_30s").median().over("date_id", TIME).alias("wap_snapshot_median_30s")
        )
        .with_columns(
            (pl.col("wap_change_30s") - pl.col("wap_snapshot_median_30s")).alias("wap_relative_30s")
        )
        .select(
            "date_id",
            "target",
            *(name for name in BASE if name not in HISTORICAL_SIZE.values()),
            "log_depth",
            *(name for name in ALL if name not in BLOCKS["stock_id"]),
            *(name for name in HISTORY if name not in BLOCKS["stock_id"]),
            *(SENSITIVITY if sensitivity else ()),
        )
    )
    return frame.with_columns(
        pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)
        for name in ("wap_return_10s", "wap_return_60s", "log_depth", "bid_move", "ask_move")
    )


def stock_profiles(train: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    phase = "auction_phase"
    column_map = {
        "typical_wap_noise": pl.col("wap_return_10s").abs(),
        "typical_depth": pl.col("log_depth"),
    }
    reference = train.group_by("stock_id", phase).agg(
        pl.when(expr.count() >= MIN_TRAIN_ROWS).then(expr.median()).alias(name)
        for name, expr in column_map.items()
    )
    fallback = train.group_by(phase).agg(
        expr.median().alias(f"{name}_pooled") for name, expr in column_map.items()
    )
    return reference, fallback


def apply_profiles(
    frame: pl.DataFrame,
    size_reference: tuple[pl.DataFrame, pl.DataFrame],
    stock_reference: tuple[pl.DataFrame, pl.DataFrame],
) -> pl.DataFrame:
    stocks, phases = stock_reference
    return (
        relative_sizes(frame, *size_reference)
        .join(stocks, on=["stock_id", "auction_phase"], how="left", validate="m:1")
        .join(phases, on="auction_phase", how="left", validate="m:1")
        .with_columns(
            pl.coalesce(name, f"{name}_pooled").alias(name) for name in BLOCKS["stock_id"]
        )
        .drop(f"{name}_pooled" for name in BLOCKS["stock_id"])
    )


def fit_l1(
    features: NDArray[np.float32],
    labels: NDArray[np.float64],
    *,
    threads: int,
    rounds: int,
    weight: NDArray[np.float64] | None = None,
) -> lgb.Booster:
    dataset = lgb.Dataset(features, label=labels, weight=weight)
    return lgb.train(
        {
            "objective": "regression_l1",
            "learning_rate": 0.08,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "max_bin": 63,
            "num_threads": threads,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "seed": SEED,
        },
        dataset,
        num_boost_round=rounds,
    )


def run_fold(
    frame: pl.DataFrame,
    start: int,
    threads: int,
    train_rows: int,
    rounds: int,
    variants: dict[str, tuple[str, ...]],
    *,
    augment: Callable[[pl.DataFrame, pl.DataFrame, pl.DataFrame], tuple[pl.DataFrame, pl.DataFrame]]
    | None = None,
    cohorts: Mapping[str, tuple[str, ...]] | None = None,
) -> Fold:
    train = frame.filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start - 1))
    training_history = train if augment is not None else None
    test = frame.filter(pl.col("date_id").is_between(start, start + TEST_DAYS - 1))
    size_reference = training_size_reference(train)
    stock_reference = stock_profiles(train)
    train = train.filter(pl.col("target").is_not_null()).sort("date_id", TIME, "stock_id")
    train = train.sample(min(train_rows, train.height), seed=SEED + start)
    train = apply_profiles(train, size_reference, stock_reference)
    test = apply_profiles(
        test.filter(pl.col("target").is_not_null()), size_reference, stock_reference
    )
    if augment is not None and training_history is not None:
        train, test = augment(training_history, train, test)
    days = test["date_id"].to_numpy() - start
    early = test[TIME].to_numpy() < RELEASE
    y_train, y_test = train["target"].to_numpy(), test["target"].to_numpy()
    counts = np.bincount(days, minlength=TEST_DAYS)
    if (counts == 0).any():
        raise ValueError(f"Expected labeled observations on all {TEST_DAYS} days from {start}.")

    columns = tuple(dict.fromkeys((*BASE, *ALL, *(name for v in variants.values() for name in v))))
    train_x = train.select(columns).to_numpy().astype(np.float32)
    test_x = test.select(columns).to_numpy().astype(np.float32)
    indices = {name: i for i, name in enumerate(columns)}
    coverage = {name: float(np.isfinite(test_x[:, indices[name]]).mean()) for name in columns}
    members: dict[str, list[str]] = {}
    masks: dict[str, NDArray[np.bool_]] = {}
    common: dict[str, dict[str, CohortLoss]] = {}
    if cohorts is not None:
        for key, names in cohorts.items():
            mask = np.ones(test.height, dtype=bool)
            for name in names:
                members.setdefault(name, []).append(key)
                for column in variants[name]:
                    mask &= np.isfinite(test_x[:, indices[column]])
            masks[key] = mask
            common[key] = {}
    losses: dict[str, DailyLoss] = {}
    base_error = np.zeros_like(y_test)
    for variant, additions in variants.items():
        use = [indices[name] for name in (*BASE, *additions)]
        model = fit_l1(train_x[:, use], y_train, threads=threads, rounds=rounds)
        error = np.abs(y_test - model.predict(test_x[:, use], num_threads=threads))
        if variant == "baseline":
            base_error = error
        gain = base_error - error
        losses[variant] = {
            "rows": counts.tolist(),
            "absolute_error": np.bincount(days, weights=error, minlength=TEST_DAYS).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        for key in members.get(variant, ()):
            mask = masks[key]
            common[key][variant] = {
                "rows": int(mask.sum()),
                "absolute_error": float(error[mask].sum()),
            }
        print(f"{start} {variant}: MAE {error.mean():.6f}", flush=True)

    return {
        "start": start,
        "training_rows": train.height,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": coverage,
        "losses": losses,
        **({"common": common} if cohorts is not None else {}),
    }


def summarize(
    folds: list[Fold], reference: str = "baseline", *, variants: tuple[str, ...] | None = None
) -> dict[str, Result]:
    rows = np.array([fold["losses"]["baseline"]["rows"] for fold in folds])
    base = np.array([fold["losses"][reference]["absolute_error"] for fold in folds])
    ref_early = sum(fold["losses"][reference]["early_gain"] for fold in folds)
    ref_late = sum(fold["losses"][reference]["late_gain"] for fold in folds)
    rng = np.random.default_rng(SEED)
    n_blocks = (TEST_DAYS + BOOTSTRAP_DAYS - 1) // BOOTSTRAP_DAYS
    blocks = rng.integers(0, TEST_DAYS, size=(BOOTSTRAP_DRAWS, len(folds), n_blocks, 1))
    days = ((blocks + np.arange(BOOTSTRAP_DAYS)) % TEST_DAYS).reshape(
        BOOTSTRAP_DRAWS, len(folds), -1
    )[:, :, :TEST_DAYS]
    windows = np.arange(len(folds))[None, :, None]
    sampled_rows = rows[windows, days].sum(axis=(1, 2))
    results: dict[str, Result] = {}
    for variant in variants if variants is not None else folds[0]["losses"]:
        scores = [fold["losses"][variant] for fold in folds]
        error = np.array([score["absolute_error"] for score in scores])
        gain = base - error
        bootstrap = gain[windows, days].sum(axis=(1, 2)) / sampled_rows
        results[variant] = {
            "mae": float(error.sum() / rows.sum()),
            "gain": float(gain.sum() / rows.sum()),
            "interval": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            "fold_gains": (gain.sum(axis=1) / rows.sum(axis=1)).tolist(),
            "early_gain": (sum(score["early_gain"] for score in scores) - ref_early)
            / sum(fold["early_rows"] for fold in folds),
            "late_gain": (sum(score["late_gain"] for score in scores) - ref_late)
            / sum(fold["late_rows"] for fold in folds),
        }
    return results


def write_chart(path: Path, folds: list[Fold], results: dict[str, Result]) -> None:
    names = [name for name in results if name != "baseline"]
    labels = {
        "all_blocks": "All blocks",
        "direct_history": "Direct history",
        "engineered_history": "Direct history + transforms",
    }
    values: NDArray[np.float64] = np.array(
        [
            [
                *results[name]["fold_gains"],
                results[name]["early_gain"],
                results[name]["late_gain"],
                results[name]["gain"],
            ]
            for name in names
        ]
    )
    limit = float(np.abs(values).max())
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=[
                *(f"{f['start']}-{f['start'] + TEST_DAYS - 1}" for f in folds),
                "Before 300s",
                "From 300s",
                "Pooled",
            ],
            y=[labels.get(name, name) for name in names],
            colorscale=[[0, "#ad4350"], [0.5, "#f6f4ef"], [1, "#147b76"]],
            zmin=-limit,
            zmax=limit,
            colorbar={"title": "MAE gain (bps)"},
            texttemplate="%{z:+.4f}",
            textfont={"size": 12},
            hovertemplate="%{y}<br>%{x}: %{z:+.5f} bps<extra></extra>",
            xgap=2,
            ygap=2,
        )
    )
    figure.update_layout(
        title="What each transform block adds to the joint Optiver model",
        template="plotly_white",
        margin={"l": 180, "r": 92, "t": 76, "b": 47},
        width=1030,
        height=max(620, 105 + len(names) * 31),
    )
    figure.update_yaxes(autorange="reversed", automargin=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.write_image(str(path), scale=2)
    figure.write_html(str(path.with_suffix(".html")), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/feature_eda_discoveries.json")
    )
    parser.add_argument("--chart", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-rows", type=int, default=TRAIN_ROWS)
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--matched-history", action="store_true", help="Compare with direct history controls."
    )
    comparison.add_argument(
        "--components", action="store_true", help="Screen each transform against the benchmark."
    )
    args = parser.parse_args()
    if min(args.threads, args.train_rows, args.rounds) < 1:
        parser.error("Threads, training rows and boosting rounds must be positive.")
    raw = load_data(args.data).filter(
        pl.col("date_id").is_between(FOLDS[0] - TRAIN_DAYS, FOLDS[-1] + TEST_DAYS - 1)
    )
    frame = snapshot_transforms(raw, sensitivity=args.components)
    print(f"Built transforms for {frame.height:,} snapshots.", flush=True)
    variants = VARIANTS
    if args.matched_history:
        variants = HISTORY_VARIANTS
    if args.components:
        variants = COMPONENT_VARIANTS
    folds = [
        run_fold(frame, start, args.threads, args.train_rows, args.rounds, variants)
        for start in FOLDS
    ]
    results = summarize(folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "base_features": BASE,
                "blocks": BLOCKS,
                "variants": variants,
                "rounds": args.rounds,
                "folds": folds,
                "results": results,
                **(
                    {"results_vs_direct_history": summarize(folds, "direct_history")}
                    if args.matched_history
                    else {}
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.chart:
        write_chart(args.chart, folds, results)


if __name__ == "__main__":
    main()
