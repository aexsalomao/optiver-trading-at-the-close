"""Run one-factor ablations of Optiver transforms on the existing forward splits."""

import argparse
import json
from pathlib import Path
from typing import TypedDict

import polars as pl

from analysis.feature_eda_deepdive import FOLDS, TEST_DAYS, TIME, TRAIN_DAYS, load_data
from analysis.feature_eda_transforms import (
    FAR_GAP_CAP,
    HISTORICAL_SIZE,
    STOCK_SHRINK_ROWS,
    add_wap_change,
    clock_only,
    current_transforms,
    fit_lookup,
    ratio,
    relative_sizes,
    shrink_stock_lookup,
    training_size_reference,
)

SHRINKAGE = (0, 50, STOCK_SHRINK_ROWS, 500, 1000, None)
MINUTE_WIDTHS = (10, 30, 60, 120)
PHASE_BOUNDARIES = ((300,), (240, 300), (240, 300, 420), (240, 300, 480), (240, 300, 540))
AUCTION_FLOORS = (0, 100_000, 1_000_000, 10_000_000)
LOG_SCALES = (1, 1_000, 100_000, 1_000_000)
GAP_BUCKETS = (3, 5, 10, 20)
FAR_CAPS = (5, 20, 100, FAR_GAP_CAP, None)
REFERENCE_DAYS = (60, 90, TRAIN_DAYS)
BOOK_FLOORS = (0, 5_000, 25_000, 100_000)
WAP_LAGS = (10, 30, 60, 120)
GAPS = ("reference_gap", "near_gap", "bid_gap", "ask_gap")
COMMON_START = max(WAP_LAGS)

type Setting = int | tuple[int, ...] | None


class Score(TypedDict):
    setting: Setting
    loss_sum: float
    common_loss_sum: float
    finite_rows: int | None


class Window(TypedDict):
    start: int
    rows: int
    common_rows: int
    time_loss_sum: float
    sweeps: dict[str, list[Score]]


def score(
    scored: pl.DataFrame,
    setting: Setting,
    *,
    prediction: str = "prediction",
    finite_rows: int | None = None,
) -> Score:
    """Sum losses on the full cohort and on the common WAP-lag clock range."""
    loss = (pl.col("target") - pl.col(prediction)).abs()
    total, common = scored.select(
        loss.sum().alias("total"),
        loss.filter(pl.col(TIME) >= COMMON_START).sum().alias("common"),
    ).row(0)
    return {
        "setting": setting,
        "loss_sum": float(total),
        "common_loss_sum": float(common),
        "finite_rows": finite_rows,
    }


def score_lookup(
    train: pl.DataFrame,
    test: pl.DataFrame,
    feature: str,
    setting: Setting,
    *,
    transform: pl.Expr | None = None,
    bucket_count: int = 5,
) -> Score:
    """Replace one representation or alter its resolution in an otherwise fixed lookup."""
    column = pl.col(feature) if transform is None else transform.alias(feature)
    training = train.select(TIME, "target", column)
    evaluation = test.select(TIME, "target", "time_prediction", column)
    scored = fit_lookup(training, evaluation, feature, bucket_count=bucket_count)
    if scored.height != test.height:
        raise ValueError(f"Evaluation denominator changed for {feature} at {setting}.")
    return score(scored, setting, finite_rows=test.height - evaluation[feature].null_count())


def auction_share(floor: int, *, signed: bool) -> pl.Expr:
    amount = pl.col("imbalance_size")
    base = amount + pl.col("matched_size")
    share = pl.when(base > 0).then(ratio(amount, base + floor))
    return pl.col("imbalance_buy_sell_flag") * share if signed else share


def book_pressure(floor: int) -> pl.Expr:
    bid, ask = pl.col("bid_size"), pl.col("ask_size")
    base = bid + ask
    return pl.when(base > 0).then(ratio(bid - ask, base + floor))


def run_window(labeled: pl.DataFrame, start: int) -> Window:
    train = labeled.filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start - 1))
    held = labeled.filter(pl.col("date_id").is_between(start, start + TEST_DAYS - 1))
    if train["date_id"].n_unique() != TRAIN_DAYS or held["date_id"].n_unique() != TEST_DAYS:
        raise ValueError(f"Missing trading days around {start}.")
    test = clock_only(train, held)
    baseline = score(test, None, prediction="time_prediction")
    stock = fit_lookup(train, test, "stock_id")
    side = pl.col("imbalance_buy_sell_flag")
    amount = pl.col("imbalance_size")

    sweeps = {
        "stock_shrunk": [
            score(shrink_stock_lookup(stock, strength), strength, prediction="shrunk")
            for strength in SHRINKAGE
        ],
        "minute": [
            score_lookup(train, test, "minute", width, transform=pl.col(TIME) // width)
            for width in MINUTE_WIDTHS
        ],
        "auction_phase": [
            score_lookup(
                train,
                test,
                "auction_phase",
                boundaries,
                transform=pl.sum_horizontal(
                    (pl.col(TIME) >= boundary).cast(pl.Int16) for boundary in boundaries
                ),
            )
            for boundaries in PHASE_BOUNDARIES
        ],
        **{
            f"{kind}_auction_share": [
                score_lookup(
                    train,
                    test,
                    f"{kind}_auction_share",
                    floor,
                    transform=auction_share(floor, signed=kind == "signed"),
                )
                for floor in AUCTION_FLOORS
            ]
            for kind in ("unsigned", "signed")
        },
        "signed_log_notional": [
            score_lookup(
                train, test, "signed_log_notional", scale, transform=side * (amount / scale).log1p()
            )
            for scale in LOG_SCALES
        ],
        **{
            gap: [
                score_lookup(train, test, gap, count, bucket_count=count) for count in GAP_BUCKETS
            ]
            for gap in GAPS
        },
        "far_gap_capped": [
            score_lookup(
                train,
                test,
                "far_gap_capped",
                cap,
                transform=pl.col("far_gap") if cap is None else pl.col("far_gap").clip(-cap, cap),
            )
            for cap in FAR_CAPS
        ],
        "book_pressure": [
            score_lookup(train, test, "book_pressure", floor, transform=book_pressure(floor))
            for floor in BOOK_FLOORS
        ],
        "wap_change_30s": [
            score_lookup(train, test, "wap_change_30s", lag, transform=pl.col(f"wap_change_{lag}s"))
            for lag in WAP_LAGS
        ],
    }
    for feature in HISTORICAL_SIZE.values():
        sweeps[feature] = []
    for days in REFERENCE_DAYS:
        reference, fallback = training_size_reference(
            train.filter(pl.col("date_id") >= start - days)
        )
        train_adjusted = relative_sizes(train, reference, fallback)
        test_adjusted = relative_sizes(test, reference, fallback)
        for feature in HISTORICAL_SIZE.values():
            sweeps[feature].append(score_lookup(train_adjusted, test_adjusted, feature, days))

    return {
        "start": start,
        "rows": test.height,
        "common_rows": test.filter(pl.col(TIME) >= COMMON_START).height,
        "time_loss_sum": baseline["loss_sum"],
        "sweeps": sweeps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/feature_eda_transform_ablations.json")
    )
    args = parser.parse_args()
    inputs = current_transforms(load_data(args.data))
    for lag in WAP_LAGS:
        if lag != 30:
            inputs = add_wap_change(inputs, lag)
    labeled = inputs.drop_nulls("target")
    windows = []
    for start in FOLDS:
        windows.append(run_window(labeled, start))
        print(f"Scored ablations for date IDs {start}-{start + TEST_DAYS - 1}.", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"common_wap_start": COMMON_START, "windows": windows}, allow_nan=False, indent=2
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
