"""Build the Optiver wide feature dataset and compare weighted CatBoost models."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import polars as pl
from catboost import CatBoostRegressor, Pool
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS, load_data
from analysis.feature_eda_discoveries import (
    BASE,
    RELEASE,
    SEED,
    TRAIN_ROWS,
    DailyLoss,
    Fold,
    apply_profiles,
    previous,
    stock_profiles,
    summarize,
    with_history,
)
from analysis.feature_eda_discovery_ablations import same_quote_growth
from analysis.feature_eda_interactions import (
    ANCHORS,
    CONDITIONAL_INPUTS,
    DISPERSION,
    FACTORS,
    HIST_COMPONENTS,
    REV,
    WAP,
    conditional_features,
    factor_features,
    historical_features,
    snapshot_features,
)
from analysis.feature_eda_transforms import HISTORICAL_SIZE, ratio, training_size_reference
from analysis.target_learning import balanced_weights

COMPACT = (*BASE, *ANCHORS)
FOLD_PROFILE = (*HISTORICAL_SIZE.values(), "typical_wap_noise", "typical_depth")
LOCAL = (
    "forecast_spans_release",
    "forecast_ends_at_cross",
    "spread_bps",
    "spread_log",
    "log_depth",
    "trailing_side",
    "auction_share_revision",
    "auction_share_revision_120s",
    "reference_in_spreads",
    "reference_revision",
    "matched_growth",
    "matched_log_change",
    "matched_depth_1000",
    "near_in_spreads",
    "near_revision",
    "far_near_wedge",
    "far_revision",
    "bid_move",
    "ask_move",
    "bid_move_in_spreads",
    "ask_move_in_spreads",
    "bid_queue_update",
    "ask_queue_update",
    "bid_same_quote_growth",
    "ask_same_quote_growth",
    "bid_same_quote_20s",
    "ask_same_quote_30s",
    "wap_return_10s",
    "wap_return_60s",
    "recent_noise",
    "pressure_agree",
    "pressure_oppose",
    "absorption",
    "unpaired_fall",
    "net_flow",
)
BATCH = (
    *FACTORS,
    "wap_unit_residual",
    "batch_wap_median",
    "batch_revision_median",
    "batch_revision_mad",
    "batch_centered",
    "batch_z",
    "batch_rank",
    "batch_breadth",
    "batch_active",
    *DISPERSION,
    "batch_top5",
    "batch_effective_breadth",
    "revision_breadth_agree",
    "revision_breadth_oppose",
    "revision_dispersion",
    "revision_concentration",
)
FITTED = (
    *HIST_COMPONENTS,
    "historical_robust",
    "batch_historical_z",
    "conditional_center",
    "conditional_scale",
    "conditional_residual",
    "wap_joint_residual",
)
STATIC = tuple(
    dict.fromkeys(
        (*(name for name in COMPACT if name not in HISTORICAL_SIZE.values()), *LOCAL, *BATCH)
    )
)
WIDE = tuple(dict.fromkeys((*COMPACT, *LOCAL, *BATCH, *FOLD_PROFILE, *FITTED)))
SETTINGS = {"compact": COMPACT, "wide": WIDE}
STAGE_COLUMNS = tuple(
    dict.fromkeys((*KEYS, *CONDITIONAL_INPUTS, REV, WAP, *FACTORS, "batch_wap_median"))
)
ITERATIONS = 600
WEIGHT_EXPONENT = 0.25
CHUNK_DAYS = 60
DEPTH = 7
TUNING_DEPTHS = (4, 6, DEPTH)
TUNING_TREES = (32, 64, 96, 160, 256, 384, 600, 900, 1200, 1600, 2000)


class DatasetReport(TypedDict):
    input_sha256: str
    archive_rows: int
    archive_finite_labels: int
    archive_features: tuple[str, ...]
    wide_features: tuple[str, ...]
    compact_features: tuple[str, ...]
    target: str
    weight_exponent: float
    folds: dict[str, dict[str, int | float]]


class Capacity(TypedDict):
    depth: int
    iterations: int
    inner_mae: float


def write_json(path: Path, content: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_parquet(path: Path, frame: pl.DataFrame) -> None:
    temporary = path.with_suffix(".tmp")
    frame.write_parquet(temporary, compression="zstd", compression_level=3, row_group_size=65_536)
    temporary.replace(path)


def finite_floats(frame: pl.DataFrame, columns: tuple[str, ...]) -> pl.DataFrame:
    return frame.with_columns(
        pl.when(pl.col(name).is_finite()).then(pl.col(name)).cast(pl.Float32).alias(name)
        for name in columns
        if frame.schema[name].is_float()
    )


def snapshot_archive(raw: pl.DataFrame) -> pl.DataFrame:
    frame = snapshot_features(raw)
    src = frame.select(
        *KEYS, "signed_auction_share", "bid_price", "ask_price", "bid_size", "ask_size"
    )
    lagged = with_history(
        src,
        lags={
            20: ("bid_price", "bid_size"),
            30: ("ask_price", "ask_size"),
            120: ("signed_auction_share",),
        },
    )
    # Both same-quote features use only their corresponding side.
    extras = lagged.select(
        *KEYS,
        same_quote_growth("bid", 20, 1).alias("bid_same_quote_20s"),
        same_quote_growth("ask", 30, 1).alias("ask_same_quote_30s"),
        (pl.col("signed_auction_share") - previous("signed_auction_share", 120)).alias(
            "auction_share_revision_120s"
        ),
    )
    t = pl.col(TIME)
    result = (
        frame.join(extras, on=KEYS, how="left", validate="1:1", maintain_order="left")
        .with_columns(
            ((t < RELEASE) & (t + 60 > RELEASE)).cast(pl.Int8).alias("forecast_spans_release"),
            (t + 60 == 600).cast(pl.Int8).alias("forecast_ends_at_cross"),
            (10_000 * ratio(pl.col("spread"), pl.col("wap"))).alias("spread_bps"),
            (
                (pl.col("matched_size") / 1000).log1p()
                - ((pl.col("bid_size") + pl.col("ask_size")) / 1000).log1p()
            ).alias("matched_depth_1000"),
        )
        .select("date_id", "target", *STATIC)
        .sort("date_id", TIME, "stock_id")
    )
    return finite_floats(result, STATIC)


def create_archive(raw: pl.DataFrame, path: Path) -> None:
    dates = raw["date_id"].unique().sort().to_list()
    chunks = []
    for index in range(0, len(dates), CHUNK_DAYS):
        days = dates[index : index + CHUNK_DAYS]
        chunk = snapshot_archive(raw.filter(pl.col("date_id").is_between(days[0], days[-1])))
        chunks.append(chunk)
        print(f"Archive days {days[0]}-{days[-1]}: {chunk.height:,} rows.", flush=True)
    write_parquet(path, pl.concat(chunks, rechunk=False))


def fold_path(folder: Path, start: int) -> Path:
    return folder / f"fold_{start}.parquet"


def prepare_fold(
    archive: Path,
    start: int,
    history_days: int = TRAIN_DAYS,
    *,
    all_validation: bool = False,
    train_rows: int | None = TRAIN_ROWS,
) -> tuple[pl.DataFrame, dict[str, int | float]]:
    complete = (
        pl.scan_parquet(archive)
        .filter(pl.col("date_id").is_between(start - history_days, start + TEST_DAYS - 1))
        .collect()
    )
    history = complete.filter(pl.col("date_id") < start)
    labeled = history.filter(pl.col("target").is_not_null()).sort("date_id", TIME, "stock_id")
    sample = (
        labeled
        if train_rows is None
        else labeled.sample(min(train_rows, labeled.height), seed=SEED + start)
    )
    test = complete.filter(pl.col("date_id") >= start)
    if not all_validation:
        test = test.filter(pl.col("target").is_not_null())
    weight = balanced_weights(sample, WEIGHT_EXPONENT)
    weight /= weight.mean()
    eligible = pl.concat(
        (
            sample.with_columns(pl.lit("train").alias("split"), pl.Series("train_weight", weight)),
            test.with_columns(
                pl.lit("validation").alias("split"),
                pl.lit(None, dtype=pl.Float64).alias("train_weight"),
            ),
        )
    )
    # Each transform over a live batch uses the complete set of visible rows.
    # Only the fit against history is restricted to dates preceding this fold.
    prior = history.select(STAGE_COLUMNS)
    context = historical_features(prior, complete.select(STAGE_COLUMNS))
    context = conditional_features(prior, context, start)
    context = factor_features(prior, context)
    dynamic = context.select(*KEYS, *FITTED)
    featured = apply_profiles(
        eligible, training_size_reference(history), stock_profiles(history)
    ).join(dynamic, on=KEYS, how="left", validate="1:1", maintain_order="left")
    output_frame = finite_floats(
        featured.select("date_id", "split", "target", "train_weight", *WIDE), WIDE
    )
    return output_frame, {
        "train_rows": sample.height,
        "validation_rows": test.height,
        "weight_min": float(weight.min()),
        "weight_max": float(weight.max()),
        "weight_effective_fraction": float(1 / np.mean(weight**2)),
    }


def build_dataset(data: Path, folder: Path) -> DatasetReport:
    folder.mkdir(parents=True, exist_ok=True)
    raw = load_data(data)
    archive = folder / "snapshots.parquet"
    archive_rows = raw.height
    archive_finite_labels = raw["target"].len() - raw["target"].null_count()
    with data.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    create_archive(raw, archive)
    del raw
    folds = {}
    for start in FOLDS:
        frame, stats = prepare_fold(archive, start)
        write_parquet(fold_path(folder, start), frame)
        folds[str(start)] = stats
        print(
            f"Fold {start}: {stats['train_rows']:,} train and "
            f"{stats['validation_rows']:,} validation rows.",
            flush=True,
        )
    manifest: DatasetReport = {
        "input_sha256": fingerprint,
        "archive_rows": archive_rows,
        "archive_finite_labels": archive_finite_labels,
        "archive_features": STATIC,
        "wide_features": WIDE,
        "compact_features": COMPACT,
        "target": "target",
        "weight_exponent": WEIGHT_EXPONENT,
        "folds": folds,
    }
    write_json(folder / "manifest.json", manifest)
    return manifest


def cat_pool(
    frame: pl.DataFrame,
    columns: tuple[str, ...],
    threads: int,
    *,
    training: bool,
    categories: tuple[str, ...] = ("stock_id",),
) -> Pool:
    # NumPy conversion keeps the repo's Polars-only dataset dependency.
    # Stock ID stays an integer category in the Pandas frame passed to CatBoost.
    import pandas as pd

    x = pd.DataFrame(frame.select(columns).to_numpy().astype(np.float32), columns=list(columns))
    for name in categories:
        x[name] = frame[name].to_numpy().astype(np.int64)
    return Pool(
        x,
        label=frame["target"].to_numpy() if training else None,
        cat_features=list(categories),
        weight=frame["train_weight"].to_numpy() if training else None,
        thread_count=threads,
    )


def build_model(
    device: str, threads: int, iterations: int, depth: int, *, verbose: int | bool
) -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="MAE",
        iterations=iterations,
        depth=depth,
        learning_rate=0.065,
        l2_leaf_reg=5.0,
        border_count=64,
        one_hot_max_size=256,
        random_seed=SEED,
        nan_mode="Min",
        task_type=device,
        devices="0" if device == "GPU" else None,
        thread_count=threads,
        verbose=verbose,
        allow_writing_files=False,
    )


def choose_capacity(
    archive: Path,
    start: int,
    device: str,
    threads: int,
    maximum: int,
    depths: tuple[int, ...],
) -> tuple[dict[str, Capacity], dict[str, list[Capacity]]]:
    inner_start = start - TEST_DAYS
    inner, _ = prepare_fold(archive, inner_start, TRAIN_DAYS - TEST_DAYS)
    train = inner.filter(pl.col("split") == "train")
    valid = inner.filter(pl.col("split") == "validation")
    y = valid["target"].to_numpy()
    checkpoints = sorted({*(n for n in TUNING_TREES if n < maximum), maximum})
    best = {}
    record = {}
    for setting, columns in SETTINGS.items():
        p_train = cat_pool(train, columns, threads, training=True)
        p_valid = cat_pool(valid, columns, threads, training=False)
        candidates: list[Capacity] = []
        for depth in depths:
            model = build_model(device, threads, maximum, depth, verbose=False)
            model.fit(p_train, use_best_model=False)
            for n in checkpoints:
                pred = np.asarray(model.predict(p_valid, thread_count=threads, ntree_end=n))
                mae = float(np.abs(y - pred).mean())
                candidates.append({"depth": depth, "iterations": n, "inner_mae": mae})
        winner = min(
            candidates, key=lambda row: (row["inner_mae"], row["iterations"], row["depth"])
        )
        best[setting], record[setting] = winner, candidates
        print(
            f"Inner {inner_start}-{start - 1}, {setting}: depth {winner['depth']}, "
            f"{winner['iterations']} trees, {winner['inner_mae']:.6f} bps.",
            flush=True,
        )
    return best, record


def train_fold(
    dataset: Path,
    output: Path,
    start: int,
    device: str,
    threads: int,
    iterations: int,
    capacity: dict[str, Capacity] | None = None,
) -> tuple[Fold, dict[str, dict[str, float]]]:
    data = pl.read_parquet(fold_path(dataset, start))
    train = data.filter(pl.col("split") == "train")
    test = data.filter(pl.col("split") == "validation")
    days = test["date_id"].to_numpy() - start
    rows = np.bincount(days, minlength=TEST_DAYS)
    early = test[TIME].to_numpy() < RELEASE
    y = test["target"].to_numpy()
    losses: dict[str, DailyLoss] = {}
    importance = {}
    predictions = test.select(*KEYS, "target")
    compact_error = np.zeros_like(y)
    for setting, columns in SETTINGS.items():
        depth = capacity[setting]["depth"] if capacity is not None else DEPTH
        trees = capacity[setting]["iterations"] if capacity is not None else iterations
        p_train = cat_pool(train, columns, threads, training=True)
        p_test = cat_pool(test, columns, threads, training=False)
        print(f"CatBoost {setting}, fold {start}, {len(columns)} features.", flush=True)
        model = build_model(device, threads, trees, depth, verbose=max(1, trees // 4))
        model.fit(p_train, use_best_model=False)
        prediction: NDArray[np.float64] = np.asarray(
            model.predict(p_test, thread_count=threads), dtype=np.float64
        )
        if model.tree_count_ != trees or not np.isfinite(prediction).all():
            raise ValueError(f"Incomplete model or predictions for {setting} fold {start}.")
        model.save_model(str(output / f"{setting}_{start}.cbm"))
        predictions = predictions.with_columns(pl.Series(f"prediction_{setting}", prediction))
        importance[setting] = dict(
            zip(
                columns,
                model.get_feature_importance(type="PredictionValuesChange").tolist(),
                strict=True,
            )
        )
        error = np.abs(y - prediction)
        if setting == "compact":
            compact_error = error
        gain = compact_error - error
        losses["baseline" if setting == "compact" else setting] = {
            "rows": rows.tolist(),
            "absolute_error": np.bincount(days, weights=error, minlength=TEST_DAYS).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        print(f"Fold {start} {setting} unweighted MAE: {error.mean():.6f} bps.", flush=True)
        del model, p_train, p_test
    write_parquet(output / f"predictions_{start}.parquet", predictions)
    fold: Fold = {
        "start": start,
        "training_rows": train.height,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }
    return fold, importance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/optiver-wide"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/optiver-catboost"))
    parser.add_argument("--device", choices=("GPU", "CPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--tune", action="store_true", help="Choose capacity on earlier days.")
    parser.add_argument("--tune-depths", type=int, nargs="+", default=TUNING_DEPTHS)
    args = parser.parse_args()
    if min(args.threads, args.iterations, *args.tune_depths) < 1:
        parser.error("threads, iterations and depths must be positive")

    with threadpool_limits(limits=1, user_api="blas"):
        if args.reuse_data:
            manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
            if manifest["wide_features"] != list(WIDE):
                raise ValueError("The saved dataset has a different feature schema.")
        else:
            manifest = build_dataset(args.data, args.dataset)
        if args.build_only:
            return
        args.output.mkdir(parents=True, exist_ok=True)
        folds = []
        importances = []
        tuning = {}
        for start in FOLDS:
            capacity = None
            if args.tune:
                capacity, candidates = choose_capacity(
                    args.dataset / "snapshots.parquet",
                    start,
                    args.device,
                    args.threads,
                    args.iterations,
                    tuple(args.tune_depths),
                )
                tuning[str(start)] = {"selected": capacity, "candidates": candidates}
            fold, importance = train_fold(
                args.dataset,
                args.output,
                start,
                args.device,
                args.threads,
                args.iterations,
                capacity,
            )
            folds.append(fold)
            importances.append(importance)
        ranked = {
            name: sorted(
                (
                    (feature, float(np.mean([fold[name][feature] for fold in importances])))
                    for feature in columns
                ),
                key=lambda item: item[1],
                reverse=True,
            )
            for name, columns in SETTINGS.items()
        }
        write_json(
            args.output / "metrics.json",
            {
                "dataset": manifest,
                "device": args.device,
                "iterations": args.iterations,
                "fixed_depth": DEPTH,
                "tuning": tuning,
                "folds": folds,
                "results": summarize(folds),
                "mean_feature_importance": ranked,
            },
        )


if __name__ == "__main__":
    main()
