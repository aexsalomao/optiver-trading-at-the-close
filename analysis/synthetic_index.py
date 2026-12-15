"""Recover Optiver index weights on earlier days and build live market features."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import FOLDS, KEYS, SNAPSHOT, TEST_DAYS, TIME, TRAIN_DAYS
from analysis.feature_eda_interactions import MIN_BATCH, REV
from analysis.optiver_catboost import (
    WIDE,
    build_model,
    cat_pool,
    fold_path,
    prepare_fold,
    write_json,
    write_parquet,
)

DATA = Path("data/processed/optiver-wide")
OUT = Path("artifacts/synthetic-index")
ASSETS = Path("docs/wiki/assets/synthetic-index")
RAW = Path("data/raw/train.csv")
N_STOCKS = 200
SIGNALS = ("trailing_60", "reference_gap", "book_pressure", REV)
MODES = ("baseline", "weight_only", "equal", "index")
C = pl.col


@dataclass(frozen=True)
class Fit:
    weights: pl.DataFrame
    intercept: float
    condition: float
    n: int
    days: int
    r_squared: float


def observed_returns(raw: pl.DataFrame) -> pl.DataFrame:
    """Historical audit only. Align exactly +60 seconds within the same stock-day."""
    if raw.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate stock, day and second.")
    future = raw.select("stock_id", "date_id", (C(TIME) - 60).alias(TIME), C("wap").alias("end"))
    return (
        raw.join(future, on=KEYS, how="inner", validate="1:1")
        .with_columns((10000 * (C("end") / C("wap") - 1)).alias("r"))
        .with_columns((C("r") - C("target")).alias("implied"))
        .filter(C("implied").is_finite(), C("r").is_finite())
        .select(*KEYS, "r", "implied")
    )


def full_panel(rows: pl.DataFrame, size: int = N_STOCKS) -> pl.DataFrame:
    if rows.filter(~C("stock_id").is_between(0, size - 1)).height:
        raise ValueError("Stock ID outside expected universe.")
    return rows.filter(pl.len().over(SNAPSHOT) == size).sort(*SNAPSHOT, "stock_id")


def fit_index(panel: pl.DataFrame, start: int, size: int = N_STOCKS) -> Fit:
    """Estimate from complete snapshots strictly preceding the validation start."""
    train = panel.filter(C("date_id").is_between(start - TRAIN_DAYS, start - 1)).sort(
        *SNAPSHOT, "stock_id"
    )
    if train.height <= size * size or (train.height % size):
        raise ValueError("Too few complete snapshots for OLS.")
    if (
        not np.array_equal(
            train["stock_id"].to_numpy().reshape(-1, size),
            np.tile(np.arange(size), (train.height // size, 1)),
        )
        or (train.group_by(SNAPSHOT).len()["len"] != size).any()
    ):
        raise ValueError("Missing or repeated stock in the return matrix.")
    x = train["r"].to_numpy().reshape(-1, size)
    y = train["implied"].to_numpy().reshape(-1, size).mean(axis=1)
    centered = x - x.mean(axis=0)
    beta, _, rank, singular = np.linalg.lstsq(centered, y - y.mean(), rcond=None)
    if rank != size or np.var(y) == 0:
        raise ValueError("Weights cannot be identified on this panel.")
    intercept = float(y.mean() - x.mean(axis=0) @ beta)
    rounded = np.round(beta, 3)
    if np.any(rounded < 0) or not np.isclose(rounded.sum(), 1, atol=1e-10, rtol=0):
        raise ValueError(
            "Rounded weights no longer define the expected index. Reassess the regime."
        )
    weights = pl.DataFrame({"stock_id": np.arange(size), "ols": beta, "index_weight": rounded})
    return Fit(
        weights,
        intercept,
        float(singular[0] / singular[-1]),
        len(y),
        train["date_id"].n_unique(),
        float(1 - np.mean((y - intercept - x @ beta) ** 2) / np.var(y)),
    )


def signal_columns(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{kind}_{name}" for name in SIGNALS for kind in ("mean", "rel"))


def market_features(
    frame: pl.DataFrame, weights: pl.DataFrame, minimum: int = MIN_BATCH
) -> pl.DataFrame:
    """Require the complete live batch before sampling or restricting to scored labels."""
    here = (
        frame.select(*KEYS, "wap_return_60s", *SIGNALS[1:])
        .join(
            weights.select("stock_id", "index_weight"),
            on="stock_id",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(
            (10000 * ((C("wap_return_60s").cast(pl.Float64) / 10000).exp() - 1)).alias(
                "trailing_60"
            )
        )
    )
    if here["index_weight"].null_count() or here.select(KEYS).is_duplicated().any():
        raise ValueError("Unmapped or duplicate live stock. Check index membership.")
    means = []
    relative = []
    for name in SIGNALS:
        x = C(name).cast(pl.Float64)
        w = C("index_weight")
        finite = x.is_finite()
        mass = pl.when(finite).then(w).sum()
        valid = finite.sum() >= minimum
        means.extend(
            [
                pl.when(valid).then(x.filter(finite).mean()).alias(f"equal_mean_{name}"),
                pl.when(valid & (mass > 0))
                .then((x * w).filter(finite).sum() / mass)
                .alias(f"index_mean_{name}"),
            ]
        )
        relative.extend(
            pl.when(finite).then(x - C(f"{prefix}_mean_{name}")).alias(f"{prefix}_rel_{name}")
            for prefix in ("equal", "index")
        )
    features = signal_columns("equal") + signal_columns("index")
    context = here.group_by(SNAPSHOT).agg(*means)
    return (
        here.join(context, on=SNAPSHOT, how="left", validate="m:1", maintain_order="left")
        .with_columns(*relative)
        .select(*KEYS, "index_weight", pl.col(*features).cast(pl.Float32))
    )


def read_raw() -> pl.DataFrame:
    return (
        pl.scan_csv(RAW, schema_overrides={"wap": pl.Float64, "target": pl.Float64})
        .filter(C("date_id") < FOLDS[-1] + TEST_DAYS)
        .select(*KEYS, "wap", "target")
        .collect()
    )


def build() -> None:
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    with RAW.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != manifest["input_sha256"]:
            raise ValueError("Raw CSV differs from wide archive.")
    if manifest["wide_features"] != list(WIDE):
        raise ValueError("Wide feature schema changed.")
    panel = full_panel(observed_returns(read_raw()))
    archive = DATA / "snapshots.parquet"
    for start in FOLDS:
        fit = fit_index(panel, start)
        write_parquet(OUT / f"weights_{start}.parquet", fit.weights)
        frame, _ = prepare_fold(archive, start, all_validation=True)
        saved = pl.read_parquet(fold_path(DATA, start))
        if (
            not frame.filter(C("target").is_not_null())
            .select(*KEYS, "target", "split", "train_weight")
            .equals(saved.select(*KEYS, "target", "split", "train_weight"))
        ):
            raise ValueError("Sample, weights or validation labels changed.")
        visible = (
            pl.scan_parquet(archive)
            .filter(C("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1))
            .select(*KEYS, "wap_return_60s", *SIGNALS[1:])
            .collect()
        )
        features = market_features(visible, fit.weights)
        augmented = frame.join(features, on=KEYS, how="left", validate="1:1", maintain_order="left")
        if augmented["index_weight"].null_count():
            raise ValueError("Missing live context.")
        write_parquet(fold_path(OUT, start), augmented)
        print(
            f"{start}: {fit.n} earlier baskets, {fit.days} days, {augmented.height} rows.",
            flush=True,
        )


def forecast(start: int, device: str, threads: int) -> None:
    frame = pl.read_parquet(fold_path(OUT, start))
    train = frame.filter(C("split") == "train")
    valid = frame.filter(C("split") == "validation")
    if (valid.group_by(SNAPSHOT).len()["len"] != N_STOCKS).any():
        raise ValueError("Forecast centering expects the full set of index constituents.")
    predictions = valid.select(*KEYS, "index_weight", "target")
    for mode in MODES:
        extra = (
            signal_columns(mode)
            if mode in ("index", "equal")
            else (("index_weight",) if mode == "weight_only" else ())
        )
        columns = (*WIDE, *extra)
        model = build_model(device, threads, 2400, 7, verbose=False)
        model.fit(cat_pool(train, columns, threads, training=True), use_best_model=False)
        x = cat_pool(valid, columns, threads, training=False)
        pred: NDArray[np.float64] = np.asarray(model.predict(x, thread_count=threads))
        if not np.isfinite(pred).all() or model.tree_count_ != 2400:
            raise ValueError("Invalid forecast.")
        predictions = predictions.with_columns(pl.Series(mode, pred))
        write_parquet(OUT / f"predictions_{start}.parquet", predictions)
        mae = predictions.select((C("target") - C(mode)).abs().mean()).item()
        print(f"{start} {mode}: {mae:.7f} bps", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("GPU", "CPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        if not args.reuse_data:
            build()
        if not args.build_only:
            for start in FOLDS:
                forecast(start, args.device, args.threads)
            write_json(
                OUT / "training.json",
                {
                    "device": args.device,
                    "threads": args.threads,
                    "iterations": 2400,
                    "depth": 7,
                    "modes": MODES,
                },
            )


if __name__ == "__main__":
    main()
