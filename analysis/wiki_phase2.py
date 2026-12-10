"""Reproduce the synthetic and optional Optiver Phase 2 wiki cases."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from sklearn.linear_model import LinearRegression, Ridge

from optiver.features import RAW_FEATURES, build_features

AUCTION_KEY = ["stock_id", "date_id", "seconds_in_bucket"]
LAG_SECONDS = 30


def parity_case() -> dict[str, object]:
    """Compare the pair marginals and evaluate two prespecified XOR models."""
    support = np.array(list(product((0, 1), repeat=2)))
    parity = np.column_stack((support, support[:, 0] ^ support[:, 1]))
    pair_counts = {}
    for left, right in combinations(range(3), 2):
        counts = np.bincount(2 * parity[:, left] + parity[:, right], minlength=4)
        np.testing.assert_array_equal(counts, np.ones(4, dtype=int))
        pair_counts[f"{'ABC'[left]}{'ABC'[right]}"] = counts.tolist()

    train = np.tile(support, (16, 1))
    test = np.random.default_rng(2026).integers(0, 2, size=(4096, 2))
    train_target = train[:, 0] ^ train[:, 1]
    test_target = test[:, 0] ^ test[:, 1]
    main_effects = LinearRegression().fit(train, train_target)
    interaction = LinearRegression().fit(np.column_stack((train, train.prod(axis=1))), train_target)
    main_loss = float(np.mean((test_target - main_effects.predict(test)) ** 2))
    interaction_prediction = interaction.predict(np.column_stack((test, test.prod(axis=1))))
    interaction_loss = float(np.mean((test_target - interaction_prediction) ** 2))
    np.testing.assert_allclose([main_loss, interaction_loss], [0.25, 0], atol=1e-12)
    return {
        "pair_counts_00_01_10_11": pair_counts,
        "test_rows": len(test),
        "main_effects_brier": main_loss,
        "interaction_brier": interaction_loss,
    }


def low_variance_case() -> dict[str, object]:
    """Compare PCA truncation, full ridge and a known signal contrast."""
    epsilon = 0.01
    penalty = 0.001
    train_u, train_v = np.tile(list(product((-1, 1), repeat=2)), (32, 1)).T
    test_u, test_v = np.random.default_rng(2027).choice((-1, 1), size=(2, 4096))
    train = np.column_stack((train_u + epsilon * train_v, train_u - epsilon * train_v))
    test = np.column_stack((test_u + epsilon * test_v, test_u - epsilon * test_v))

    _, singular_values, directions = np.linalg.svd(train, full_matrices=False)
    top = directions[:1].T
    top_pca = LinearRegression().fit(train @ top, train_v)
    ridge = Ridge(alpha=len(train) * penalty).fit(train, train_v)
    contrast_train = ((train[:, 0] - train[:, 1]) / (2 * epsilon)).reshape(-1, 1)
    contrast_test = ((test[:, 0] - test[:, 1]) / (2 * epsilon)).reshape(-1, 1)
    contrast = LinearRegression().fit(contrast_train, train_v)
    predictions = {
        "top_pca": top_pca.predict(test @ top),
        "ridge": ridge.predict(test),
        "contrast": contrast.predict(contrast_test),
    }
    rmse = {
        name: float(np.sqrt(np.mean((test_v - prediction) ** 2)))
        for name, prediction in predictions.items()
    }
    shrinkage = 2 * epsilon**2 / (2 * epsilon**2 + penalty)
    np.testing.assert_allclose(list(rmse.values()), [1, 1 - shrinkage, 0], atol=1e-12)

    single = train_u.reshape(-1, 1)
    duplicate = np.column_stack((train_u, train_u))
    alpha = len(train_u) * 0.1
    single_slope = float(Ridge(alpha=alpha).fit(single, train_u).coef_.sum())
    duplicate_slope = float(Ridge(alpha=alpha).fit(duplicate, train_u).coef_.sum())
    np.testing.assert_allclose([single_slope, duplicate_slope], [1 / 1.1, 1 / 1.05])
    return {
        "test_rows": len(test),
        "condition_number": float(singular_values[0] / singular_values[1]),
        "first_component_variance_fraction": float(
            singular_values[0] ** 2 / np.sum(singular_values**2)
        ),
        "test_rmse": rmse,
        "ridge_slope_single": single_slope,
        "ridge_slope_duplicate": duplicate_slope,
    }


def finite(column: str) -> pl.Expr:
    """Distinguish usable values from both nulls and floating-point exceptions."""
    return pl.col(column).is_finite().fill_null(False)


def auction_with_lag(frame: pl.DataFrame) -> pl.DataFrame:
    """Join the exact same-session 30-second history and enforce its keys."""
    if frame.select(AUCTION_KEY).is_duplicated().any():
        raise ValueError("Auction rows must be unique by stock, day and auction second.")
    history = frame.select(
        *AUCTION_KEY[:2],
        (pl.col("seconds_in_bucket") + LAG_SECONDS).alias("seconds_in_bucket"),
        pl.when(finite("wap")).then(pl.col("wap")).alias("wap_lag_30s"),
        pl.lit(True).alias("lag_timestamp_matched"),
    )
    joined = frame.join(history, on=AUCTION_KEY, how="left", maintain_order="left")
    if joined.height != frame.height:
        raise ValueError("The lag join changed the number of rows.")
    return joined.with_columns(
        pl.col("lag_timestamp_matched").fill_null(False),
        finite("wap_lag_30s").cast(pl.UInt8).alias("lag_available"),
    )


def auction_experiment(data: Path) -> dict[str, object]:
    """Profile the archive and run a fixed-budget forward development comparison."""
    schema: pl.Schema = pl.Schema([(name, pl.Float64) for name in (*RAW_FEATURES, "target")])
    for name in AUCTION_KEY:
        schema[name] = pl.Int64
    source = pl.scan_csv(data, schema_overrides=dict(schema))
    phase_coverage = (
        source.group_by((pl.col("seconds_in_bucket") >= 300).alias("at_or_after_300"))
        .agg(
            pl.len().alias("rows"),
            finite("near_price").sum().alias("near_available"),
            finite("far_price").sum().alias("far_available"),
            (finite("near_price") & finite("far_price")).sum().alias("both_available"),
        )
        .sort("at_or_after_300")
        .collect()
        .to_dicts()
    )
    archive_lags = auction_with_lag(source.select(*AUCTION_KEY, "wap").collect())
    lag_counts = archive_lags.select(
        (~pl.col("lag_timestamp_matched")).sum().alias("no_source_timestamp"),
        (pl.col("lag_timestamp_matched") & ~finite("wap_lag_30s"))
        .sum()
        .alias("source_wap_missing"),
        pl.col("lag_available").sum().alias("finite_lag"),
    ).to_dicts()[0]
    del archive_lags

    panel = (
        source.filter(pl.col("date_id").is_between(360, 449))
        .select("date_id", *RAW_FEATURES, "target")
        .collect()
        .sort(AUCTION_KEY)
    )
    if panel["date_id"].unique().sort().to_list() != list(range(360, 450)):
        raise ValueError("The development fixture needs all date IDs 360 through 449.")
    panel = auction_with_lag(panel).filter(finite("target"))
    baseline = build_features(
        pd.DataFrame(panel.select(RAW_FEATURES).to_numpy(), columns=list(RAW_FEATURES))
    )
    with_mask = baseline.assign(lag_available=panel["lag_available"].to_numpy())
    with_value = with_mask.assign(wap_lag_30s=panel["wap_lag_30s"].to_numpy())
    variants = {"current_row": baseline, "mask_only": with_mask, "lag_and_mask": with_value}

    days = panel["date_id"].to_numpy()
    target = panel["target"].to_numpy()
    seconds = panel["seconds_in_bucket"].to_numpy()
    folds = []
    for start in (420, 430, 440):
        train = (days >= start - 60) & (days < start)
        evaluation = (days >= start) & (days < start + 10)
        losses = {}
        for name, features in variants.items():
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=80,
                learning_rate=0.05,
                num_leaves=31,
                random_state=42,
                n_jobs=4,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(features.loc[train], target[train])
            losses[name] = np.abs(target[evaluation] - model.predict(features.loc[evaluation]))
        slices = {
            "all": np.ones(evaluation.sum(), dtype=bool),
            "before_300": seconds[evaluation] < 300,
            "at_or_after_300": seconds[evaluation] >= 300,
        }
        folds.append(
            {
                "train_date_ids": [start - 60, start - 1],
                "evaluation_date_ids": [start, start + 9],
                "training_rows": int(train.sum()),
                "slices": {
                    name: {
                        "rows": int(mask.sum()),
                        "mae": {model: float(loss[mask].mean()) for model, loss in losses.items()},
                    }
                    for name, mask in slices.items()
                },
            }
        )
    return {"phase_coverage": phase_coverage, "lag_counts": lag_counts, "folds": folds}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local official train.csv for the Optiver case")
    args = parser.parse_args()
    results: dict[str, object] = {"parity": parity_case(), "low_variance": low_variance_case()}
    if args.data is not None:
        results["optiver"] = auction_experiment(args.data)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
