"""Train a LightGBM baseline and record a chronological holdout MAE."""

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from optiver.features import build_features
from optiver.validation import split_days


def train(
    data_path: Path,
    output_dir: Path,
    validation_days: int = 30,
    n_estimators: int = 500,
    seed: int = 42,
) -> dict:
    frame = pd.read_csv(data_path)
    if "target" not in frame:
        raise ValueError("Training CSV must contain target")
    rows_read = len(frame)
    frame = frame.loc[np.isfinite(frame["target"])].copy()
    training, validation = split_days(frame, validation_days)
    x_train, x_valid = build_features(training), build_features(validation)
    model = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        random_state=seed,
        n_jobs=4,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    model.fit(
        x_train,
        training["target"],
        eval_X=x_valid,
        eval_y=validation["target"],
        eval_metric="mae",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    predictions = np.asarray(model.predict(x_valid))
    metrics = {
        "holdout_mae": float(mean_absolute_error(validation["target"], predictions)),
        "zero_baseline_mae": float(
            mean_absolute_error(validation["target"], np.zeros(len(validation)))
        ),
        "median_baseline_mae": float(
            mean_absolute_error(
                validation["target"],
                np.full(len(validation), training["target"].median()),
            )
        ),
        "training_rows": len(training),
        "validation_rows": len(validation),
        "dropped_target_rows": rows_read - len(frame),
        "training_date_min": int(training["date_id"].min()),
        "training_date_max": int(training["date_id"].max()),
        "validation_date_min": int(validation["date_id"].min()),
        "validation_date_max": int(validation["date_id"].max()),
        "best_iteration": model.best_iteration_,
        "seed": seed,
        "features": list(x_train.columns),
        "model_parameters": model.get_params(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    result = validation.loc[:, ["date_id", "stock_id", "seconds_in_bucket", "target"]].copy()
    result["prediction"] = predictions
    result.to_csv(output_dir / "validation_predictions.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/baseline"))
    parser.add_argument("--validation-days", type=int, default=30)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = train(args.data, args.output, args.validation_days, args.n_estimators, args.seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
