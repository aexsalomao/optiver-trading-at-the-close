"""Generate local batch predictions; Kaggle submission uses its streaming API."""

import argparse
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from optiver.features import build_features


def predict_frame(model: lgb.LGBMRegressor, frame: pd.DataFrame) -> np.ndarray:
    features = build_features(frame)
    if list(features.columns) != model.feature_name_:
        raise ValueError("Model feature schema differs from this source version")
    predictions = np.asarray(model.predict(features))
    if len(predictions) != len(frame) or not np.isfinite(predictions).all():
        raise ValueError("Expected one finite prediction for every input row")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/predictions.csv"))
    args = parser.parse_args()
    frame = pd.read_csv(args.data)
    if "row_id" not in frame:
        raise ValueError("Prediction CSV must contain row_id")
    model = joblib.load(args.model)
    result = frame.loc[:, ["row_id"]].copy()
    result["target"] = predict_frame(model, frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
