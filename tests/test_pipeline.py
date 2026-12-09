"""Guard chronological validation, prediction alignment, and data leakage boundaries."""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from optiver.features import RAW_FEATURES, build_features
from optiver.predict import main as predict_main
from optiver.predict import predict_frame
from optiver.train import main as train_main
from optiver.train import train
from optiver.validation import split_days


@pytest.fixture
def auction() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = 360
    frame = pd.DataFrame({column: rng.uniform(0.9, 1.1, rows) for column in RAW_FEATURES})
    frame["date_id"] = np.repeat(np.arange(6), 60)
    frame["stock_id"] = np.tile(np.arange(3), 120)
    frame["seconds_in_bucket"] = np.tile(np.arange(20) * 10, 18)
    frame["target"] = 10 * (frame["wap"] - 1)
    frame["row_id"] = [f"row-{i}" for i in range(rows)]
    return frame


def test_features_ignore_targets_and_future_rows(auction):
    expected = build_features(auction)
    changed = auction.copy()
    changed["target"] = 99999
    changed["date_id"] = 99999
    changed["time_id"] = 99999
    pd.testing.assert_frame_equal(expected, build_features(changed))
    batch = auction.iloc[[20, 2, 17]]
    pd.testing.assert_frame_equal(expected.loc[batch.index], build_features(batch))


def test_zero_denominators_and_missing_prices(auction):
    auction.loc[0, ["bid_size", "ask_size", "imbalance_size", "matched_size"]] = 0
    auction.loc[0, "far_price"] = np.nan
    features = build_features(auction)
    assert not np.isinf(features.to_numpy()).any()
    assert features.loc[0, ["book_imbalance", "auction_imbalance", "far_price"]].isna().all()
    with pytest.raises(ValueError, match="wap"):
        build_features(auction.drop(columns="wap"))


def test_split_keeps_whole_days_even_when_shuffled(auction):
    shuffled = auction.sample(frac=1, random_state=5)
    training, validation = split_days(shuffled, 2)
    assert set(training["date_id"]) == {0, 1, 2, 3}
    assert set(validation["date_id"]) == {4, 5}
    assert len(training) + len(validation) == len(auction)


@pytest.mark.parametrize("days", [0, 6, -1])
def test_reject_empty_training_or_validation(auction, days):
    with pytest.raises(ValueError, match="validation_days"):
        split_days(auction, days)


def test_reject_missing_dates(auction):
    auction.loc[0, "date_id"] = np.nan
    with pytest.raises(ValueError, match="date_id"):
        split_days(auction)


def test_training_and_prediction_cli(auction, tmp_path, monkeypatch):
    data = tmp_path / "train.csv"
    output = tmp_path / "model"
    auction.loc[0, "target"] = np.nan
    auction.to_csv(data, index=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optiver-train",
            "--data",
            str(data),
            "--output",
            str(output),
            "--validation-days",
            "2",
            "--n-estimators",
            "10",
        ],
    )
    train_main()
    metrics = json.loads((output / "metrics.json").read_text())
    assert metrics["training_date_max"] < metrics["validation_date_min"]
    assert metrics["dropped_target_rows"] == 1
    assert np.isfinite(metrics["holdout_mae"])
    assert len(pd.read_csv(output / "validation_predictions.csv")) == 120
    model = joblib.load(output / "model.joblib")
    predictions_path = tmp_path / "predictions.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "optiver-predict",
            "--model",
            str(output / "model.joblib"),
            "--data",
            str(data),
            "--output",
            str(predictions_path),
        ],
    )
    predict_main()
    predictions = pd.read_csv(predictions_path)
    assert list(predictions.columns) == ["row_id", "target"]
    assert predictions["row_id"].tolist() == auction["row_id"].tolist()
    np.testing.assert_allclose(predictions["target"], predict_frame(model, auction))
    auction.drop(columns="row_id").to_csv(data, index=False)
    with pytest.raises(ValueError, match="row_id"):
        predict_main()


def test_train_requires_labels(auction, tmp_path):
    data = tmp_path / "missing.csv"
    auction.drop(columns="target").to_csv(data, index=False)
    with pytest.raises(ValueError, match="target"):
        train(data, tmp_path / "model", validation_days=2)
