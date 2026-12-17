"""Compare live features with the training archive and verify official example output."""

import argparse
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.scale_data import ROOT, positions
from analysis.scale_features import SORT, TIME, inputs
from analysis.scale_predict import Predictor, Prefix
from analysis.scale_train import MODELS, Panel
from analysis.synthetic_index import RAW


def example():
    with zipfile.ZipFile(RAW.with_name("optiver-trading-at-the-close.zip")) as z:
        test = pl.read_csv(
            z.read("example_test_files/test.csv"),
            schema_overrides={"near_price": pl.Float64, "far_price": pl.Float64},
        )
        sample = pl.read_csv(z.read("example_test_files/sample_submission.csv"))
    return test, sample


def audit():
    p = Panel()
    frame = (
        pl.scan_csv(
            RAW,
            schema_overrides={
                "near_price": pl.Float64,
                "far_price": pl.Float64,
                "target": pl.Float64,
            },
        )
        .filter(pl.col("date_id").is_in([0, 330, 420, 480]))
        .collect()
        .sort(SORT)
    )
    prefix = Prefix()
    for day in frame.partition_by("date_id"):
        delta = 0.0
        for snap in day.partition_by(TIME):
            _, f = prefix.append(snap.reverse().drop("target").to_dict(as_series=False))
            ids = positions(f)
            loc = np.searchsorted(p.ids, ids)
            assert inputs(f) == p.cols and np.array_equal(p.ids[loc], ids)
            a = f.select(p.cols).to_numpy().astype(np.float32)
            a[~np.isfinite(a)] = np.nan
            b = p.x[loc]
            mismatch = ~np.isclose(a, b, rtol=1.0e-5, atol=1.0e-6, equal_nan=True)
            if mismatch.any():
                col = np.where(mismatch.any(axis=0))[0]
                raise ValueError(
                    (ids[0], [(p.cols[j], np.nanmax(abs(a[:, j] - b[:, j]))) for j in col])
                )
            delta = max(delta, np.nanmax(abs(a - b)))
        print("passed", day["date_id"][0], len(day), "rows, max abs", delta, flush=True)


def replay():
    predict = Predictor(MODELS)
    test, sample = example()
    assert test["row_id"].equals(sample["row_id"])
    result = []
    for snap in test.partition_by(["date_id", TIME], maintain_order=True):
        result.extend(predict(snap.to_dict(as_series=False)))
    pred = np.array(result)
    assert np.isfinite(pred).all() and pred.std() > 0 and len(pred) == 33000
    print("example", len(pred), pred.std(), flush=True)
    np.save(ROOT / "example.npy", pred)


def compare(file):
    output = pl.read_csv(file)
    _, sample = example()
    assert output.columns == ["row_id", "target"] and output["row_id"].equals(sample["row_id"])
    pred = output["target"].to_numpy()
    ref = np.load(ROOT / "example.npy")
    err = abs(pred - ref)
    corr = np.corrcoef(pred, ref)[0, 1]
    print("rows", len(pred), "difference", err.mean(), "max", err.max(), "correlation", corr)
    assert np.isfinite(pred).all() and err.mean() < 0.01 and corr > 0.999


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--example", action="store_true")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.audit:
            audit()
        if args.example:
            replay()
        if args.compare:
            compare(args.compare)
