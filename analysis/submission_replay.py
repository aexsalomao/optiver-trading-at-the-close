"""Audit streaming predictions against the archived batch model and example inputs."""

import argparse
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.neural_extras import ROOT
from analysis.submission_predict import NAMES, Predictor
from analysis.submission_train import BUNDLE, START
from analysis.synthetic_index import RAW


def check_example(path: Path) -> dict[str, float]:
    """Compare a completed private notebook's example output with the local CPU replay."""
    with zipfile.ZipFile(RAW.with_name("optiver-trading-at-the-close.zip")) as example:
        sample = pl.read_csv(example.read("example_test_files/sample_submission.csv"))
    actual = pl.read_csv(path)
    if actual.columns != ["row_id", "target"] or not actual["row_id"].equals(sample["row_id"]):
        raise ValueError("Example row order or submission schema changed")
    p = actual["target"].to_numpy()
    expected = np.concatenate(
        [np.load(BUNDLE.parent / f"pred_{day}.npy") for day in (478, 479, 480)]
    )
    if not np.isfinite(p).all() or p.std() == 0:
        raise ValueError("Example output has missing or constant forecasts")
    error = np.abs(p - expected)
    score = dict(
        rows=len(p),
        mean_absolute_difference=float(error.mean()),
        maximum_difference=float(error.max()),
        correlation=float(np.corrcoef(p, expected)[0, 1]),
    )
    print(score)
    if error.mean() > 0.01 or score["correlation"] < 0.999:
        raise ValueError("Investigate cross-platform discrepancy")
    return score


def audit(days):
    model = Predictor(BUNDLE, RAW)
    example = zipfile.ZipFile(RAW.with_name("optiver-trading-at-the-close.zip"))
    test = pl.read_csv(
        example.read("example_test_files/test.csv"),
        schema_overrides={"near_price": pl.Float64, "far_price": pl.Float64},
    )
    released = pl.read_csv(example.read("example_test_files/revealed_targets.csv"))
    for day in days:
        if day < 478:
            frame = (
                pl.scan_csv(
                    RAW, schema_overrides={"near_price": pl.Float64, "far_price": pl.Float64}
                )
                .filter(pl.col("date_id") == day)
                .select(NAMES)
                .collect()
            )
        else:
            frame = test.filter(pl.col("date_id") == day)
        frame = frame.sort("seconds_in_bucket", "stock_id")
        path = BUNDLE.parent / f"reference_{day}.parquet"
        ref = pl.read_parquet(path) if path.exists() else None
        names = model.norm["names"]
        dt = perf_counter()
        count = {}
        delta = []
        result = []
        for tick in range(55):
            data = frame.slice(tick * 200, 200)
            rev = released.filter(pl.col("time_id") == day * 55 + tick).to_dict(as_series=False)
            pred = model(data.select(NAMES).to_dict(as_series=False), rev)
            if ref is not None:
                x = ref.slice(tick * 200, 200).select(names).to_numpy().astype(np.float32)
                y = np.column_stack([model.fields[k] for k in names]).astype(np.float32)
                mask = ~np.isclose(x, y, atol=1.0e-6, rtol=1.0e-5, equal_nan=True)
                for j in np.where(mask.any(axis=0))[0]:
                    count[names[j]] = count.get(names[j], 0) + int(mask[:, j].sum())
                if tick in (0, 1, 15, 32, 54):
                    print(
                        tick,
                        "different",
                        mask.sum(),
                        [
                            (names[j], x[i, j].item(), y[i, j].item())
                            for j in np.where(mask.any(axis=0))[0][:12]
                            for i in [np.flatnonzero(mask[:, j])[0]]
                        ],
                        flush=True,
                    )
            result.extend(pred)
            delta.extend(model.tree)
        if ref is not None:
            expected = (
                pl.read_parquet(ROOT / f"tree_{START}.parquet")["prediction"]
                .slice((day - START) * 11000, 11000)
                .to_numpy()
            )
            print(
                "tree delta",
                np.mean(abs(delta - expected)),
                np.max(abs(delta - expected)),
                flush=True,
            )
            if count:
                raise ValueError(f"Feature mismatch: {count}")
            np.testing.assert_allclose(delta, expected, atol=1e-8, rtol=1e-8)
        print(day, "elapsed", perf_counter() - dt, "errors", count, flush=True)
        np.save(BUNDLE.parent / f"pred_{day}.npy", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("days", type=int, nargs="*")
    parser.add_argument("--check-example", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.days:
            audit(args.days)
        if args.check_example:
            check_example(args.check_example)
