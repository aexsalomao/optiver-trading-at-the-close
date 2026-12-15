"""Chronological warm-up predictions for target-informed feature studies."""

import argparse

import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_history import PUBLIC as INDEX_PUBLIC
from analysis.index_history import STORE, predict
from analysis.optiver_catboost import prepare_fold, write_parquet
from analysis.synthetic_index import DATA, KEYS, TEST_DAYS, TRAIN_DAYS

ROOT = STORE.parent.parent / "target-features"
PUBLIC = INDEX_PUBLIC.parents[1] / "target/features"
C = pl.col


def forecasts(start: int) -> pl.DataFrame:
    path = (ROOT if start < 210 else STORE) / f"oof_{start}.parquet"
    return pl.read_parquet(path, columns=[*KEYS, "target", "baseline"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["GPU", "CPU"], default="CPU")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for start in range(90, 210, TEST_DAYS):
            path = ROOT / f"oof_{start}.parquet"
            if args.resume and path.exists():
                continue
            frame, _ = prepare_fold(
                DATA / "snapshots.parquet", start, min(TRAIN_DAYS, start), all_validation=True
            )
            train = frame.filter(C("split") == "train")
            test = frame.filter(C("split") == "validation")
            if train.filter(C("date_id") >= start).height or test["date_id"].min() != start:
                raise ValueError("Noncausal warm-up split.")
            p = predict(train, test, 2400, args.device)
            write_parquet(path, test.select(*KEYS, "target").with_columns(baseline=p))
            print(f"Warm-up {start} done", flush=True)


if __name__ == "__main__":
    main()
