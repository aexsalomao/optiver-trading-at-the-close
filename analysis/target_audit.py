"""Check example releases and perturb held-out outcomes and future market inputs."""

from zipfile import ZipFile

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_grid import HISTORY, TICKS, ret
from analysis.target_features import Panel, live, profiles
from analysis.target_history import ROOT
from analysis.target_supervision import learned, networks


def release_check() -> None:
    with ZipFile("data/raw/optiver-trading-at-the-close.zip") as z:
        example = pl.read_csv(z.read("example_test_files/revealed_targets.csv"))
        clock = (
            pl.read_csv(z.read("example_test_files/test.csv"))
            .select("date_id", "time_id", pl.col("seconds_in_bucket").alias("now"))
            .unique()
        )
    valid = example.filter(pl.col("revealed_target").is_finite()).join(
        clock, on=["date_id", "time_id"], how="left", validate="m:1"
    )
    if (
        valid.height != 33000
        or valid["now"].null_count()
        or (valid["now"] != 0).any()
        or not (valid["date_id"] - valid["revealed_date_id"] == 1).all()
        or valid.n_unique(["stock_id", "revealed_date_id", "seconds_in_bucket"]) != 33000
    ):
        raise ValueError("Unexpected label release schedule")
    print("Example release audit passed", flush=True)


def check(start: int, future: bool) -> None:
    src = pl.read_parquet(ROOT / f"features_{start}.parquet")
    a = Panel(start)
    if not src.select(a.keys.columns).equals(a.keys):
        raise ValueError("Audit keys changed")
    if future:
        for name in ("q", "u", "g", "wap", "spread", "depth", "flow", "p"):
            getattr(a, name)[HISTORY + 31 :] = 42
        a.r = ret(a.wap)
    else:
        a.y[HISTORY:] = 10000
    profiles(a)
    error = live(a)
    networks(a, error)
    learned(a)
    updates = set()
    for name, x in a.cols.items():
        limit = 31 * 200 if future else TICKS * 200
        if not np.allclose(
            x[:limit].to_numpy(), src[name][:limit].to_numpy(), equal_nan=True, atol=1e-6
        ):
            raise ValueError(f"Lookahead in {name}")
        if not future and not np.allclose(
            x.to_numpy(), src[name].to_numpy(), equal_nan=True, atol=1e-6
        ):
            updates.add(name[:3])
    if not future and updates != {"f03", "f25"}:
        raise ValueError(f"Unexpected daily updates {updates}")
    print(
        "Future inputs" if future else "Future labels", len(a.cols), "features passed", flush=True
    )


if __name__ == "__main__":
    release_check()
    with threadpool_limits(limits=1, user_api="blas"):
        check(330, False)
        check(330, True)
