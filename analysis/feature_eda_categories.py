"""Forward refits of the Optiver wide control plus categorical auction states."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import Pool
from numpy.typing import NDArray

from analysis.auction_states import (
    GROUPS,
    PRIMARY,
    SIDE,
    STATES,
    history,
    make_states,
    pair,
    signed,
)
from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS
from analysis.feature_eda_discoveries import RELEASE, ROUNDS, SEED, DailyLoss, Fold, summarize
from analysis.optiver_catboost import WIDE, build_model, fold_path, write_json, write_parquet

DATA = Path("data/processed/optiver-wide")
OUTPUT = Path("artifacts/feature-eda-categories")
VARIANTS = {
    "baseline": (),
    **{name: (name,) for name in STATES},
    **GROUPS,
    "all_primary": PRIMARY,
}
CLOCKS = {
    "side_release": (pl.col(TIME) >= RELEASE).cast(pl.Int16),
    "side_horizon": pl.col("auction_phase").clip(upper_bound=2),
    "side_minute": pl.col("minute"),
}


def read_fold(start: int) -> tuple[pl.DataFrame, int]:
    data = pl.read_parquet(fold_path(DATA, start))
    n = int((data["split"] == "train").sum())
    train, valid = data.head(n), data.slice(n)
    if (
        not train["date_id"].is_between(start - TRAIN_DAYS, start - 1).all()
        or not valid["date_id"].is_between(start, start + TEST_DAYS - 1).all()
        or not (train["split"] == "train").all()
        or not (valid["split"] == "validation").all()
        or valid["date_id"].n_unique() != TEST_DAYS
        or not data["target"].is_finite().all()
    ):
        raise ValueError(f"Unexpected split or labels for {start}.")
    return data, n


def materialize() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for start in FOLDS:
        frame, n = read_fold(start)
        states = make_states(frame, history(DATA, start), n)
        write_parquet(
            OUTPUT / f"states_{start}.parquet", frame.select(*KEYS, "split").hstack(states)
        )
        print(f"States ready for {start}", flush=True)


def read_states(start: int, data: pl.DataFrame) -> pl.DataFrame:
    states = pl.read_parquet(OUTPUT / f"states_{start}.parquet")
    if not states.select(*KEYS, "split").equals(data.select(*KEYS, "split")):
        raise ValueError("Mismatched fold keys. Rebuild states.")
    return states.select(STATES)


def lightgbm(
    frame: pl.DataFrame, n: int, columns: tuple[str, ...], threads: int
) -> NDArray[np.float64]:
    names = (*WIDE, *columns)
    x = frame.select(names).to_numpy().astype(np.float32)
    dataset = lgb.Dataset(
        x[:n],
        label=frame["target"][:n].to_numpy(),
        weight=frame["train_weight"][:n].to_numpy(),
        feature_name=list(names),
        categorical_feature=["stock_id", *columns],
    )
    model = lgb.train(
        {
            "objective": "regression_l1",
            "learning_rate": 0.08,
            "num_leaves": 31,
            "min_data_in_leaf": 100,
            "max_bin": 63,
            "num_threads": threads,
            "deterministic": True,
            "force_col_wise": True,
            "verbosity": -1,
            "seed": SEED,
        },
        dataset,
        num_boost_round=ROUNDS,
    )
    return np.asarray(model.predict(x[n:], num_threads=threads), dtype=np.float64)


def catboost(
    frame: pl.DataFrame, n: int, columns: tuple[str, ...], threads: int, device: str, seed: int
) -> NDArray[np.float64]:
    import pandas as pd

    names = (*WIDE, *columns)
    x = pd.DataFrame(frame.select(names).to_numpy().astype(np.float32), columns=list(names))
    categories = ["stock_id", *columns]
    for name in categories:
        x[name] = frame[name].to_numpy().astype(np.int64)
    train = Pool(
        x.iloc[:n],
        label=frame["target"][:n].to_numpy(),
        cat_features=categories,
        weight=frame["train_weight"][:n].to_numpy(),
        thread_count=threads,
    )
    valid = Pool(x.iloc[n:], cat_features=categories, thread_count=threads)
    model = build_model(device, threads, 2400, 7, verbose=False)
    model.set_params(random_seed=seed)
    model.fit(train, use_best_model=False)
    return np.asarray(model.predict(valid, thread_count=threads), dtype=np.float64)


def evaluate(
    start: int,
    variants: list[str],
    engine: str,
    threads: int,
    device: str,
    folder: Path,
    seed: int = SEED,
) -> Fold:
    data, n = read_fold(start)
    frame = data.hstack(read_states(start, data))
    if any(name in CLOCKS for name in variants):
        frame = frame.with_columns(
            (1 + pair(phase, signed(pl.col(SIDE)))).alias(name) for name, phase in CLOCKS.items()
        )
    valid = data.slice(n)
    days = valid["date_id"].to_numpy() - start
    rows = np.bincount(days).tolist()
    early = valid[TIME].to_numpy() < RELEASE
    y = valid["target"].to_numpy()
    losses: dict[str, DailyLoss] = {}
    control = np.zeros_like(y)
    for name in ["baseline", *variants]:
        columns = (name,) if name in CLOCKS else VARIANTS[name]
        if engine == "catboost":
            pred = catboost(frame, n, columns, threads, device, seed)
        else:
            pred = lightgbm(frame, n, columns, threads)
        if pred.shape != y.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for {name}.")
        error = np.abs(y - pred)
        if name == "baseline":
            control = error
            write_parquet(
                folder / f"baseline_{start}.parquet",
                valid.select(*KEYS, "target").with_columns(pl.Series("prediction", pred)),
            )
        gain = control - error
        losses[name] = {
            "rows": rows,
            "absolute_error": np.bincount(days, weights=error).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        print(f"{start} {name}: MAE {error.mean():.6f}, gain {gain.mean():+.6f}", flush=True)
    return {
        "start": start,
        "training_rows": n,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("build", "lightgbm", "catboost"))
    parser.add_argument("--device", choices=("GPU", "CPU"), default="CPU")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--variants", nargs="+", choices=[*list(VARIANTS)[1:], *CLOCKS])
    parser.add_argument("--run-name")
    parser.add_argument("--cat-seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.stage == "build":
        materialize()
        return
    default = list(VARIANTS)[1:] if args.stage == "lightgbm" else ["auction", "book", "all_primary"]
    variants = args.variants or default
    if args.cat_seed != SEED and args.stage != "catboost":
        parser.error("--cat-seed applies to CatBoost only.")
    default_name = args.stage if args.cat_seed == SEED else f"catboost_{args.cat_seed}"
    if args.variants and args.cat_seed == SEED:
        default_name += "_custom"
    folder = OUTPUT / (args.run_name or default_name)
    folder.mkdir(parents=True, exist_ok=True)
    folds = []
    for start in FOLDS:
        fold = evaluate(
            start, variants, args.stage, args.threads, args.device, folder, args.cat_seed
        )
        folds.append(fold)
        write_json(folder / f"loss_{start}.json", fold)
    write_json(folder / "scores.json", summarize(folds))


if __name__ == "__main__":
    main()
