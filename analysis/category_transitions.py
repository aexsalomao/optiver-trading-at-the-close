"""Post-screen check of signed auction transitions on frozen control forecasts."""

import numpy as np
import polars as pl

from analysis.auction_states import SIDE
from analysis.category_profiles import ASSETS
from analysis.feature_eda_categories import OUTPUT, read_fold
from analysis.feature_eda_deepdive import FOLDS, KEYS, TIME
from analysis.feature_eda_discoveries import RELEASE, DailyLoss, Fold, summarize
from analysis.optiver_catboost import write_json

C = pl.col
STEPS = (0.25, 0.5, 1.0)


def events(frame: pl.DataFrame) -> pl.DataFrame:
    side, lag = C(SIDE), C(f"{SIDE}_lag_10s")
    return frame.select(
        flip=pl.when(lag * side < 0).then(side).otherwise(0),
        enter=pl.when(lag == 0).then(side).otherwise(0),
        exit=pl.when(side == 0).then(-lag).otherwise(0).fill_null(0),
        changed=(side - lag).sign().fill_null(0),
    )


def check(engine: str, start: int) -> tuple[Fold, pl.DataFrame]:
    data, n = read_fold(start)
    valid = data.slice(n)
    base = pl.read_parquet(OUTPUT / engine / f"baseline_{start}.parquet")
    if not valid.select(*KEYS, "target").equals(base.select(*KEYS, "target")):
        raise ValueError("Control and event keys differ.")
    residual = (base["target"] - base["prediction"]).to_numpy()
    absolute = np.abs(residual)
    days = valid["date_id"].to_numpy() - start
    rows = np.bincount(days).tolist()
    early = valid[TIME].to_numpy() < RELEASE
    losses: dict[str, DailyLoss] = {
        "baseline": {
            "rows": rows,
            "absolute_error": np.bincount(days, weights=absolute).tolist(),
            "early_gain": 0.0,
            "late_gain": 0.0,
        }
    }
    info = []
    for direction in events(valid):
        step = direction.to_numpy()
        counts = np.bincount(days, weights=step != 0)
        for size in STEPS:
            label = f"{direction.name}_{size}"
            error = np.abs(residual - size * step)
            gain = absolute - error
            losses[label] = {
                "rows": rows,
                "absolute_error": np.bincount(days, weights=error).tolist(),
                "early_gain": float(gain[early].sum()),
                "late_gain": float(gain[~early].sum()),
            }
            info.append(
                {
                    "name": label,
                    "events": int(counts.sum()),
                    "days": int((counts > 0).sum()),
                    "positive_days": int((np.bincount(days, weights=gain) > 0).sum()),
                }
            )
    return {
        "start": start,
        "training_rows": n,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }, pl.DataFrame(info)


def main() -> None:
    records = []
    for engine in ("lightgbm", "catboost"):
        folds, info = zip(*(check(engine, start) for start in FOLDS), strict=True)
        write_json(OUTPUT / f"transitions_{engine}.json", folds)
        totals = pl.concat(info).group_by("name").sum()
        rows = sum(sum(fold["losses"]["baseline"]["rows"]) for fold in folds)
        for name, score in summarize(list(folds)).items():
            if name == "baseline":
                continue
            stats = totals.filter(C("name") == name).row(0, named=True)
            records.append(
                {
                    "model": engine,
                    **stats,
                    **dict(zip((f"gain_{s}" for s in FOLDS), score["fold_gains"], strict=True)),
                    "gain": score["gain"],
                    "lo": score["interval"][0],
                    "hi": score["interval"][1],
                    "early": score["early_gain"],
                    "late": score["late_gain"],
                    "event_gain": score["gain"] * rows / stats["events"],
                }
            )
    ASSETS.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(records).write_csv(ASSETS / "transitions.csv", float_precision=8)


if __name__ == "__main__":
    main()
