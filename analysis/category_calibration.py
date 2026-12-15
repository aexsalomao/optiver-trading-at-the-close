"""Can a category correct a numerical model's errors on later days?"""

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.auction_states import STATES, bin_edges, history, interval, make_states
from analysis.category_profiles import ASSETS, probes
from analysis.feature_eda_categories import DATA, OUTPUT, lightgbm, read_fold
from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS
from analysis.feature_eda_discoveries import RELEASE, DailyLoss, Fold, summarize
from analysis.optiver_catboost import WIDE, prepare_fold, write_json

C = pl.col
PRIOR = 5000
STEP = 0.25


def offsets(calibration: pl.DataFrame, validation: pl.DataFrame) -> pl.Series:
    """Shrink deviations from the calibration median. Unseen codes give no adjustment."""
    median = calibration.select(C("residual").median()).item()
    mapping = calibration.group_by("code").agg(
        (STEP * pl.len() / (pl.len() + PRIOR) * (C("residual").median() - median)).alias("delta")
    )
    return validation.join(mapping, on="code", how="left", maintain_order="left")[
        "delta"
    ].fill_null(0)


def calibrate(start: int) -> Fold:
    inner, _ = prepare_fold(DATA / "snapshots.parquet", start - TEST_DAYS, TRAIN_DAYS - TEST_DAYS)
    n = int((inner["split"] == "train").sum())
    pred = lightgbm(inner, n, (), 4)
    outer, train_n = read_fold(start)
    valid = outer.slice(train_n)
    baseline = pl.read_parquet(OUTPUT / "lightgbm" / f"baseline_{start}.parquet")
    if not baseline.select(*KEYS, "target").equals(valid.select(*KEYS, "target")):
        raise ValueError("Numerical model keys differ.")
    calibration = inner.slice(n)
    if calibration["date_id"].n_unique() != TEST_DAYS or not (
        calibration["date_id"].is_between(start - TEST_DAYS, start - 1).all()
    ):
        raise ValueError("Invalid calibration period.")
    # Relearn all partitions once, without using calibration targets for split selection.
    combined = pl.concat([inner, valid])
    states = make_states(combined, history(DATA, start), n)
    residual = calibration["target"] - pl.Series(pred)
    errors = (valid["target"] - baseline["prediction"]).to_numpy()
    early = valid[TIME].to_numpy() < RELEASE
    days = valid["date_id"].to_numpy() - start
    rows = np.bincount(days).tolist()
    control = np.abs(errors)
    losses: dict[str, DailyLoss] = {
        "baseline": {
            "rows": rows,
            "absolute_error": np.bincount(days, weights=control).tolist(),
            "early_gain": 0.0,
            "late_gain": 0.0,
        }
    }
    # A model may simply understate the size of its forecasts. Use forecast
    # deciles alone as a competing partition at the same correction strength.
    predictions = pl.concat([pl.Series(pred), baseline["prediction"]])
    forecast = pl.DataFrame({"forecast": predictions})
    for name in (*WIDE, *STATES, "forecast"):
        if name == "forecast":
            checks = {"q10": (interval(C(name), bin_edges(pl.Series(pred), 10)), [])}
            source = forecast
        elif name in STATES:
            source = states
            checks = {"state": (C(name), [])}
        else:
            source = combined
            checks = probes(name, source[name][:n])
        for kind, (expression, _) in checks.items():
            codes = source.select(expression.cast(pl.Int32).fill_null(-1000).alias("code"))
            codes = codes.tail(len(residual) + len(errors))
            cal = codes.head(len(residual)).with_columns(residual.alias("residual"))
            delta = offsets(cal, codes.tail(len(errors)))
            error = np.abs(errors - delta.to_numpy())
            gain = control - error
            losses[f"{name}/{kind}"] = {
                "rows": rows,
                "absolute_error": np.bincount(days, weights=error).tolist(),
                "early_gain": float(gain[early].sum()),
                "late_gain": float(gain[~early].sum()),
            }
    print(f"Calibrated {len(losses) - 2} partitions and a forecast control for {start}", flush=True)
    return {
        "start": start,
        "training_rows": n,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }


def main() -> None:
    folder = OUTPUT / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    folds = []
    with threadpool_limits(limits=1, user_api="blas"):
        for start in FOLDS:
            fold = calibrate(start)
            write_json(folder / f"loss_{start}.json", fold)
            folds.append(fold)
    scores = summarize(folds)
    paired = summarize(folds, reference="forecast/q10")
    write_json(folder / "scores.json", scores)
    ASSETS.mkdir(parents=True, exist_ok=True)
    table = []
    for name, score in scores.items():
        if name == "baseline":
            continue
        feature, kind = name.split("/")
        table.append(
            {
                "feature": feature,
                "method": kind,
                **dict(zip((f"gain_{s}" for s in FOLDS), score["fold_gains"], strict=True)),
                "gain": score["gain"],
                "lo": score["interval"][0],
                "hi": score["interval"][1],
                "early": score["early_gain"],
                "late": score["late_gain"],
                "vs_forecast": paired[name]["gain"],
                "vs_lo": paired[name]["interval"][0],
                "vs_hi": paired[name]["interval"][1],
            }
        )
    pl.DataFrame(table).write_csv(ASSETS / "calibration.csv", float_precision=8)


if __name__ == "__main__":
    main()
