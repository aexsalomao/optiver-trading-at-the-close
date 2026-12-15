"""Audit benchmark recovery separately from forward Optiver prediction gains."""

import argparse

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import FOLDS, KEYS, SNAPSHOT, TEST_DAYS, TIME
from analysis.feature_eda_discoveries import RELEASE, DailyLoss, Fold, summarize
from analysis.optiver_catboost import write_json
from analysis.synthetic_index import (
    ASSETS,
    MODES,
    N_STOCKS,
    OUT,
    SIGNALS,
    fit_index,
    full_panel,
    observed_returns,
    read_raw,
)

C = pl.col
W = C("index_weight")
# Pims, Kaggle discussion 442851. Transcribed in thousandths for comparison only.
# This module runs after all training. The feature builder never imports this vector.
POSTED = """
4 1 2 6 4 4 2 6 6 2 2 8
6 2 8 6 2 6 4 2 4 1 6 4
2 2 4 2 4 4 1 1 2 2 6 4
4 4 6 2 2 40 2 2 4 40 2 1
6 4 4 6 1 4 4 2 6 4 6 4
6 4 2 1 2 4 2 8 4 4 2 4
6 2 4 4 2 4 4 4 1 2 2 8
20 4 6 2 20 2 2 6 4 2 1 20
6 1 2 4 1 2 6 6 4 6 1 2
4 6 6 1 40 6 2 4 2 2 6 2
2 4 6 6 2 2 8 6 4 2 6 2
4 6 2 4 1 4 2 4 8 6 8 2
4 2 1 4 4 4 6 8 4 1 1 2
6 4 1 2 6 4 6 8 2 2 4 2
40 2 2 4 2 2 6 20 4 2 6 20
1 2 6 4 6 4 4 4 4 2 4 40
2 8 2 4 1 4 6 4
"""


def baskets(rows: pl.DataFrame, weights: pl.DataFrame) -> pl.DataFrame:
    implied = C("implied")
    r = C("r")
    return (
        rows.join(weights, on="stock_id", how="left", validate="m:1")
        .group_by(SNAPSHOT)
        .agg(
            pl.len().alias("names"),
            W.sum().alias("mass"),
            implied.mean().alias("benchmark"),
            implied.std().alias("within_sd"),
            (W * r).sum().alias("rounded"),
            (C("ols") * r).sum().alias("fitted"),
            r.mean().alias("uniform"),
            ((r - implied) * W).sum().alias("weighted_target"),
        )
        .with_columns((C("rounded") / C("mass")).alias("renormalized"))
    )


def reconstruction(table: pl.DataFrame) -> dict[str, float | int]:
    truth = table["benchmark"].to_numpy()
    result: dict[str, float | int] = {"baskets": table.height, "days": table["date_id"].n_unique()}
    for name in ("rounded", "fitted", "uniform", "renormalized"):
        error = table[name].to_numpy() - truth
        result[f"{name}_r2"] = float(1 - np.mean(error**2) / np.var(truth))
        result[f"{name}_mae"] = float(np.abs(error).mean())
    result["mean_cross_stock_sd"] = table.select(C("within_sd").mean()).item()
    return result


def check_features(raw: pl.DataFrame) -> None:
    """Check the observable lag against earlier labels only after feature construction."""
    prior = raw.select(
        "date_id", "stock_id", (C(TIME) + 60).alias(TIME), C("target").alias("previous_target")
    )
    lag = []
    profiles = []
    for start in FOLDS:
        data = pl.read_parquet(
            OUT / f"fold_{start}.parquet",
            columns=[
                *KEYS,
                "split",
                "target",
                "equal_rel_trailing_60",
                *(f"index_rel_{key}" for key in SIGNALS),
            ],
        )
        train = data.filter(C("split") == "train")
        valid = data.filter(C("split") == "validation")
        matched = valid.join(prior, on=KEYS, how="inner", validate="1:1").filter(
            C("previous_target").is_finite(), C("index_rel_trailing_60").is_finite()
        )
        for method in ("equal", "index"):
            error = (C(f"{method}_rel_trailing_60") - C("previous_target")).abs()
            lag.append(
                matched.select(
                    pl.lit(start).alias("start"),
                    pl.lit(method).alias("method"),
                    pl.len().alias("rows"),
                    error.mean().alias("mae"),
                    error.quantile(0.95).alias("p95"),
                )
            )
        for key in SIGNALS:
            name = f"index_rel_{key}"
            lower, upper = train.select(
                C(name).quantile(0.2).alias("q20"), C(name).quantile(0.8).alias("q80")
            ).row(0)
            x, y = C(name), C("target")
            profiles.append(
                valid.filter(x.is_finite(), y.is_finite()).select(
                    pl.lit(start).alias("start"),
                    pl.lit(key).alias("signal"),
                    pl.len().alias("rows"),
                    pl.lit(lower).alias("q20"),
                    pl.lit(upper).alias("q80"),
                    (x <= lower).sum().alias("low_n"),
                    (x > upper).sum().alias("high_n"),
                    y.filter(x <= lower).median().alias("low_median"),
                    y.filter(x > upper).median().alias("high_median"),
                    pl.corr(x, y, method="spearman").alias("rho"),
                )
            )
    pl.concat(lag).write_csv(ASSETS / "lag.csv", float_precision=9)
    pl.concat(profiles).write_csv(ASSETS / "signals.csv", float_precision=9)


def audit_slices(panel: pl.DataFrame, complete: pl.DataFrame, closure: pl.DataFrame) -> None:
    """Expose discrepancies that could cancel in the cross-stock average."""
    errors = panel.join(
        complete.select(*SNAPSHOT, "rounded", "benchmark"),
        on=SNAPSHOT,
        how="inner",
        validate="m:1",
    )
    diff = C("implied") - C("rounded")
    errors.group_by("stock_id").agg(
        pl.len().alias("baskets"),
        diff.mean().alias("bias"),
        diff.abs().mean().alias("mae"),
        diff.abs().quantile(0.95).alias("p95"),
        (C("implied") - C("benchmark")).abs().mean().alias("mean_abs_deviation"),
    ).sort("stock_id").write_csv(ASSETS / "by-stock.csv", float_precision=9)
    for key in ("date_id", TIME):
        labels = closure.group_by(key).agg(
            pl.len().alias("label_batches"),
            C("closure").mean().alias("neutrality_mae"),
            C("closure").max().alias("neutrality_max"),
        )
        history = complete.group_by(key).agg(
            pl.len().alias("return_batches"),
            (C("rounded") - C("benchmark")).abs().mean().alias("recovery_mae"),
            C("within_sd").mean().alias("mean_cross_stock_sd"),
        )
        axis = (
            pl.DataFrame({key: [day for start in FOLDS for day in range(start, start + TEST_DAYS)]})
            if key == "date_id"
            else pl.DataFrame({key: range(0, 550, 10)})
        )
        (
            axis.join(labels, on=key, how="left")
            .join(history, on=key, how="left")
            .with_columns(C("label_batches", "return_batches").fill_null(0))
            .sort(key)
            .write_csv(ASSETS / f"by-{key}.csv", float_precision=9)
        )


def audit() -> None:
    raw = read_raw()
    check_features(raw)
    paired = observed_returns(raw)
    panel = full_panel(paired)
    posted = np.fromstring(POSTED, sep=" ") / 1000
    weights = pl.DataFrame({"stock_id": np.arange(N_STOCKS), "posted": posted})
    windows = []
    holdout = []
    label_checks = []
    for start in FOLDS:
        fit = fit_index(panel, start)
        if not fit.weights.equals(pl.read_parquet(OUT / f"weights_{start}.parquet")):
            # Allow numerical noise in the unrounded least-squares coefficients.
            saved = pl.read_parquet(OUT / f"weights_{start}.parquet").sort("stock_id")
            np.testing.assert_allclose(fit.weights["ols"], saved["ols"], atol=1e-11, rtol=0)
            assert saved.select("stock_id", "index_weight").equals(
                fit.weights.select("stock_id", "index_weight")
            )
        beta = fit.weights["ols"].to_numpy()
        weights = weights.with_columns(
            pl.Series(f"ols_{start}", beta),
            pl.Series(f"weight_{start}", fit.weights["index_weight"]),
        )
        period = C("date_id").is_between(start, start + TEST_DAYS - 1)
        test = baskets(panel.filter(period), fit.weights).with_columns(
            (C("fitted") + fit.intercept).alias("fitted")
        )
        holdout.append(test)
        windows.append(
            {
                "start": start,
                "train_days": fit.days,
                "train_baskets": fit.n,
                "condition": fit.condition,
                "intercept": fit.intercept,
                "fit_r2": fit.r_squared,
                "max_abs_weight_difference": float(np.max(np.abs(beta - posted))),
                "matched_after_rounding": int((np.round(beta, 3) == posted).sum()),
                **reconstruction(test),
            }
        )
        # All 55 labels per day can be checked even where future WAP is unavailable.
        label_checks.append(
            raw.filter(period, C("target").is_finite())
            .join(fit.weights, on="stock_id")
            .group_by(SNAPSHOT)
            .agg(pl.len().alias("names"), (W * C("target")).sum().abs().alias("closure"))
            .filter(C("names") == N_STOCKS)
        )
    weights.write_csv(ASSETS / "weights.csv", float_precision=12)
    pl.DataFrame(windows).write_csv(ASSETS / "recovery.csv", float_precision=12)
    reference = pl.read_parquet(OUT / f"weights_{FOLDS[0]}.parquet")
    first = panel.select(C("date_id").min()).item()
    # Retrospective stress test, removing days with unavailable constituent returns.
    available = raw.group_by("date_id").agg(C("stock_id").n_unique().alias("universe"))
    early = (
        baskets(paired.filter(C("date_id") < first), reference)
        .join(available, on="date_id")
        .filter(C("names") == C("universe"))
    )
    slices = []
    for count in sorted(early["names"].unique().to_list()):
        section = early.filter(C("names") == count)
        slices.append(
            {
                "names": count,
                "mean_mass": section["mass"].mean(),
                **{
                    k: v
                    for k, v in reconstruction(section).items()
                    if k in ("baskets", "days", "rounded_mae", "uniform_mae", "renormalized_mae")
                },
            }
        )
    pl.DataFrame(slices).write_csv(ASSETS / "universe.csv", float_precision=9)
    complete = pl.concat(holdout)
    closure = pl.concat(label_checks)
    audit_slices(panel, complete, closure)
    checks = (
        closure.group_by((C(TIME) > 480).alias("last_six"))
        .agg(
            pl.len().alias("baskets"),
            C("closure").mean().alias("mae"),
            C("closure").quantile(0.95).alias("p95"),
            C("closure").max().alias("max"),
        )
        .sort("last_six")
    )
    audit_data = {
        "first_complete_date": first,
        "complete_validation": reconstruction(complete),
        "early_stress": {
            k: v for k, v in reconstruction(early).items() if not k.startswith("fitted")
        },
        "label_closure": checks.to_dicts(),
        "effective_stocks": float(1 / np.sum(reference["index_weight"].to_numpy() ** 2)),
    }
    write_json(OUT / "audit.json", audit_data)
    print(audit_data)


def centered_predictions(frame: pl.DataFrame) -> pl.DataFrame:
    """Operate on predictions and weights only, before checking label availability."""
    if frame.select((W.sum().over(SNAPSHOT) - 1).abs().max()).item() > 1e-10:
        raise ValueError("Centering requires full benchmark coverage.")
    extra = {}
    for model in ("baseline", "equal", "index"):
        p = C(model)
        weighted = (W * p).sum().over(SNAPSHOT)
        for label, center in (("equal", p.mean().over(SNAPSHOT)), ("weighted", weighted)):
            for shrink in (0.5, 1.0):
                extra[f"{model}_{label}_{shrink:g}"] = p - shrink * center
        correction = W * weighted / (W**2).sum().over(SNAPSHOT)
        extra[f"{model}_orthogonal_half"] = p - 0.5 * correction
        extra[f"{model}_orthogonal"] = p - correction
    return frame.with_columns(**extra)


def loss_fold(start: int) -> tuple[Fold, list[dict[str, float | int | str]]]:
    frame = pl.read_parquet(OUT / f"predictions_{start}.parquet")
    if (
        frame.select("stock_id", *SNAPSHOT).is_duplicated().any()
        or (frame.group_by(SNAPSHOT).len()["len"] != N_STOCKS).any()
    ):
        raise ValueError("Missing or duplicate stock in prediction batch.")
    forecasts = centered_predictions(frame.select(*SNAPSHOT, "index_weight", *MODES))
    scored = forecasts.with_columns(frame["target"]).filter(C("target").is_finite())
    days = scored["date_id"].to_numpy() - start
    rows = np.bincount(days).tolist()
    seconds = scored[TIME].to_numpy()
    early = seconds < RELEASE
    y = scored["target"].to_numpy()
    history = (
        pl.scan_parquet(OUT / f"fold_{start}.parquet")
        .filter(C("split") == "train")
        .select(pl.len(), C("target").abs().quantile(0.95).alias("tail"))
        .collect()
    )
    tail = np.abs(y) > history["tail"].item()
    base = np.abs(y - scored["baseline"].to_numpy())
    losses: dict[str, DailyLoss] = {}
    extra = []
    for name in forecasts.columns:
        if name in (*SNAPSHOT, "index_weight"):
            continue
        err = np.abs(y - scored[name].to_numpy())
        if not np.isfinite(err).all():
            raise ValueError("Forecast is missing.")
        gain = base - err
        losses[name] = {
            "rows": rows,
            "absolute_error": np.bincount(days, weights=err).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        for label, mask in (
            ("last_six", seconds > 480),
            ("through_480", seconds <= 480),
            ("top_ten", scored["index_weight"].to_numpy() >= 0.02),
            ("other_names", scored["index_weight"].to_numpy() < 0.02),
            ("tail", tail),
            ("non_tail", ~tail),
        ):
            extra.append(
                {
                    "name": name,
                    "group": label,
                    "n": int(mask.sum()),
                    "error_sum": float(err[mask].sum()),
                }
            )
    return {
        "start": start,
        "training_rows": int(history["len"].item()),
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
    }, extra


def evaluate() -> None:
    folds = []
    groups = []
    for start in FOLDS:
        fold, stats = loss_fold(start)
        folds.append(fold)
        groups.extend(stats)
    write_json(OUT / "losses.json", folds)
    results = []
    for reference, variants in (
        ("baseline", None),
        ("equal", ("index", *(name for name in folds[0]["losses"] if name.startswith("equal_")))),
        ("baseline_equal_1", ("baseline_weighted_1",)),
        ("baseline_weighted_1", ("index_weighted_0.5",)),
        ("baseline_weighted_0.5", ("index_weighted_0.5",)),
        ("equal_weighted_0.5", ("index_weighted_0.5",)),
        ("index_equal_0.5", ("index_weighted_0.5",)),
        ("index", tuple(name for name in folds[0]["losses"] if name.startswith("index_"))),
    ):
        for name, stats in summarize(folds, reference, variants=variants).items():
            results.append(
                {
                    "reference": reference,
                    "variant": name,
                    "mae": stats["mae"],
                    **dict(zip((f"gain_{s}" for s in FOLDS), stats["fold_gains"], strict=True)),
                    "gain": stats["gain"],
                    "lo": stats["interval"][0],
                    "hi": stats["interval"][1],
                    "before_300": stats["early_gain"],
                    "from_300": stats["late_gain"],
                }
            )
    pl.DataFrame(results).write_csv(ASSETS / "scores.csv", float_precision=9)
    pl.DataFrame(groups).group_by("name", "group").agg(
        C("n").sum(), (C("error_sum").sum() / C("n").sum()).alias("mae")
    ).sort("name", "group").write_csv(ASSETS / "segments.csv", float_precision=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=1, user_api="blas"):
        if not args.score_only:
            audit()
        if not args.audit_only:
            evaluate()
