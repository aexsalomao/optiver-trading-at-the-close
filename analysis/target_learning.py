"""Compare target representations and training weights on forward Optiver windows."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict

import numpy as np
import plotly.graph_objects as go
import polars as pl
from lightgbm import Booster
from numpy.typing import NDArray

from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS, load_data
from analysis.feature_eda_discoveries import (
    BASE,
    RELEASE,
    ROUNDS,
    SEED,
    TRAIN_ROWS,
    CohortLoss,
    DailyLoss,
    Fold,
    Result,
    fit_l1,
    snapshot_transforms,
    summarize,
)
from analysis.feature_eda_interactions import ANCHORS, REV
from analysis.feature_eda_transforms import relative_sizes, training_size_reference

FEATURES = (*BASE, *ANCHORS)
GROUP = ("stock_id", "auction_phase")
SCALE_PRIOR = 500
INNER_BLOCK = 30
FIRST_STAGE_ROUNDS = (16, 32)
RECENCY_HALFLIVES = (30, 60, 120)
BALANCE_EXPONENTS = (0.25, 0.5)
WEIGHT_CAP = (0.5, 2.0)
TAIL = 20
LABELS = {
    "baseline": "Direct bps L1",
    "scale_feature": "Direct bps + scale input",
    "scale_preserved": "Scale-normalized, MAE-preserving",
    "scale_equal": "Scale-normalized, equal weights",
    "revision_inputs": "Direct bps + revision-aligned inputs",
    "revision_axis": "Revision-aligned target only",
    "revision_both": "Revision-aligned target and inputs",
    "flag_inputs": "Direct bps + flag-aligned inputs",
    "flag_both": "Flag-aligned target and inputs",
    "recent_direct": "Direct bps, same 90-day subset",
    "residual_16": "16 + 48 trees",
    "residual_32": "32 + 32 trees",
    **{f"recency_{h}": f"Recency half-life {h}d" for h in RECENCY_HALFLIVES},
    "balanced_25": "Stock-phase balance, exponent 0.25",
    "balanced_50": "Stock-phase balance, exponent 0.50",
}
STUDIES = {
    "scale": ("Target-scale normalization", ("scale_feature", "scale_preserved", "scale_equal")),
    "alignment": (
        "Direction alignment",
        ("revision_inputs", "revision_axis", "revision_both", "flag_inputs", "flag_both"),
    ),
    "residual": (
        "Forward-fitted residual learning",
        ("recent_direct", "residual_16", "residual_32"),
    ),
    "recency": ("Recency weighting", tuple(f"recency_{h}" for h in RECENCY_HALFLIVES)),
    "balance": ("Stock-phase weighting", ("balanced_25", "balanced_50")),
}
MATCHED = {
    "scale_preserved": "scale_feature",
    "scale_equal": "scale_feature",
    "revision_both": "revision_inputs",
    "flag_both": "flag_inputs",
    "residual_16": "recent_direct",
    "residual_32": "recent_direct",
}


class WeightSummary(TypedDict):
    effective_fraction: float
    minimum: float
    maximum: float


class TargetFold(Fold):
    weights: dict[str, WeightSummary]
    strata: dict[str, dict[str, CohortLoss]]
    second_stage_rows: int
    scale_median: float


class TargetResult(Result):
    label: str
    matched_gain: float | None
    matched_interval: list[float] | None
    straddles_gain: float
    tail_gain: float
    effective_fraction: float | None


def matrices(
    history: pl.DataFrame, train: pl.DataFrame, test: pl.DataFrame
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    reference = training_size_reference(history)

    def matrix(frame: pl.DataFrame) -> NDArray[np.float32]:
        return relative_sizes(frame, *reference).select(FEATURES).to_numpy().astype(np.float32)

    return matrix(train), matrix(test)


def fit_scale(
    history: pl.DataFrame, train: pl.DataFrame, test: pl.DataFrame
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    abs_y = pl.col("target").abs()
    global_scale = history.select(abs_y.median()).item()
    phases = history.group_by("auction_phase").agg(abs_y.median().alias("phase_scale"))
    stocks = history.group_by(*GROUP).agg(
        abs_y.median().alias("stock_scale"), abs_y.count().alias("n")
    )
    reference = stocks.join(phases, on="auction_phase", how="left", validate="m:1").select(
        *GROUP,
        (
            (pl.col("n") * pl.col("stock_scale") + SCALE_PRIOR * pl.col("phase_scale"))
            / (pl.col("n") + SCALE_PRIOR)
        ).alias("target_scale"),
    )

    def transform(frame: pl.DataFrame) -> NDArray[np.float64]:
        return (
            frame.select(*GROUP)
            .join(reference, on=GROUP, how="left", validate="m:1", maintain_order="left")
            .join(phases, on="auction_phase", how="left", validate="m:1", maintain_order="left")
            .select(
                pl.coalesce("target_scale", "phase_scale", pl.lit(global_scale)).clip(
                    max(global_scale / 4, 0.1), max(global_scale * 4, 0.1)
                )
            )
            .to_series()
            .to_numpy()
        )

    return transform(train), transform(test)


def axis(frame: pl.DataFrame, source: str) -> NDArray[np.float64]:
    return np.where(frame[source].fill_null(0).to_numpy() < 0, -1.0, 1.0)


def aligned_inputs(
    frame: pl.DataFrame, inputs: NDArray[np.float32], sign: NDArray[np.float64]
) -> NDArray[np.float32]:
    bid, ask = (frame[name].log1p().to_numpy() for name in ("bid_size", "ask_size"))
    buy = sign > 0
    return np.column_stack(
        (
            inputs,
            sign,
            np.where(buy, bid, ask),
            np.where(buy, ask, bid),
            *(
                sign * frame[name].to_numpy()
                for name in ("book_pressure", "signed_auction_share", "wap_change_30s", REV)
            ),
        )
    ).astype(np.float32)


def balanced_weights(train: pl.DataFrame, exponent: float) -> NDArray[np.float64]:
    counts = train.select(pl.len().over(*GROUP).alias("count"))["count"].to_numpy()
    raw = counts.astype(np.float64) ** (-exponent)
    return np.clip(raw / raw.mean(), *WEIGHT_CAP)


def predict(
    model: Booster, features: NDArray[np.float32], threads: int, rounds: int | None = None
) -> NDArray[np.float64]:
    return np.asarray(
        model.predict(features, num_threads=threads, num_iteration=rounds), dtype=np.float64
    )


def forward_offsets(
    history: pl.DataFrame, sample: pl.DataFrame, start: int, threads: int
) -> dict[int, NDArray[np.float64]]:
    dates = sample["date_id"].to_numpy()
    offsets = {rounds: np.full(sample.height, np.nan) for rounds in FIRST_STAGE_ROUNDS}
    for cutoff in range(start - TRAIN_DAYS + INNER_BLOCK, start, INNER_BLOCK):
        inner_history = history.filter(pl.col("date_id") < cutoff)
        inner_train = sample.filter(pl.col("date_id") < cutoff)
        in_block = (dates >= cutoff) & (dates < cutoff + INNER_BLOCK)
        block = sample.filter(pl.Series(in_block))
        x_train, x_block = matrices(inner_history, inner_train, block)
        model = fit_l1(
            x_train,
            inner_train["target"].to_numpy(),
            threads=threads,
            rounds=max(FIRST_STAGE_ROUNDS),
        )
        for rounds, offset in offsets.items():
            offset[in_block] = predict(model, x_block, threads, rounds)
    return offsets


def run_target_fold(frame: pl.DataFrame, start: int, threads: int) -> TargetFold:
    history = frame.filter(pl.col("date_id").is_between(start - TRAIN_DAYS, start - 1))
    sample = history.filter(pl.col("target").is_not_null()).sort(KEYS[1], TIME, KEYS[0])
    sample = sample.sample(min(TRAIN_ROWS, sample.height), seed=SEED + start)
    test = frame.filter(
        pl.col("date_id").is_between(start, start + TEST_DAYS - 1) & pl.col("target").is_not_null()
    )
    x_train, x_test = matrices(history, sample, test)
    y_train, y_test = sample["target"].to_numpy(), test["target"].to_numpy()
    dates = sample["date_id"].to_numpy()
    days = test["date_id"].to_numpy() - start
    seconds = test[TIME].to_numpy()
    early = seconds < RELEASE
    rows = np.bincount(days, minlength=TEST_DAYS)
    if (rows == 0).any():
        raise ValueError(f"Missing evaluation days in window {start}.")
    cohorts = {
        "straddles": (seconds < RELEASE) & (seconds + 60 > RELEASE),
        "tail": np.abs(y_test) > TAIL,
    }
    losses: dict[str, DailyLoss] = {}
    weights: dict[str, WeightSummary] = {}
    strata: dict[str, dict[str, CohortLoss]] = {cohort: {} for cohort in cohorts}
    direct = fit_l1(x_train, y_train, threads=threads, rounds=ROUNDS)
    base_prediction = predict(direct, x_test, threads)
    base_error = np.abs(y_test - base_prediction)

    def record(name: str, prediction: NDArray[np.float64]) -> None:
        error = np.abs(y_test - prediction)
        gain = base_error - error
        losses[name] = {
            "rows": rows.tolist(),
            "absolute_error": np.bincount(days, weights=error, minlength=TEST_DAYS).tolist(),
            "early_gain": float(gain[early].sum()),
            "late_gain": float(gain[~early].sum()),
        }
        for cohort, mask in cohorts.items():
            strata[cohort][name] = {
                "rows": int(mask.sum()),
                "absolute_error": float(error[mask].sum()),
            }
        print(f"{start} {name}: MAE {error.mean():.6f}", flush=True)

    def evaluate(
        name: str,
        train_matrix: NDArray[np.float32],
        test_matrix: NDArray[np.float32],
        target: NDArray[np.float64] = y_train,
        *,
        undo: NDArray[np.float64] | float = 1.0,
        offset: NDArray[np.float64] | float = 0.0,
        rounds: int = ROUNDS,
        weight: NDArray[np.float64] | None = None,
    ) -> None:
        if weight is not None:
            weight = weight / weight.mean()
            weights[name] = {
                "effective_fraction": float(weight.mean() ** 2 / np.mean(weight**2)),
                "minimum": float(weight.min()),
                "maximum": float(weight.max()),
            }
        model = fit_l1(train_matrix, target, threads=threads, rounds=rounds, weight=weight)
        record(name, offset + undo * predict(model, test_matrix, threads))

    record("baseline", base_prediction)
    train_scale, test_scale = fit_scale(history, sample, test)
    x_scale_train = np.column_stack((x_train, train_scale)).astype(np.float32)
    x_scale_test = np.column_stack((x_test, test_scale)).astype(np.float32)
    evaluate("scale_feature", x_scale_train, x_scale_test)
    evaluate(
        "scale_preserved",
        x_scale_train,
        x_scale_test,
        y_train / train_scale,
        undo=test_scale,
        weight=train_scale,
    )
    evaluate("scale_equal", x_scale_train, x_scale_test, y_train / train_scale, undo=test_scale)

    for key, source in (("revision", REV), ("flag", "imbalance_buy_sell_flag")):
        sign_train, sign_test = axis(sample, source), axis(test, source)
        aligned_train = aligned_inputs(sample, x_train, sign_train)
        aligned_test = aligned_inputs(test, x_test, sign_test)
        evaluate(f"{key}_inputs", aligned_train, aligned_test)
        if key == "revision":
            evaluate("revision_axis", x_train, x_test, sign_train * y_train, undo=sign_test)
        evaluate(f"{key}_both", aligned_train, aligned_test, sign_train * y_train, undo=sign_test)

    offsets = forward_offsets(history, sample, start, threads)
    recent = dates >= start - TRAIN_DAYS + INNER_BLOCK
    if any(not np.array_equal(np.isfinite(offset), recent) for offset in offsets.values()):
        raise ValueError(f"Forward-offset cohort differs from the post-warm-up sample in {start}.")
    evaluate("recent_direct", x_train[recent], x_test, y_train[recent])
    for rounds, offset in offsets.items():
        evaluate(
            f"residual_{rounds}",
            x_train[recent],
            x_test,
            y_train[recent] - offset[recent],
            offset=predict(direct, x_test, threads, rounds),
            rounds=ROUNDS - rounds,
        )

    for h in RECENCY_HALFLIVES:
        evaluate(f"recency_{h}", x_train, x_test, weight=np.exp2((dates - (start - 1)) / h))
    for exponent in BALANCE_EXPONENTS:
        evaluate(
            f"balanced_{int(100 * exponent)}",
            x_train,
            x_test,
            weight=balanced_weights(sample, exponent),
        )
    return {
        "start": start,
        "training_rows": sample.height,
        "early_rows": int(early.sum()),
        "late_rows": int((~early).sum()),
        "feature_coverage": {},
        "losses": losses,
        "weights": weights,
        "strata": strata,
        "second_stage_rows": int(recent.sum()),
        "scale_median": float(np.median(test_scale)),
    }


def results_by_variant(folds: list[TargetFold]) -> dict[str, TargetResult]:
    original = summarize(list(folds))
    results: dict[str, TargetResult] = {}
    for key in LABELS:
        comparator = MATCHED.get(key)
        paired = summarize(list(folds), comparator, variants=(key,))[key] if comparator else None
        gains = {}
        for stratum in folds[0]["strata"]:
            blocks = [fold["strata"][stratum] for fold in folds]
            rows = sum(block[key]["rows"] for block in blocks)
            gains[stratum] = (
                sum(
                    block["baseline"]["absolute_error"] - block[key]["absolute_error"]
                    for block in blocks
                )
                / rows
            )
        effective = [
            fold["weights"][key]["effective_fraction"] for fold in folds if key in fold["weights"]
        ]
        results[key] = {
            **original[key],
            "label": LABELS[key],
            "matched_gain": paired["gain"] if paired else None,
            "matched_interval": paired["interval"] if paired else None,
            "straddles_gain": gains["straddles"],
            "tail_gain": gains["tail"],
            "effective_fraction": float(np.mean(effective)) if effective else None,
        }
    return results


def write_plots(folder: Path, results: dict[str, TargetResult]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    names = [name for name in LABELS if name != "baseline"]
    metrics = np.array(
        [
            [
                *results[name]["fold_gains"],
                results[name]["early_gain"],
                results[name]["late_gain"],
                results[name]["gain"],
            ]
            for name in names
        ]
    )
    limit = max(float(np.abs(metrics).max()), 0.0001)
    figure = go.Figure(
        go.Heatmap(
            z=metrics,
            y=[LABELS[name] for name in names],
            x=[
                *(f"{start}-{start + TEST_DAYS - 1}" for start in FOLDS),
                "Before 300s",
                "From 300s",
                "Pooled",
            ],
            texttemplate="%{z:+.4f}",
            xgap=2,
            ygap=2,
            zmin=-limit,
            zmax=limit,
            colorscale=[[0, "#a94452"], [0.5, "#f7f4ed"], [1, "#187e74"]],
            colorbar={"title": "Gain (bps)"},
        )
    )
    figure.update_layout(
        title="Target transforms and training weights | original-bps MAE gain",
        template="plotly_white",
        width=1110,
        height=640,
        margin={"l": 285, "r": 85, "t": 68, "b": 52},
    )
    figure.update_yaxes(autorange="reversed", automargin=True)
    export(figure, folder / "overview")
    for study, (title, names) in STUDIES.items():
        figure = go.Figure()
        labels = [LABELS[name] for name in names]
        outcome = [results[name] for name in names]
        pooled = [row["gain"] for row in outcome]
        figure.add_trace(
            go.Scatter(
                x=pooled,
                y=labels,
                name="Direct-bps reference",
                mode="markers",
                marker={"color": "#19796e", "size": 10},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "width": 3,
                    "color": "#789592",
                    "array": [max(0, r["interval"][1] - r["gain"]) for r in outcome],
                    "arrayminus": [max(0, r["gain"] - r["interval"][0]) for r in outcome],
                },
                customdata=[row["mae"] for row in outcome],
                hovertemplate=(
                    "%{y}<br>Gain %{x:+.5f} bps<br>MAE %{customdata:.5f} bps<extra></extra>"
                ),
            )
        )
        matched = [(name, results[name]) for name in names if name in MATCHED]
        if matched:
            figure.add_trace(
                go.Scatter(
                    x=[row["matched_gain"] for _, row in matched],
                    y=[LABELS[name] for name, _ in matched],
                    name="Matched control",
                    mode="markers",
                    marker={"color": "#9b5e16", "size": 10, "symbol": "diamond-open"},
                    customdata=[LABELS[MATCHED[name]] for name, _ in matched],
                    hovertemplate=(
                        "%{y}<br>Gain %{x:+.5f} bps<br>Control: %{customdata}<extra></extra>"
                    ),
                )
            )
        figure.add_vline(x=0, line_color="#a5b0b8", line_width=1)
        figure.update_layout(
            title={"text": title, "x": 0.065, "y": 0.96, "yanchor": "top"},
            template="plotly_white",
            width=940,
            height=170 + 45 * len(names),
            margin={"l": 305, "r": 50, "t": 85, "b": 55},
            legend={"orientation": "h", "x": 0, "y": 1.05, "yanchor": "bottom"},
        )
        figure.update_yaxes(autorange="reversed", automargin=True)
        figure.update_xaxes(title="Paired MAE gain (bps)", tickformat=".4f")
        export(figure, folder / study)


def export(figure: go.Figure, path: Path) -> None:
    figure.write_image(str(path.with_suffix(".png")), scale=1.5)
    figure.write_html(str(path.with_suffix(".html")), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/target_learning.json"))
    parser.add_argument("--plots", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1:
        parser.error("Workers and threads must be positive.")
    if args.plot_only:
        if args.plots is None:
            parser.error("--plot-only requires --plots.")
        write_plots(args.plots, json.loads(args.output.read_text(encoding="utf-8"))["results"])
        return
    raw = load_data(args.data).filter(
        pl.col("date_id").is_between(FOLDS[0] - TRAIN_DAYS, FOLDS[-1] + TEST_DAYS - 1)
    )
    frame = snapshot_transforms(raw, sensitivity=True)
    del raw
    print(f"{len(LABELS)} target and weight settings across {len(FOLDS)} windows.", flush=True)

    def evaluate(start: int) -> TargetFold:
        return run_target_fold(frame, start, args.threads)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        folds = list(pool.map(evaluate, FOLDS))
    results = results_by_variant(folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "folds": folds,
                "results": results,
                "matched": MATCHED,
                "studies": STUDIES,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.plots is not None:
        write_plots(args.plots, results)


if __name__ == "__main__":
    main()
