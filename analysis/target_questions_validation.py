"""Chronological tests of directional, magnitude, and interval forecasts."""

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.target_questions_descriptive import KEYS, AddAnswer, auction_inputs, grouped_bars

FOLDS = [(300, 359), (360, 419), (420, 480)]
BOOK = [
    "stock_id",
    "seconds_in_bucket",
    "wap",
    "spread",
    "depth",
    "book_pressure",
    "auction_pressure",
    "matched_size",
    "imbalance_buy_sell_flag",
]
GAPS = ["reference_gap", "near_gap", "far_gap"]
CHANGES = ["wap_change", "matched_change", "pressure_change"]


def predictors(raw: pl.DataFrame) -> pl.DataFrame:
    frame = auction_inputs(raw).with_columns(
        (10_000 * (pl.col(f"{name}_price") / pl.col("wap") - 1)).alias(f"{name}_gap")
        for name in ["reference", "near", "far"]
    )
    lagged = frame.select(
        "stock_id",
        "date_id",
        (pl.col("seconds_in_bucket") + 30).alias("seconds_in_bucket"),
        pl.col("wap").alias("past_wap"),
        pl.col("matched_size").alias("past_matched"),
        pl.col("auction_pressure").alias("past_pressure"),
    )
    return (
        frame.join(lagged, on=KEYS, how="left")
        .filter(pl.col("target").is_not_null())
        .with_columns(
            (10_000 * (pl.col("wap") / pl.col("past_wap") - 1)).alias("wap_change"),
            (pl.col("matched_size") - pl.col("past_matched")).alias("matched_change"),
            (pl.col("auction_pressure") - pl.col("past_pressure")).alias("pressure_change"),
        )
        .select(
            *KEYS,
            "target",
            *(
                pl.when(pl.col(column).is_finite())
                .then(pl.col(column))
                .cast(pl.Float32)
                .alias(column)
                for column in [*BOOK[2:], *GAPS, *CHANGES]
            ),
        )
        .sort(KEYS)
    )


def fit_predict(
    train: np.ndarray,
    labels: np.ndarray,
    test: np.ndarray,
    objective: str,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    model = lgb.train(
        {
            "objective": objective,
            "alpha": alpha,
            "num_leaves": 23,
            "learning_rate": 0.09,
            "num_threads": 4,
            "verbosity": -1,
            "force_col_wise": True,
            "seed": 31,
            "deterministic": True,
        },
        lgb.Dataset(train, label=labels),
        num_boost_round=90,
    )
    return np.asarray(model.predict(test, num_threads=4))


def grouped_median_predictions(
    train: pl.DataFrame, test: pl.DataFrame, keys: list[str], fallback: float
) -> np.ndarray:
    medians = train.group_by(keys).agg(pl.col("target").median().alias("prediction"))
    return (
        test.select(keys)
        .join(medians, on=keys, how="left", maintain_order="left")
        .select(pl.col("prediction").fill_null(fallback))
        .to_series()
        .to_numpy()
    )


def mae(actual: np.ndarray, prediction: np.ndarray | float) -> float:
    return float(np.abs(actual - prediction).mean())


def evaluate_fold(
    train: pl.DataFrame, test: pl.DataFrame, seed: int
) -> tuple[dict[str, float], pl.DataFrame]:
    # Full validation. Uniform, seeded 20% training sample for the tree experiments.
    sample = train.sample(fraction=0.20, seed=seed)
    columns = [*BOOK, *GAPS, *CHANGES]
    x = sample.select(columns).to_numpy().astype(np.float32, copy=False)
    xt = test.select(columns).to_numpy().astype(np.float32, copy=False)
    y, yt = sample["target"].to_numpy(), test["target"].to_numpy()
    b, s = len(BOOK), len(BOOK) + len(GAPS)
    train_late = np.isfinite(x[:, b:s]).all(axis=1)
    test_late = np.isfinite(xt[:, b:s]).all(axis=1)
    pred_book = fit_predict(x[train_late, :b], y[train_late], xt[test_late, :b], "regression_l1")
    pred_gaps = fit_predict(x[train_late, :s], y[train_late], xt[test_late, :s], "regression_l1")
    level = fit_predict(x[:, :s], y, xt[:, :s], "regression_l1")
    change = fit_predict(x, y, xt, "regression_l1")
    magnitude = fit_predict(x, np.abs(y), xt, "regression_l1")
    tails = fit_predict(x, (np.abs(y) > 20).astype(np.float32), xt, "binary")
    low = fit_predict(x, y, xt, "quantile", alpha=0.1)
    high = fit_predict(x, y, xt, "quantile", alpha=0.9)

    train_actual = train["target"].to_numpy()
    median = float(np.median(train_actual))
    magnitude_baseline = float(np.median(np.abs(train_actual)))
    tail_baseline = float(np.mean(np.abs(train_actual) > 20))
    stock = grouped_median_predictions(train, test, ["stock_id"], median)
    time = grouped_median_predictions(train, test, ["seconds_in_bucket"], median)
    stock_time = grouped_median_predictions(train, test, ["stock_id", "seconds_in_bucket"], median)
    nonzero = yt != 0
    majority_positive = np.count_nonzero(train_actual > 0) >= np.count_nonzero(train_actual < 0)
    # Predict either up or down, with true zeros removed from both accuracy calculations.
    direction = float(np.mean((change[nonzero] > 0) == (yt[nonzero] > 0)))
    direction_base = float(np.mean((yt[nonzero] > 0) == majority_positive))
    error_zero = np.abs(yt)
    error_model = np.abs(yt - change)
    covered = (yt >= np.minimum(low, high)) & (yt <= np.maximum(low, high))
    large_buy, large_sell = test.select(
        pl.col("target").filter(pl.col("auction_pressure") >= 0.6).median().alias("buy"),
        pl.col("target").filter(pl.col("auction_pressure") <= -0.6).median().alias("sell"),
    ).row(0)
    metrics = dict(
        n=float(yt.size),
        n_late=float(test_late.sum()),
        n_direction=float(nonzero.sum()),
        book_late=mae(yt[test_late], pred_book),
        gaps_late=mae(yt[test_late], pred_gaps),
        levels=mae(yt, level),
        changes=mae(yt, change),
        zero=mae(yt, 0),
        global_median=mae(yt, median),
        stock=mae(yt, stock),
        time=mae(yt, time),
        stock_time=mae(yt, stock_time),
        direction=direction,
        direction_base=direction_base,
        magnitude=mae(np.abs(yt), magnitude),
        magnitude_base=mae(np.abs(yt), magnitude_baseline),
        tail=float(np.mean(((np.abs(yt) > 20) - tails) ** 2)),
        tail_base=float(np.mean(((np.abs(yt) > 20) - tail_baseline) ** 2)),
        coverage=float(covered.mean()),
        width=float(np.median(np.abs(high - low))),
        crossing=float(np.mean(low > high)),
        auction_contrast=large_buy - large_sell,
    )
    details = test.select(*KEYS).with_columns(
        pl.Series("gain", error_zero - error_model),
        pl.Series("covered", covered),
        pl.Series("width", np.abs(high - low)),
    )
    return metrics, details


def fold_improvements(
    labels: list[str],
    metrics: list[dict[str, float]],
    series: dict[str, str],
    baseline: str,
    axis: str,
) -> go.Figure:
    figure = grouped_bars(
        labels,
        {name: [fold[baseline] - fold[key] for fold in metrics] for name, key in series.items()},
        "Held-out trading days",
        axis,
    )
    figure.add_hline(y=0, line_dash="dot", line_color="#64748b")
    return figure


def baseline_answers(metrics: list[dict[str, float]], labels: list[str], add: AddAnswer) -> None:
    def avg(key: str, weight: str = "n") -> float:
        return sum(m[key] * m[weight] for m in metrics) / sum(m[weight] for m in metrics)

    n_late = int(sum(m["n_late"] for m in metrics))
    add(
        12,
        "Do indicative prices add information beyond WAP?",
        f"On the same {n_late:,} rows with all three price gaps visible, adding "
        f"reference, near and far gaps changes MAE from **{avg('book_late', 'n_late'):.4f} "
        f"to {avg('gaps_late', 'n_late'):.4f} bps**. Both models already use WAP, "
        "book pressure, spread, depth, and matched and unmatched auction information. "
        "This measures the three gaps' joint contribution.",
        """Keep rows with valid reference, near and far gap values for both fits.
For each fold, train the same LightGBM model with and without the three WAP gaps.
For each gap use 10,000 * (indicative or reference price / current WAP - 1).
Score both models on the identical later rows.
Plot the MAE reduction relative to the model without the three gaps.""",
        fold_improvements(
            labels,
            metrics,
            {"Three WAP gaps": "gaps_late"},
            "book_late",
            "MAE reduction (bps)",
        ),
    )

    add(
        14,
        "Do recent changes add value beyond current levels?",
        f"Adding exact 30-second changes moves pooled MAE from **{avg('levels'):.4f} "
        f"to {avg('changes'):.4f} bps**. The comparison includes every later row. "
        "Values unavailable at the first snapshots or after gaps are marked missing.",
        """Join the same stock and day at t-30.
Compute WAP return and changes in matched amount and signed unmatched share.
Train and score two otherwise identical models with and without those changes.
Plot the MAE reduction relative to the current-level model.""",
        fold_improvements(
            labels,
            metrics,
            {"30-second changes": "changes"},
            "levels",
            "MAE reduction (bps)",
        ),
    )

    statistics = [
        ("Direction accuracy (%)", "direction_base", "direction", 100, "Higher is better"),
        ("Magnitude MAE (bps)", "magnitude_base", "magnitude", 1, "Lower is better"),
        ("Tail Brier score", "tail_base", "tail", 1, "Lower is better"),
    ]
    figure = make_subplots(
        rows=1, cols=3, horizontal_spacing=0.10, subplot_titles=[row[0] for row in statistics]
    )
    for index, (_, base, model, scale, preference) in enumerate(statistics, start=1):
        for name, key, color in [("Baseline", base, "#64748b"), ("Model", model, "#2563eb")]:
            figure.add_trace(
                go.Bar(
                    x=labels,
                    y=[scale * m[key] for m in metrics],
                    name=name,
                    marker_color=color,
                    showlegend=index == 1,
                ),
                row=1,
                col=index,
            )
        figure.update_xaxes(title_text=preference, row=1, col=index)
    figure.update_layout(barmode="group")
    add(
        17,
        "Can we predict direction, magnitude, or tails?",
        f"On nonzero targets, direction accuracy is **{avg('direction', 'n_direction'):.2%}** "
        f"versus {avg('direction_base', 'n_direction'):.2%} for the training majority sign. "
        f"Magnitude MAE is **{avg('magnitude'):.3f}** versus {avg('magnitude_base'):.3f} bps. "
        f"For `|y| > 20` bps, Brier score is **{avg('tail'):.5f}** versus "
        f"{avg('tail_base'):.5f}. These three scores use different units and baselines.",
        """Use the sign of the median model for direction; compare with the majority sign.
Fit an absolute-error model to |y|; compare with the training median of |y|.
Fit a probability model for |y| > 20; compare with the training event rate.
Score direction accuracy on nonzero y, magnitude MAE, and tail Brier score.""",
        figure,
    )

    baselines = {
        "Zero": "zero",
        "Global": "global_median",
        "Stock": "stock",
        "Second": "time",
        "Stock by second": "stock_time",
    }
    best = min(baselines, key=lambda name: avg(baselines[name]))
    scores = ", ".join(f"{name} {avg(key):.4f}" for name, key in baselines.items())
    add(
        18,
        "Can simple baselines beat predicting zero?",
        f"**{best} has the lowest pooled MAE among these baselines.** "
        f"Pooled scores in bps are {scores}. Fold results show whether the margin repeats.",
        """On earlier days calculate medians globally, by stock, by second, and by both.
Predict those medians on later rows; use the global median for unseen groups.
Plot zero-prediction MAE minus each median baseline's MAE. Positive means better than zero.""",
        fold_improvements(
            labels,
            metrics,
            {name: key for name, key in baselines.items() if key != "zero"},
            "zero",
            "MAE gain vs zero (bps)",
        ),
    )

    gains = [m["zero"] - m["changes"] for m in metrics]
    contrasts = [m["auction_contrast"] for m in metrics]
    figure = make_subplots(
        rows=1, cols=2, subplot_titles=("Combined model", "Large auction imbalance")
    )
    for column, (values, axis) in enumerate(
        [(gains, "MAE improvement (bps)"), (contrasts, "Buy minus sell median (bps)")], start=1
    ):
        figure.add_trace(
            go.Bar(
                x=labels,
                y=values,
                text=values,
                showlegend=False,
                texttemplate="%{y:.3f}",
                textposition="outside",
            ),
            row=1,
            col=column,
        )
        figure.update_xaxes(title_text="Held-out days", row=1, col=column)
        figure.update_yaxes(title_text=axis, row=1, col=column)
    add(
        19,
        "Do predictive relationships hold over time?",
        "The full model's MAE improvement over zero is **"
        + ", ".join(f"{value:+.3f}" for value in gains)
        + " bps** in chronological order. For the single imbalance signal, the "
        "large-buy minus large-sell median target difference is "
        + ", ".join(f"{value:+.2f}" for value in contrasts)
        + " bps. The panels compare the strength of the combined forecast and one "
        "directly observable association across periods.",
        """Refit the same fixed model on a seeded sample of earlier days' rows for each fold.
For each held-out period, subtract model MAE from zero-prediction MAE.
Separately subtract the sell median from the buy median for unmatched shares of 60% or more.
Positive model bars mean lower error than zero for that period.""",
        figure,
    )


def interval_and_uncertainty(
    metrics: list[dict[str, float]], details: pl.DataFrame, labels: list[str], add: AddAnswer
) -> None:
    phases = (
        details.with_columns(
            pl.when(pl.col("seconds_in_bucket") < 240)
            .then(pl.lit("0-230 s"))
            .when(pl.col("seconds_in_bucket") < 300)
            .then(pl.lit("240-290 s"))
            .otherwise(pl.lit("300-540 s"))
            .alias("phase")
        )
        .group_by("phase")
        .agg(pl.col("covered").mean().alias("coverage"))
        .sort("phase")
    )
    per_stock = details.group_by("stock_id").agg(pl.col("covered").mean().alias("coverage"))
    coverage = details["covered"].mean()
    median_width = details["width"].median()
    crossing = sum(m["crossing"] * m["n"] for m in metrics) / details.height
    figure = grouped_bars(
        [*labels, *phases["phase"]],
        {"Coverage": [100 * m["coverage"] for m in metrics] + (100 * phases["coverage"]).to_list()},
        "Held-out days and auction phases",
        "Observed coverage (%)",
    )
    figure.add_hline(y=80, line_dash="dash", annotation_text="Nominal 80%")
    figure.update_yaxes(range=[0, 100])
    add(
        20,
        "Do 80% prediction intervals cover 80% of outcomes?",
        f"Pooled coverage is **{coverage:.2%}**, with median width **{median_width:.2f} bps**. "
        f"Stock-level coverage ranges from {per_stock['coverage'].min():.1%} "
        f"to {per_stock['coverage'].max():.1%}. Quantile curves cross on {crossing:.2%} "
        "of rows and are ordered before scoring. The horizontal line marks 80%.",
        """Train separate 10th- and 90th-percentile LightGBM models on earlier days.
Sort their endpoints, then count whether each later target falls inside.
Compare observed coverage with 80% by fold and auction phase.""",
        figure,
    )

    daily = (
        details.group_by("date_id")
        .agg(pl.col("gain").sum().alias("gain"), pl.len().alias("rows"))
        .sort("date_id")
    )
    gains, counts = daily["gain"].to_numpy(), daily["rows"].to_numpy()
    row_gains = details["gain"].to_numpy()
    estimate = float(row_gains.mean())
    row_se = float(row_gains.std(ddof=1)) / np.sqrt(details.height)
    limits = [(estimate - 1.96 * row_se, estimate + 1.96 * row_se)]
    names = ["Independent rows", "1-day blocks", "5-day blocks", "10-day blocks"]
    rng = np.random.default_rng(44)
    for block in [1, 5, 10]:
        start = rng.integers(
            0, daily.height - block + 1, size=(2_000, int(np.ceil(daily.height / block)))
        )
        days = (start[:, :, None] + np.arange(block)).reshape(2_000, -1)[:, : daily.height]
        draws = gains[days].sum(axis=1) / counts[days].sum(axis=1)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        limits.append((float(lower), float(upper)))
    figure = go.Figure(
        go.Scatter(
            x=[(lo + hi) / 2 for lo, hi in limits],
            y=names,
            mode="markers",
            error_x=dict(type="data", array=[(hi - lo) / 2 for lo, hi in limits]),
        )
    )
    figure.add_vline(x=estimate, line_dash="dot")
    figure.update_layout(xaxis_title="MAE improvement over zero (bps), 95% interval")
    lo, hi = limits[2]
    add(
        21,
        "How uncertain are results when rows are dependent?",
        f"The pooled MAE improvement is **{estimate:.4f} bps**. A five-day block bootstrap "
        f"gives a **95% interval of {lo:.4f} to {hi:.4f} bps**, versus "
        f"{limits[0][0]:.4f} to {limits[0][1]:.4f} under an independent-row approximation. "
        "Horizontal bars are intervals and the dotted line is the observed estimate. "
        "The bootstrap captures evaluation-period variation with fitted predictions held fixed.",
        """Compute each later row's absolute-error difference (zero minus model).
Sum differences and row counts within day.
Resample contiguous 1-, 5-, or 10-day blocks 2,000 times and preserve each day's rows.
Divide total summed gain by summed row count per draw and take its 2.5-97.5 percentiles.
Compare with a normal interval based on the independent-row standard error.""",
        figure,
    )


def validate_signals(raw: pl.DataFrame, add: AddAnswer) -> None:
    frame = predictors(raw)
    labels = [f"{start}-{end}" for start, end in FOLDS]
    metrics = []
    reports = []
    for start, end in FOLDS:
        train = frame.filter(pl.col("date_id") < start)
        test = frame.filter(pl.col("date_id").is_between(start, end))
        scores, details = evaluate_fold(train, test, 31 + start)
        metrics.append(scores)
        reports.append(details)
        print(f"Validated days {start}-{end}: {scores}", flush=True)
    baseline_answers(metrics, labels, add)
    interval_and_uncertainty(metrics, pl.concat(reports), labels, add)
