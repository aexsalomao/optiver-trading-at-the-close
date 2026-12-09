"""Build target EDA with Polars and Plotly graph objects; publish aggregates only."""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

KEYS = ["stock_id", "date_id", "seconds_in_bucket"]
BLUE = "#2563eb"
ORANGE = "#e87924"


def read_targets(path: Path) -> pl.DataFrame:
    frame = pl.scan_csv(path).select(*KEYS, pl.col("target").cast(pl.Float64)).collect()
    if frame.is_empty():
        raise ValueError("The training file is empty")
    if frame.select(pl.any_horizontal(pl.col(KEYS).is_null()).any()).item():
        raise ValueError("Stock, day, and timestamp keys must be present")
    if frame.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("Duplicate stock/day/timestamp observations")
    return frame


def group_summary(frame: pl.DataFrame, column: str) -> pl.DataFrame:
    return (
        frame.group_by(column)
        .agg(
            pl.len().alias("count"),
            pl.col("target").mean().alias("mean"),
            pl.col("target").quantile(0.1, interpolation="linear").alias("p10"),
            pl.col("target").median().alias("median"),
            pl.col("target").quantile(0.9, interpolation="linear").alias("p90"),
            pl.col("target").abs().mean().alias("mean_abs"),
        )
        .sort(column)
    )


def lag_correlations(frame: pl.DataFrame) -> pl.DataFrame:
    rows: list[dict[str, int | float | None]] = []
    for lag in [10, 20, 30, 60, 120, 300]:
        past = frame.select(
            "stock_id",
            "date_id",
            (pl.col("seconds_in_bucket") + lag).alias("seconds_in_bucket"),
            pl.col("target").alias("past_target"),
        )
        pairs = frame.join(past, on=KEYS, how="inner")
        correlation = pairs.select(pl.corr("target", "past_target")).item()
        if correlation is not None and not np.isfinite(correlation):
            correlation = None
        rows.append({"lag_seconds": lag, "pairs": pairs.height, "correlation": correlation})
    return pl.DataFrame(rows)


def distribution_plot(values: np.ndarray) -> go.Figure:
    lower, upper = np.quantile(values, [0.005, 0.995])
    if lower == upper:
        lower, upper = lower - 1, upper + 1
    counts, edges = np.histogram(values, bins=100, range=(lower, upper))
    absolute = np.sort(np.abs(values))
    thresholds = np.geomspace(0.1, max(float(absolute[-1]), 0.2), 100)
    exceedance = len(absolute) - np.searchsorted(absolute, thresholds, side="right")
    exceedance = 100 * exceedance / len(absolute)
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Distribution · central 99%", "Tails · all finite targets"),
        horizontal_spacing=0.14,
    )
    figure.add_trace(
        go.Bar(
            x=(edges[:-1] + edges[1:]) / 2,
            y=100 * counts / len(values),
            width=np.diff(edges),
            marker_color=BLUE,
            hovertemplate="Target %{x:.2f} bps<br>%{y:.3f}% of all labels<extra></extra>",
        ),
        row=1,
        col=1,
    )
    visible = exceedance > 0
    figure.add_trace(
        go.Scatter(
            x=thresholds[visible],
            y=exceedance[visible],
            mode="lines",
            line_color=ORANGE,
            hovertemplate="|y| > %{x:.2f} bps<br>%{y:.4f}% of labels<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.update_xaxes(title_text="Target (bps)", row=1, col=1)
    figure.update_yaxes(title_text="All finite labels (%)", row=1, col=1)
    figure.update_xaxes(
        title_text="Absolute target threshold (bps)",
        type="log",
        tickvals=[0.1, 1, 10, 100, 400],
        ticktext=["0.1", "1", "10", "100", "400"],
        row=1,
        col=2,
    )
    figure.update_yaxes(
        title_text="Labels exceeding threshold (%)",
        type="log",
        tickvals=[100, 10, 1, 0.1, 0.01, 0.001, 0.0001, 0.00001],
        ticktext=["100", "10", "1", "0.1", "0.01", "0.001", "0.0001", "0.00001"],
        row=1,
        col=2,
    )
    return figure


def profile_plot(summary: pl.DataFrame, column: str, title: str) -> go.Figure:
    x = summary[column].to_list()
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12)
    figure.add_trace(
        go.Scatter(
            x=x,
            y=summary["p90"].to_list(),
            mode="lines",
            line_width=0,
            name="90th percentile",
            showlegend=False,
            hovertemplate="%{y:.2f} bps<extra>p90</extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=summary["p10"].to_list(),
            mode="lines",
            line_width=0,
            fill="tonexty",
            fillcolor="rgba(37,99,235,0.18)",
            name="10-90% range",
            hovertemplate="%{y:.2f} bps<extra>p10</extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=summary["median"].to_list(),
            mode="lines",
            name="Median",
            line={"color": BLUE, "width": 2},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=x,
            y=summary["mean_abs"].to_list(),
            mode="lines",
            name="Mean |y| · zero-prediction MAE",
            line={"color": ORANGE, "width": 2},
        ),
        row=2,
        col=1,
    )
    figure.add_hline(y=0, line_color="#94a3b8", line_dash="dot", row=1, col=1)
    figure.update_yaxes(title_text="Target (bps)", row=1, col=1)
    figure.update_yaxes(title_text="Mean |target| (bps)", row=2, col=1)
    figure.update_xaxes(title_text=title, row=2, col=1)
    return figure


def stock_time_plot(frame: pl.DataFrame) -> go.Figure:
    grouped = frame.group_by("stock_id", "seconds_in_bucket").agg(
        pl.col("target").abs().mean().alias("mean_abs")
    )
    matrix = grouped.pivot(on="seconds_in_bucket", index="stock_id", values="mean_abs")
    matrix = matrix.sort("stock_id")
    buckets = sorted(int(column) for column in matrix.columns if column != "stock_id")
    return go.Figure(
        go.Heatmap(
            x=buckets,
            y=matrix["stock_id"].to_list(),
            z=matrix.select([str(bucket) for bucket in buckets]).to_numpy(),
            colorscale="Cividis",
            colorbar_title="Mean |y|<br>(bps)",
            hovertemplate="Stock %{y}<br>Second %{x}<br>Mean |y| %{z:.2f} bps<extra></extra>",
        ),
        layout=go.Layout(xaxis_title="Seconds into auction", yaxis_title="Stock ID"),
    )


def correlation_plot(correlations: pl.DataFrame) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=correlations["lag_seconds"].to_list(),
            y=correlations["correlation"].to_list(),
            customdata=correlations["pairs"].to_list(),
            marker_color=BLUE,
            text=[
                f"{value:.3f}" if value is not None else "" for value in correlations["correlation"]
            ],
            textposition="outside",
            hovertemplate=(
                "Lag %{x}s<br>Correlation %{y:.3f}<br>%{customdata:,} pairs<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text="Exact within-stock, within-day lag (seconds)", type="category")
    figure.update_yaxes(title_text="Pearson correlation", range=[-1, 1])
    figure.add_hline(y=0, line_color="#94a3b8")
    return figure


def export_plots(figures: dict[str, go.Figure], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    sections: list[str] = []
    for index, (name, figure) in enumerate(figures.items()):
        figure.update_layout(
            template="plotly_white",
            width=1100,
            height=580,
            font={"family": "Arial, sans-serif", "size": 14, "color": "#172554"},
            margin={"l": 75, "r": 45, "t": 85, "b": 80},
            legend={"orientation": "h", "y": -0.15},
            showlegend=name in {"by-time", "by-day"},
        )
        figure.write_image(output / f"{name}.png", scale=1.5)
        sections.append(
            figure.to_html(full_html=False, include_plotlyjs="cdn" if index == 0 else False)
        )
    report = (
        '<!doctype html><html><head><meta charset="utf-8"><title>Optiver target EDA</title>'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<style>body{margin:24px auto;max-width:1200px;font-family:Arial,sans-serif;}"
        ".plotly-graph-div{max-width:100%;}</style></head><body>"
        "<h1>Optiver target EDA</h1>"
        "<p>Official training data · aggregate statistics · target in bps</p>"
        + "\n".join(sections)
        + "</body></html>"
    )
    (output / "target-eda.html").write_text(report, encoding="utf-8")


def update_wiki(
    wiki: Path, summary: dict[str, float], by_time: pl.DataFrame, by_day: pl.DataFrame
) -> None:
    peak_time = by_time.sort("mean_abs", descending=True).row(0, named=True)
    day_min, day_max = by_day["mean_abs"].min(), by_day["mean_abs"].max()
    section = f"""Data: **{summary["rows"]:,.0f} rows** · **{summary["stocks"]:.0f} stocks**
· **{summary["days"]:.0f} days**.
Finite labels: **{summary["finite_rows"]:,.0f}**.
Missing/non-finite: **{summary["excluded_rows"]:,.0f}**.

| Target statistic | bps |
| --- | ---: |
| Mean | {summary["mean"]:.3f} |
| Median | {summary["median"]:.3f} |
| Standard deviation | {summary["std"]:.3f} |
| 1st / 99th percentile | {summary["p01"]:.2f} / {summary["p99"]:.2f} |
| Minimum / maximum | {summary["min"]:.2f} / {summary["max"]:.2f} |
| Zero-prediction MAE, full training data | {summary["mean_abs"]:.3f} |

### Distribution and tails

![Target distribution and tail probabilities](assets/target/distribution.png)

Central histogram shows 99% of finite labels; tail plot uses all finite labels.
**{100 * summary["over_20_bps"]:.2f}%** have `|y| > 20 bps`.

### Auction time

![Target quantiles and magnitude by auction time](assets/target/by-time.png)

Band: 10th-90th percentiles. Largest mean `|y|`: **{peak_time["mean_abs"]:.2f} bps**
at **{peak_time["seconds_in_bucket"]} seconds**.

### Trading day

![Target quantiles and magnitude by trading day](assets/target/by-day.png)

Daily zero-prediction MAE ranges from **{day_min:.2f} to {day_max:.2f} bps**.
`date_id` preserves trading order; it is not a calendar date.

### Stock and auction time

![Mean absolute target by stock and auction time](assets/target/stock-time.png)

Each cell averages `|y|` over trading days. IDs are anonymous stocks.

### Serial dependence

![Target correlation at exact time lags](assets/target/lag-correlation.png)

Matched by stock, day, and exact elapsed seconds. Overlapping 60-second labels
can be correlated; these historical labels are not necessarily available as features.

[Interactive report — download HTML and open](assets/target/target-eda.html) ·
[Counts, quantiles, and data fingerprint](assets/target/summary.json)

PNG previews render on GitHub. The HTML report provides Plotly hover and zoom.
"""
    text = wiki.read_text(encoding="utf-8")
    start, end = "<!-- TARGET_EDA_START -->", "<!-- TARGET_EDA_END -->"
    before, rest = text.split(start, 1)
    _, after = rest.split(end, 1)
    wiki.write_text(before + start + "\n\n" + section + "\n" + end + after, encoding="utf-8")


def run(data_path: Path, output: Path, wiki: Path) -> dict[str, object]:
    raw = read_targets(data_path)
    frame = raw.filter(pl.col("target").is_finite())
    if frame.is_empty():
        raise ValueError("No finite target values to analyze")
    summary: dict[str, float] = frame.select(
        pl.col("target").mean().alias("mean"),
        pl.col("target").median().alias("median"),
        pl.col("target").std().alias("std"),
        pl.col("target").min().alias("min"),
        pl.col("target").max().alias("max"),
        pl.col("target").abs().mean().alias("mean_abs"),
        (pl.col("target").abs() > 20).mean().alias("over_20_bps"),
        *[
            pl.col("target").quantile(q, interpolation="linear").alias(name)
            for q, name in [(0.01, "p01"), (0.05, "p05"), (0.95, "p95"), (0.99, "p99")]
        ],
    ).row(0, named=True)
    with data_path.open("rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    summary.update(
        rows=raw.height,
        finite_rows=frame.height,
        excluded_rows=raw.height - frame.height,
        null_targets=raw["target"].null_count(),
        nan_targets=int(raw["target"].is_nan().sum()),
        infinite_targets=int(raw["target"].is_infinite().sum()),
        stocks=raw["stock_id"].n_unique(),
        days=raw["date_id"].n_unique(),
        date_min=int(raw.select(pl.col("date_id").min()).item()),
        date_max=int(raw.select(pl.col("date_id").max()).item()),
    )
    by_time = group_summary(frame, "seconds_in_bucket")
    by_day = group_summary(frame, "date_id")
    correlations = lag_correlations(frame)
    report: dict[str, object] = {
        **summary,
        "source_file": data_path.name,
        "source_bytes": data_path.stat().st_size,
        "source_sha256": fingerprint,
        "generated_at": datetime.now(UTC).isoformat(),
        "quantile_interpolation": "linear",
        "polars_version": pl.__version__,
        "lag_correlations": correlations.to_dicts(),
    }
    figures = {
        "distribution": distribution_plot(frame["target"].to_numpy()),
        "by-time": profile_plot(by_time, "seconds_in_bucket", "Seconds into auction"),
        "by-day": profile_plot(by_day, "date_id", "Trading day ID"),
        "stock-time": stock_time_plot(frame),
        "lag-correlation": correlation_plot(correlations),
    }
    titles = {
        "distribution": "Target distribution and tail risk",
        "by-time": "Target behavior through the auction",
        "by-day": "Target behavior across trading days",
        "stock-time": "Target magnitude differs by stock and auction time",
        "lag-correlation": "Target correlation at exact time lags",
    }
    for name, figure in figures.items():
        figure.update_layout(title={"text": titles[name], "x": 0.05})
    export_plots(figures, output)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    update_wiki(wiki, summary, by_time, by_day)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("docs/wiki/assets/target"))
    parser.add_argument("--wiki", type=Path, default=Path("docs/wiki/Prediction-Target.md"))
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output, args.wiki), indent=2))


if __name__ == "__main__":
    main()
