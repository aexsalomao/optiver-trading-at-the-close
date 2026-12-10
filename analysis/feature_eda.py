"""Profile input coverage and distributions using the same rules for each data type."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly import io as pio
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
PAGE_TITLE = "Feature EDA (X) - Overview"
EXCLUDED = ("target", "date_id", "time_id", "row_id")
MAX_INTEGER_LEVELS = 256
MAX_CATEGORIES = 20


@dataclass
class Profile:
    name: str
    dtype: str
    valid: int
    missing: int
    infinite: int
    distinct: int
    zeros: int | None
    extent: str
    percentiles: str

    def table_row(self) -> str:
        zeros = "—" if self.zeros is None else f"{self.zeros:,}"
        return (
            f"| `{self.name}` | {self.dtype} | {self.valid:,} | {self.missing:,} | "
            f"{self.infinite:,} | {self.distinct:,} | {zeros} | {self.extent} | "
            f"{self.percentiles} |"
        )


def profile_column(column: pl.Series) -> tuple[Profile, go.Bar]:
    numeric = column.dtype.is_numeric()
    missing = column.null_count()
    infinite = 0
    valid = column.drop_nulls()
    if column.dtype.is_float():
        missing += int(valid.is_nan().sum())
        infinite = int(valid.is_infinite().sum())
        valid = valid.filter(valid.is_finite())

    count = valid.len()
    distinct = valid.n_unique()
    profile = Profile(
        column.name,
        str(column.dtype),
        count,
        missing,
        infinite,
        distinct,
        int((valid == 0).sum()) if numeric else None,
        "—",
        "—",
    )
    if count == 0:
        return profile, go.Bar(x=[], y=[])

    if numeric:
        values = valid.to_numpy()
        lower, middle, upper = np.quantile(values, [0.01, 0.50, 0.99])
        minimum, maximum = values.min(), values.max()
        profile.extent = f"{minimum:.5g} / {maximum:.5g}"
        profile.percentiles = f"{lower:.5g} / {middle:.5g} / {upper:.5g}"
        limit = MAX_INTEGER_LEVELS if column.dtype.is_integer() else MAX_CATEGORIES
        if distinct > limit:
            if lower == upper:
                lower, upper = minimum, maximum
            counts, edges = np.histogram(values, bins=30, range=(lower, upper))
            return profile, go.Bar(
                x=(edges[:-1] + edges[1:]) / 2,
                y=100 * counts / count,
                width=np.diff(edges),
                customdata=np.column_stack((edges[:-1], edges[1:], counts)),
                hovertemplate=(
                    "%{customdata[0]:.5g} to %{customdata[1]:.5g}"
                    "<br>%{customdata[2]:,} rows<br>%{y:.2f}% of valid rows<extra></extra>"
                ),
            )

    counts = valid.rename("value").value_counts()
    if numeric:
        counts = counts.sort("value")
    else:
        counts = counts.sort(["count", "value"], descending=[True, False]).head(MAX_CATEGORIES)
    return profile, go.Bar(
        x=counts["value"].to_list() if numeric else counts["value"].cast(pl.String).to_list(),
        y=100 * counts["count"] / count,
        customdata=counts["count"],
        hovertemplate="%{x}<br>%{customdata:,} rows<br>%{y:.2f}% of valid rows<extra></extra>",
    )


def make_figures(frame: pl.DataFrame) -> tuple[list[Profile], go.Figure, go.Figure]:
    profiles_and_bars = [profile_column(frame[name]) for name in frame.columns]
    profiles = [profile for profile, _ in profiles_and_bars]
    figure_rows = math.ceil(frame.width / 3)
    distributions = make_subplots(
        rows=figure_rows,
        cols=3,
        subplot_titles=frame.columns,
        horizontal_spacing=0.085,
        vertical_spacing=0.28 / figure_rows,
    )
    for index, (profile, bar) in enumerate(profiles_and_bars):
        row, col = index // 3 + 1, index % 3 + 1
        bar.marker.color = "#2563eb"
        distributions.add_trace(bar, row=row, col=col)
        if not frame.schema[profile.name].is_numeric():
            distributions.update_xaxes(type="category", row=row, col=col)
        elif 0 < profile.distinct <= 10:
            distributions.update_xaxes(tickmode="array", tickvals=bar.x, row=row, col=col)
        distributions.update_yaxes(ticksuffix="%", rangemode="tozero", row=row, col=col)
    distributions.update_layout(
        title="Distributions of valid values",
        width=1050,
        height=230 * figure_rows + 55,
        margin=dict(l=55, r=30, t=90, b=40),
        showlegend=False,
    )

    ordered = sorted(profiles, key=lambda profile: -(profile.missing + profile.infinite))
    names = [profile.name for profile in ordered]
    coverage = go.Figure(
        [
            go.Bar(
                x=[100 * getattr(profile, field) / frame.height for profile in ordered],
                y=names,
                name=label,
                orientation="h",
                customdata=[getattr(profile, field) for profile in ordered],
                hovertemplate=(
                    "%{y}<br>%{customdata:,} rows (%{x:.4g}%)<extra>%{fullData.name}</extra>"
                ),
            )
            for field, label in [("missing", "Missing"), ("infinite", "Infinite")]
        ]
    )
    coverage.update_layout(
        title="Missing and infinite values by column",
        barmode="stack",
        xaxis_title="Share of all rows (%)",
        yaxis_autorange="reversed",
        width=930,
        height=44 * frame.width + 55,
        margin=dict(l=205, r=35, t=85, b=70),
        legend=dict(orientation="h", y=1.07),
    )
    for figure in (coverage, distributions):
        figure.update_layout(
            template="plotly_white",
            font=dict(size=14, color="#172554"),
            colorway=["#2563eb", "#d46a20"],
        )
    return profiles, coverage, distributions


def market_notes(frame: pl.DataFrame) -> dict[str, str]:
    """Summarize the checks that inform Optiver joins, fallbacks, and transforms."""
    notes = {}
    clock = "seconds_in_bucket"
    stock_day = ["stock_id", "date_id"]
    if {*stock_day, clock} <= set(frame.columns):
        times = frame[clock].unique().sort().to_list()
        grid = frame.group_by(stock_day).agg(pl.len(), pl.col(clock).n_unique().alias("ticks"))
        complete = grid.filter((pl.col("len") == 55) & (pl.col("ticks") == 55)).height
        if times == list(range(0, 541, 10)) and complete == grid.height:
            possible = frame["stock_id"].n_unique() * frame["date_id"].n_unique()
            notes["profile"] = (
                f"All **{complete:,} observed stock-days** contain all 55 snapshots from "
                f"second 0 to 540. The full stock-by-day grid has **{possible - complete:,} "
                "absent pairs**. Keep lags within a stock and day and match on elapsed "
                "seconds. A shift within stock alone could pull a prior day's last snapshot "
                "into the start of the next session."
            )
            lag_unavailable = frame.filter(pl.col(clock) < 30).height
            notes["reuse"] = (
                "Use the original `(stock_id, date_id, seconds_in_bucket)` keys as a check "
                f"after joins. A left join to the same stock-day 30 seconds earlier should "
                f"preserve **{frame.height:,} rows** and leave **{lag_unavailable:,} rows** "
                "without a matching timestamp, all at seconds 0, 10, and 20. "
                "Count missing source values separately from those expected gaps."
            )

    if {clock, "near_price", "far_price"} <= set(frame.columns):
        near = pl.col("near_price").is_finite().fill_null(False)
        far = pl.col("far_price").is_finite().fill_null(False)
        early = frame.filter(pl.col(clock) < 300)
        late = frame.filter(pl.col(clock) >= 300)
        before_available = early.select((near | far).sum()).item()
        if early.height and late.height and before_available == 0:
            after = late.select(
                near.mean().alias("near"),
                far.mean().alias("far"),
                (near & far).sum().alias("both"),
            ).row(0, named=True)
            notes["coverage"] = (
                f"Both indicative prices are missing on all **{early.height:,} rows "
                f"before second 300**. From 300 onward, near price is available on "
                f"**{after['near']:.3%}** of rows and far price on **{after['far']:.2%}**. "
                f"Requiring both would keep only **{after['both'] / frame.height:.1%}** "
                "of the file and drop every early snapshot. Keep those gaps missing early "
                "and use the available order-book inputs."
            )

    if {"bid_size", "far_price", "wap"} <= set(frame.columns):
        bid_size = pl.col("bid_size").filter(pl.col("bid_size").is_finite())
        far = pl.col("far_price")
        far_valid = far.filter(far.is_finite())
        far_gap = ((far / pl.col("wap") - 1) * 10_000).abs()
        tail = frame.select(
            bid_size.median().alias("size_median"),
            bid_size.quantile(0.99, interpolation="linear").alias("size_p99"),
            far_valid.quantile(0.999, interpolation="linear").alias("far_p999"),
            far_valid.max().alias("far_max"),
            far_gap.filter((pl.col("wap") > 0) & far_gap.is_finite()).max().alias("max_gap"),
        ).row(0, named=True)
        if all(value is not None for value in tail.values()):
            notes["distribution"] = (
                f"Median bid size is **{tail['size_median']:,.0f} USD** and P99 is "
                f"**{tail['size_p99']:,.0f} USD**. Test `log1p(bid_size)` as a way to "
                "compress the upper tail while preserving zero. "
                f"`far_price` reaches **{tail['far_max']:.2f}** although P99.9 is "
                f"**{tail['far_p999']:.3f}**. The largest absolute far-to-WAP gap is "
                f"**{tail['max_gap']:,.0f} bps**, using `10,000 * abs(far_price / wap - 1)`. "
                "Inspect those rows before using an unbounded gap in a feature."
            )
    return notes


def render_page(
    profiles: list[Profile], count: int, source: str, fields: list[str], notes: dict[str, str]
) -> str:
    table = "\n".join(profile.table_row() for profile in profiles)
    exclusions = ""
    if fields:
        excluded = ", ".join(f"`{name}`" for name in fields)
        exclusions = f"The label and metadata fields excluded from this profile are {excluded}.\n"
    complete = sum(profile.valid == count for profile in profiles)
    least_complete = min(profiles, key=lambda profile: profile.valid)
    coverage = f"**{complete} of {len(profiles)} inputs** have a valid value on every row."
    if least_complete.valid != count:
        coverage += (
            f" The lowest coverage is `{least_complete.name}` "
            f"at **{least_complete.valid / count:.1%}**."
        )
    profile_note = notes.get(
        "profile",
        "Storage type and feature meaning are separate. Check which integers represent "
        "categories and which represent ordered measurements. Keep observed zeros distinct "
        "from missing values.",
    )
    coverage_note = notes.get(
        "coverage",
        "A derived feature can only use the values its inputs provide. Check how many rows "
        "remain usable when combining columns, and preserve missingness where it carries "
        "information about availability.",
    )
    distribution_note = notes.get(
        "distribution",
        "Use the plot for the shape of the bulk of the data and the table for the extremes. "
        "Inspect extreme values before setting clipping bounds or building ratios.",
    )
    reuse_note = notes.get(
        "reuse",
        "Compare row counts, data types, missingness, and ranges after joins or transformations.",
    )
    return f"""# {PAGE_TITLE}

[Project overview](Home.md) · [Competition and data](Competition-and-Data.md)

First-pass profile of **{len(profiles)} raw inputs across {count:,} rows** in `{source}`.
{exclusions}The same rules apply to every column based on its type and number of distinct values.

## Column profile

Missing includes blank cells and NaN (a missing numeric value). Infinite values are
counted separately. Valid counts, distinct counts, zeros, and numeric summaries use
values after those exclusions. P1, P50, and P99 are the 1st percentile, median, and
99th percentile. Values are in the units stored in the CSV.

| Column | Type | Valid | Missing | Infinite | Distinct | Zeros | Min / max | P1 / P50 / P99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
{table}

**What we learned.** {profile_note}

## How complete are the inputs?

{coverage}

![Missing and infinite value percentages for all inputs](assets/features/coverage.png)

Each bar uses all {count:,} rows as its denominator. Use the table for small counts
that are difficult to see on the shared scale.

```text
FOR each input column:
    missing = count(null or NaN)
    infinite = count(positive or negative infinity)
    plot both counts as percentages of all rows
```

**What we learned.** {coverage_note}

## What do the values look like?

![Small multiples showing a distribution for each input](assets/features/distributions.png)

Each panel has its own x-axis in the column's stored units. Its y-axis is the
percentage of that column's valid rows. For continuous values, the visible range
covers P1 to P99, so the bars can sum to less than 100%. The table includes the extremes.

```text
FOR each input column:
    keep nonblank, finite values
    IF integer with at most {MAX_INTEGER_LEVELS} distinct values
       OR other numeric type with at most {MAX_CATEGORIES} distinct values:
        count occurrences of each exact value
    ELSE IF numeric:
        count values in 30 equal-width bins from P1 to P99
        use min to max if the two percentiles coincide
    ELSE:
        count each category and show the {MAX_CATEGORIES} most frequent
    plot each count divided by the total number of valid values
```

**What we learned.** {distribution_note}

[Interactive Plotly report (download and open)](assets/features/index.html) ·
[Analysis source](../../analysis/feature_eda.py)

## Reproduce

```powershell
uv run --locked --group eda python -m analysis.feature_eda --data data/raw/train.csv
```

**How to reuse this.** {reuse_note}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--exclude", nargs="*", default=EXCLUDED, help="Fields outside X")
    args = parser.parse_args()
    # Scan the full file to infer types even when the initial rows have only missing entries.
    source = pl.scan_csv(args.data, infer_schema_length=None)
    columns = source.collect_schema().names()
    excluded = [column for column in args.exclude if column in columns]
    inputs = [column for column in columns if column not in excluded]
    if not inputs:
        raise ValueError("Expected at least one input column")
    context = ["date_id"] if "date_id" in columns and "date_id" not in inputs else []
    frame = source.select(*inputs, *context).collect()
    if frame.is_empty():
        raise ValueError("Expected at least one input row")
    profiles, coverage, distributions = make_figures(frame.select(inputs))
    notes = market_notes(frame)

    wiki = ROOT / "docs/wiki"
    output = wiki / "assets/features"
    output.mkdir(parents=True, exist_ok=True)
    pio.write_images(
        [coverage, distributions],
        [output / "coverage.png", output / "distributions.png"],
        scale=1.5,
    )
    parts = [
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{PAGE_TITLE}</title>',
        coverage.to_html(full_html=False, include_plotlyjs="cdn", div_id="feature-coverage"),
        distributions.to_html(
            full_html=False, include_plotlyjs=False, div_id="feature-distributions"
        ),
        "</html>",
    ]
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
    (wiki / "Feature-EDA.md").write_text(
        render_page(profiles, frame.height, args.data.name, excluded, notes),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Profiled {len(inputs)} inputs across {frame.height:,} rows.")


if __name__ == "__main__":
    main()
