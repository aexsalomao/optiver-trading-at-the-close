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


def render_page(profiles: list[Profile], count: int, source: str, fields: list[str]) -> str:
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
    names = {profile.name for profile in profiles}
    profile_note = (
        "Storage type and feature meaning are separate. Check which integers represent "
        "categories and which represent ordered measurements. Keep observed zeros distinct "
        "from missing values."
    )
    if {"stock_id", "imbalance_buy_sell_flag", "seconds_in_bucket"} <= names:
        profile_note = (
            "`stock_id` identifies a stock and `imbalance_buy_sell_flag` encodes a category. "
            "`seconds_in_bucket` measures elapsed time. Keep meaningful zeros, including "
            "second 0 and the no-imbalance flag."
        )
    coverage_note = (
        "A derived feature can only use the values its inputs provide. Check how many rows "
        "remain usable when combining columns, and preserve missingness where it carries "
        "information about availability."
    )
    if {"near_price", "far_price"} <= names:
        coverage_note = (
            "Keep price gaps missing when `near_price` or `far_price` is unavailable. "
            "A zero gap should mean the two observed prices are equal. Check coverage "
            "again after combining fields, since the plot counts each column separately."
        )
    distribution_note = (
        "Use the plot for the shape of the bulk of the data and the table for the extremes. "
        "Inspect extreme values before setting clipping bounds or building ratios."
    )
    if {"bid_size", "ask_size", "wap"} <= names:
        distribution_note += (
            " Quoted sizes have long right tails, so a log-scaled size is worth testing later. "
            "WAP clusters near 1 because prices are normalized."
        )
    return f"""# Feature EDA (X)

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

**How to reuse this.** Compare new extracts or feature tables with this profile.
Changes in row count, data type, missingness, or range give us specific checks to
run after a join or transformation.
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
    frame = source.select(inputs).collect()
    if frame.is_empty():
        raise ValueError("Expected at least one input row")
    profiles, coverage, distributions = make_figures(frame)

    wiki = ROOT / "docs/wiki"
    output = wiki / "assets/features"
    output.mkdir(parents=True, exist_ok=True)
    pio.write_images(
        [coverage, distributions],
        [output / "coverage.png", output / "distributions.png"],
        scale=1.5,
    )
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Feature EDA</title>',
        coverage.to_html(full_html=False, include_plotlyjs="cdn", div_id="feature-coverage"),
        distributions.to_html(
            full_html=False, include_plotlyjs=False, div_id="feature-distributions"
        ),
        "</html>",
    ]
    (output / "index.html").write_text("\n".join(parts), encoding="utf-8")
    (wiki / "Feature-EDA.md").write_text(
        render_page(profiles, frame.height, args.data.name, excluded),
        encoding="utf-8",
        newline="\n",
    )
    print(f"Profiled {frame.width} inputs across {frame.height:,} rows.")


if __name__ == "__main__":
    main()
