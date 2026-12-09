"""Measure the 22 target research questions in the Optiver wiki."""

import argparse
import re
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
from plotly import io as pio

from analysis.target_questions_descriptive import descriptive, market_signals, quote_risk
from analysis.target_questions_validation import validate_signals

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["stock_id", "date_id", "seconds_in_bucket"]
DATA_FIELDS = [
    "target",
    "wap",
    "bid_price",
    "ask_price",
    "bid_size",
    "ask_size",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "matched_size",
    "reference_price",
    "near_price",
    "far_price",
]


def read_data(path: Path) -> pl.DataFrame:
    return (
        pl.scan_csv(path, schema_overrides=dict.fromkeys(DATA_FIELDS, pl.Float64))
        .select(*KEYS, *DATA_FIELDS)
        .with_columns(
            pl.when(pl.col(field).is_finite()).then(pl.col(field)).alias(field)
            for field in DATA_FIELDS
        )
        .collect()
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw/train.csv")
    args = parser.parse_args()
    frame = read_data(args.data)
    if frame.select(pl.struct(KEYS).is_duplicated().any()).item():
        raise ValueError("Expected one row per stock, day and second")
    print(f"Loaded {frame.height:,} rows", flush=True)

    output = ROOT / "docs/wiki/assets/target/questions"
    wiki = ROOT / "docs/wiki/Prediction-Target.md"
    output.mkdir(parents=True, exist_ok=True)
    answers: dict[int, str] = {}
    figures: dict[int, go.Figure] = {}

    def add(number: int, question: str, finding: str, method: str, figure: go.Figure) -> None:
        answers[number] = (
            f"### {number}. {question}\n\n{finding.strip()}\n\n"
            f"![{question}](assets/target/questions/q{number:02}.png)\n\n"
            f"```text\n{method.strip()}\n```\n"
        )
        figure.update_layout(
            template="plotly_white",
            width=970,
            height=420,
            margin=dict(l=86, r=figure.layout.margin.r or 46, t=95, b=128),
            font=dict(size=15, color="#172554"),
            title=dict(text=f"{number}. {question}", x=0.05, font=dict(size=19)),
            legend=dict(
                orientation="h",
                xref="container",
                yref="container",
                x=0.09,
                y=0.035,
                yanchor="bottom",
            ),
            colorway=["#2563eb", "#d46a20", "#258174", "#8056a5", "#64748b"],
        )
        figures[number] = figure
        print(f"Completed Q{number:02}", flush=True)

    descriptive(frame, add)
    market_signals(frame, add)
    validate_signals(frame, add)
    quote_risk(frame, add)
    keys = list(range(1, 23))
    if sorted(answers) != keys:
        raise RuntimeError("Expected answers to all 22 questions")
    pio.write_images(
        [figures[number] for number in keys],
        [str(output / f"q{number:02}.png") for number in keys],
        scale=1.5,
    )
    html = ['<!doctype html><meta charset="utf-8"><title>Optiver target research</title>']
    for number in keys:
        html.append(
            figures[number].to_html(
                full_html=False,
                include_plotlyjs="cdn" if number == 1 else False,
                config={"responsive": True},
                div_id=f"target-question-{number:02}",
            )
        )
    (output / "index.html").write_text("\n".join(html), encoding="utf-8")

    page = wiki.read_text(encoding="utf-8")
    start = "<!-- TARGET_QUESTIONS_START -->"
    end = "<!-- TARGET_QUESTIONS_END -->"
    introduction = """## 22 quantitative questions about the target

The descriptive questions use the official training file. We exclude invalid values
only from calculations that need those fields. The prediction questions hold out days
300-359, 360-419, and 420-480 in order. Each model learns from earlier days.
The fixed LightGBM experiments use 90 trees and a seeded 20% sample of earlier rows.
The median baselines use all earlier rows, and every experiment scores all eligible
later rows. These are exploratory validation periods within the competition training file.

A **markout** is the change from a quote to a later reference price. A **Brier score**
is the average squared error of a predicted event probability. A **bootstrap** repeats
an estimate on resampled observations to show how much it varies.

[Interactive figures (download and open in a browser)](assets/target/questions/index.html) ·
[Analysis entry point](../../analysis/target_questions.py)
"""
    content = introduction + "\n" + "\n".join(answers[number] for number in keys)
    if start in page:
        pattern = re.escape(start) + ".*?" + re.escape(end)
        page = re.sub(pattern, lambda _: f"{start}\n\n{content}\n{end}", page, flags=re.S)
    else:
        anchor = "\n## Reproduce\n"
        page = page.replace(anchor, f"\n{start}\n\n{content}\n{end}\n{anchor}", 1)
    wiki.write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
