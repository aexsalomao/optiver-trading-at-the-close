"""Publish aggregate Optiver state distributions and matched forward comparisons."""

import json

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.auction_states import GROUPS, PRIMARY, STATES
from analysis.category_profiles import ASSETS
from analysis.feature_eda_categories import CLOCKS, OUTPUT
from analysis.feature_eda_deepdive import FOLDS

C = pl.col
COLORS = ("#055969", "#319581", "#9b5e16", "#7754a0")
ORDER = (
    "share_small",
    "share_side",
    "share_large",
    "side_age",
    "side_age_long",
    "pressure_soft",
    "pressure_side",
    "pressure_hard",
    "pressure_q3",
    "pressure_q5",
    "pressure_w5",
    "pressure_q10",
    "depth_pair",
    "depth_pair_wide",
    "wap_small",
    "wap_step",
    "wap_large",
    "far_500",
    "far_tail",
    "far_2000",
    "match_band",
    "match_wide",
    "rank_side",
    "rank_outer",
    "cluster_6",
    "cluster_12",
    "leaf_3",
    "leaf_4",
)


def labels(name: str, codes: list[int]) -> list[str]:
    side = ["Sell", "Flat", "Buy"]
    if name == "side_switch":
        return ["Start" if c == 0 else f"{side[(c - 1) // 3]} → {side[(c - 1) % 3]}" for c in codes]
    if name == "pressure_side":
        return [f"{['Ask', 'Even', 'Bid'][(c - 1) // 3]} / {side[(c - 1) % 3]}" for c in codes]
    if name in ("near_touch", "ref_touch"):
        return [["Missing", "Below", "On bid", "Inside", "On ask", "Above"][c] for c in codes]
    if name == "publication":
        return [["", "Early", "Neither", "Far only", "Near only", "Both"][c] for c in codes]
    return [f"Code {c}" for c in codes]


def explorer() -> None:
    cells = pl.read_csv(ASSETS / "cells.csv").filter(C("method") == "state", C("valid_n") > 0)
    figure = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.085,
        row_heights=[0.28, 0.36, 0.36],
        subplot_titles=("Validation share", "Median target", "Median residual after wide LightGBM"),
    )
    options = []
    names = [
        "side_switch",
        "pressure_side",
        *(s for s in STATES if s not in {"side_switch", "pressure_side"}),
    ]
    for name in names:
        start_index = len(figure.data)
        for start, color in zip(FOLDS, COLORS, strict=True):
            f = cells.filter(C("feature") == name, C("start") == start).sort("code")
            x = labels(name, f["code"].to_list())
            for row, key in enumerate(("frequency", "median", "resid_med"), start=1):
                trace = go.Bar() if row == 1 else go.Scatter(mode="markers", marker_size=10)
                trace.update(
                    x=x,
                    y=f[key].to_list(),
                    name=f"{start}-{start + 29}",
                    marker_color=color,
                    showlegend=row == 1,
                    legendgroup=str(start),
                    visible=name == names[0],
                    customdata=f.select(
                        "valid_n", "train_n", "p10", "p90", "tail20", "days"
                    ).rows(),
                    hovertemplate=(
                        "%{x} · %{y:.4f}<br>%{customdata[0]:,} validation rows"
                        " on %{customdata[5]} days<br>%{customdata[1]:,} training rows"
                        "<br>Target P10 / P90  %{customdata[2]:.2f} / %{customdata[3]:.2f} bps"
                        "<br>Beyond ±20 bps  %{customdata[4]:.2%}<extra>%{fullData.name}</extra>"
                    ),
                )
                figure.add_trace(trace, row=row, col=1)
        options.append(
            dict(
                label=name,
                method="update",
                args=[
                    {
                        "visible": [
                            start_index <= i < len(figure.data) for i in range(len(names) * 12)
                        ]
                    },
                    {"title.text": f"Auction states  /  {name}"},
                ],
            )
        )
    figure.update_layout(
        template="plotly_white",
        title={"text": "Auction states  /  side_switch", "x": 0.025},
        barmode="group",
        height=775,
        width=1110,
        margin={"t": 120, "b": 82, "l": 85, "r": 40},
        legend={"orientation": "h", "y": 1.095, "x": 0.0},
        updatemenus=[dict(buttons=options, x=1, xanchor="right", y=1.12, yanchor="top")],
    )
    figure.update_yaxes(tickformat=".0%", row=1, col=1)
    for row in (2, 3):
        figure.update_yaxes(title="bps", zerolinecolor="#8c999f", row=row, col=1)
    figure.update_xaxes(type="category", tickangle=-20, row=3, col=1)
    figure.write_html(str(ASSETS / "states.html"), include_plotlyjs="cdn")
    figure.layout.updatemenus = ()
    figure.write_image(str(ASSETS / "states.png"), scale=1.4)


def refits() -> pl.DataFrame:
    records = []
    for engine in ("lightgbm", "clock", "catboost", "catboost_2027"):
        scores = json.loads((OUTPUT / engine / "scores.json").read_text(encoding="utf-8"))
        for name, stats in scores.items():
            records.append(
                {
                    "model": engine,
                    "feature": name,
                    "mae": stats["mae"],
                    **dict(zip((f"gain_{s}" for s in FOLDS), stats["fold_gains"], strict=True)),
                    "gain": stats["gain"],
                    "lo": stats["interval"][0],
                    "hi": stats["interval"][1],
                    "early": stats["early_gain"],
                    "late": stats["late_gain"],
                }
            )
    frame = pl.DataFrame(records)
    frame.write_csv(ASSETS / "refits.csv", float_precision=8)
    return frame


def catalogue(frame: pl.DataFrame) -> None:
    """One row per state including sparsity, frequency drift and the two controls."""
    screen = pl.read_csv(ASSETS / "screen.csv").filter(C("method") == "state")
    cells = pl.read_csv(ASSETS / "cells.csv").filter(C("method") == "state")
    correction = pl.read_csv(ASSETS / "calibration.csv").filter(C("method") == "state")
    features = screen.group_by("feature", maintain_order=True).agg(
        C("levels").min().alias("min_levels"),
        C("levels").max().alias("max_levels"),
        C("min_count").min().alias("min_valid_cell"),
        C("unsupported").sum(),
        C("tv").max().alias("max_tv"),
        C("med_range").mean().alias("mean_median_span"),
        C("train_gain").mean().alias("train_lookup"),
        (C("gain") > 0).sum().alias("lookup_wins"),
        ((C("gain") * C("rows")).sum() / C("rows").sum()).alias("forward_lookup"),
    )
    lookup = cells.group_by("feature").agg(
        C("train_n").min().alias("min_train_cell"),
        C("days").filter(C("valid_n") > 0).min().alias("min_days"),
    )
    additions = frame.filter(C("model") == "lightgbm").select(
        "feature",
        C("gain").alias("refit_gain"),
        "lo",
        "hi",
        pl.sum_horizontal(C(f"gain_{start}") > 0 for start in FOLDS).alias("refit_wins"),
    )
    results = (
        features.join(lookup, on="feature", validate="1:1")
        .join(additions, on="feature", validate="1:1")
        .join(
            correction.select("feature", C("gain").alias("correction_gain"), "vs_forecast"),
            on="feature",
            validate="1:1",
        )
        .sort("refit_gain", descending=True)
    )
    if results.height != len(STATES):
        raise ValueError("A state is missing from the results.")
    results.write_csv(ASSETS / "catalogue.csv", float_precision=8)


def heatmap(frame: pl.DataFrame) -> None:
    use = frame.filter(C("feature").is_in([*PRIMARY, *GROUPS, "all_primary", *CLOCKS]))
    prefixes = {
        "lightgbm": "",
        "clock": "",
        "catboost": "Cat 2026 · ",
        "catboost_2027": "Cat 2027 · ",
    }
    names = [prefixes[engine] + name for engine, name in use.select("model", "feature").rows()]
    columns = [*(f"gain_{s}" for s in FOLDS), "early", "late", "gain"]
    values = use.select(columns)
    limit = values.select(pl.max_horizontal(pl.all().abs()).max()).item()
    figure = go.Figure(
        go.Heatmap(
            x=[*(f"{s}-{s + 29}" for s in FOLDS), "< 300 s", "≥ 300 s", "Pooled"],
            y=names,
            z=values.rows(),
            zmin=-limit,
            zmax=limit,
            colorscale=[[0, "#ac3c4c"], [0.5, "#f7f6f1"], [1, "#00786b"]],
            texttemplate="%{z:+.5f}",
            textfont={"size": 12},
            xgap=2,
            ygap=2,
            colorbar={"title": "Gain (bps)", "len": 0.6},
            hovertemplate="%{y}  ·  %{x}<br>Gain %{z:+.6f} bps<extra></extra>",
        )
    )
    figure.update_layout(
        title="MAE gain from adding categorical states to each wide model",
        height=1240,
        width=1160,
        template="plotly_white",
        margin={"l": 205, "r": 100, "b": 55, "t": 85},
    )
    figure.update_xaxes(side="top")
    figure.update_yaxes(autorange="reversed")
    figure.write_html(str(ASSETS / "refits.html"), include_plotlyjs="cdn")
    figure.write_image(str(ASSETS / "refits.png"), scale=1.35)


def sensitivity(frame: pl.DataFrame) -> None:
    screen = pl.read_csv(ASSETS / "screen.csv").filter(C("method") == "state")
    marginal = screen.group_by("feature").agg(
        ((C("gain") * C("rows")).sum() / C("rows").sum()).alias("standalone")
    )
    data = (
        pl.DataFrame({"feature": ORDER})
        .join(marginal, on="feature", maintain_order="left")
        .join(frame.filter(C("model") == "lightgbm"), on="feature", maintain_order="left")
    )
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=("Lookup vs constant", "Refit vs wide LightGBM"),
    )
    for i, key in enumerate(("standalone", "gain"), 1):
        trace = go.Scatter(
            y=data["feature"].to_list(),
            x=data[key].to_list(),
            mode="markers",
            marker={"color": COLORS[i - 1], "size": 9},
            hovertemplate="%{y}<br>%{x:+.6f} bps<extra></extra>",
        )
        if i == 2:
            trace.update(
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=(data["hi"] - data[key]).to_list(),
                    arrayminus=(data[key] - data["lo"]).to_list(),
                    color="#94aca9",
                )
            )
        figure.add_trace(trace, row=1, col=i)
        figure.add_vline(x=0, line_width=1, line_color="#889495", row=1, col=i)
    figure.update_layout(
        template="plotly_white",
        showlegend=False,
        title="Does changing the boundary change the decision?",
        width=1100,
        height=935,
        margin={"l": 165, "r": 55, "t": 103, "b": 65},
    )
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(title="MAE gain (bps)")
    figure.write_html(str(ASSETS / "sensitivity.html"), include_plotlyjs="cdn")
    figure.write_image(str(ASSETS / "sensitivity.png"), scale=1.35)


def transitions() -> None:
    data = pl.read_csv(ASSETS / "transitions.csv").with_columns(
        C("name").str.split("_").list.first().alias("event"),
        C("name").str.split("_").list.last().cast(pl.Float64).alias("size"),
    )
    figure = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.065,
        subplot_titles=("Wide LightGBM", "Wide CatBoost"),
    )
    events = ("flip", "enter", "exit", "changed")
    names = ("Direct flip", "From neutral", "To neutral", "Any change")
    for col, model in enumerate(("lightgbm", "catboost"), 1):
        for event, label, color in zip(events, names, COLORS, strict=True):
            f = data.filter(C("model") == model, C("event") == event).sort("size")
            figure.add_trace(
                go.Scatter(
                    x=f["size"].to_list(),
                    y=(1000 * f["gain"]).to_list(),
                    name=label,
                    legendgroup=event,
                    showlegend=col == 1,
                    mode="markers+lines",
                    line_color=color,
                    marker_size=9,
                    customdata=f.select("events", "event_gain", "positive_days").rows(),
                    hovertemplate=(
                        "%{x} bps · gain %{y:+.3f} thousandths of a bp"
                        "<br>%{customdata[0]:,} events · gain %{customdata[1]:+.5f} bps per event"
                        "<br>%{customdata[2]} positive days<extra>%{fullData.name}</extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        figure.add_hline(y=0, line_color="#607482", line_width=1, row=1, col=col)
    figure.update_xaxes(title="Signed correction magnitude (bps)", tickvals=[0.25, 0.5, 1.0])
    figure.update_yaxes(title="All-row MAE gain (0.001 bps)", row=1, col=1)
    figure.update_layout(
        title={
            "text": "A small correction on transitions to neutral helped both models",
            "y": 0.96,
        },
        template="plotly_white",
        width=1040,
        height=540,
        margin={"t": 123, "l": 92, "b": 65, "r": 40},
        legend={"orientation": "h", "y": 1.12, "yanchor": "bottom", "x": 0.02},
    )
    figure.write_html(str(ASSETS / "transitions.html"), include_plotlyjs="cdn")
    figure.write_image(str(ASSETS / "transitions.png"), scale=1.35)


if __name__ == "__main__":
    explorer()
    transitions()
    scores = refits()
    catalogue(scores)
    heatmap(scores)
    sensitivity(scores)
