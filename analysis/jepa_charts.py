"""Render the JEPA wiki from aggregate evidence only. No model or competition data needed."""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

PUBLIC = Path("docs/wiki/assets/jepa")
INK, TEAL, RED, BLUE, GOLD, GRAY = (
    "#142f45",
    "#007364",
    "#ad4329",
    "#3665ae",
    "#a8630d",
    "#566b81",
)
STARTS = (330, 360, 390, 420)
DATES = [f"{s}-{s + 29}" for s in STARTS]
TCN = {
    "future": "60 s",
    "raw": "Direct raw forecast",
    "shuffle": "Rotated stocks",
    "fast": "10 s",
    "mid": "30 s",
    "multi": "10 + 30 + 60 s",
    "release": "Release at 300",
    "placebo": "Placebo at 240",
    "views": "Book ↔ auction",
    "masked": "Prices ↔ sizes / side",
    "relative": "Relative state",
}
BACKBONES = {
    "13_tcn": "TCN · 13",
    "13_transformer": "Attention · 13",
    "13_graph": "Graph · 13",
    "13_auction": "Auction · 13",
    "101_tcn": "TCN · 101",
    "1384_tcn": "TCN · 1,384",
}
NAMES = {
    **{f"13_tcn_{k}": "TCN · " + label for k, label in TCN.items()},
    "13_graph_future": "Graph · 60 s",
    "13_graph_peer": "Graph · masked stocks",
    "13_auction_future": "Auction · 60 s",
    "13_auction_hierarchy": "Auction · hierarchy",
    "13_transformer_future": "Attention · 60 s",
    "101_tcn_future": "101 fields · 60 s",
    "1384_tcn_future": "1,384 fields · 60 s",
}
SCALE = [[0, "#df8468"], [0.25, "#f7cdbf"], [0.5, "#f6f8fa"], [0.75, "#b2dfd6"], [1, "#56b5a4"]]


def read(name: str) -> pl.DataFrame:
    return pl.read_csv(PUBLIC / f"{name}.csv", infer_schema_length=None)


def title(
    fig: go.Figure,
    heading: str,
    sub: str,
    height: int = 520,
    left: int = 90,
    bottom: int = 92,
    top: int = 125,
) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        width=1130,
        height=height,
        font=dict(family="Segoe UI, Arial", size=14, color=INK),
        title=dict(
            text=f"<b>{heading}</b><br><span style='color:{GRAY};font-size:15px'>{sub}</span>",
            x=0.035,
            y=1 - 28 / height,
            xanchor="left",
            yanchor="top",
            font_size=24,
        ),
        margin=dict(t=top, l=left, r=54, b=bottom),
        legend=dict(orientation="h", x=0, y=-0.19, xanchor="left", yanchor="top", font_size=14),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(gridcolor="#e5edf5", zerolinecolor="#b2c1d0", automargin=True)
    fig.update_yaxes(gridcolor="#e5edf5", zerolinecolor="#b2c1d0", automargin=True)
    return fig


def duo(first: str, second: str, gap: float = 0.115) -> go.Figure:
    return make_subplots(rows=1, cols=2, horizontal_spacing=gap, subplot_titles=[first, second])


def windows() -> go.Figure:
    fig = go.Figure()
    for offset, span, color, text in [(-120, 120, BLUE, "Training"), (0, 30, TEAL, "Forward")]:
        starts = np.array(STARTS) + offset
        fig.add_trace(
            go.Bar(
                name=text,
                y=[f"Origin {i}" for i in STARTS],
                x=[span] * 4,
                base=starts,
                orientation="h",
                marker_color=color,
                width=0.55,
                text=[f"<b>{s}-{s + span - 1}</b>" for s in starts],
                textposition="inside",
                insidetextanchor="middle",
                textfont_color="white",
                hovertemplate="%{y}   %{text}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(barmode="overlay", showlegend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[207, 453], tickvals=list(range(210, 451, 30)), title="Date ID")
    return title(
        fig,
        "Each model learns on the previous 120 dates",
        "Blue spans pretraining and supervision. Green marks the next 30 dates. The "
        "four forward windows do not overlap.",
        414,
        125,
        73,
        107,
    )


def timing() -> go.Figure:
    fig = go.Figure()
    rows = [
        ("60-second target", 270, [330], BLUE),
        ("Multiple horizons", 270, [280, 300, 330], BLUE),
        ("Pre-release origin", 270, [300], BLUE),
        ("Same-tick hidden view", 270, [270], GOLD),
        ("Matured surprise", 210, [270], TEAL),
    ]
    fig.add_vrect(x0=270, x1=341, line_width=0, fillcolor="#eff3fa", layer="below")
    fig.add_vline(x=270, line_width=2, line_dash="dot", line_color=INK)
    for n, (label, src, targets, color) in enumerate(rows):
        fig.add_trace(
            go.Scatter(
                x=[src, *targets],
                y=[n] * (len(targets) + 1),
                name=label,
                mode="lines+markers",
                line=dict(width=3, color=color),
                showlegend=False,
                marker=dict(
                    size=[13] + [14] * len(targets),
                    color=[INK] + [color] * len(targets),
                    symbol=["circle"] + ["diamond"] * len(targets),
                ),
                hovertemplate="%{x} s<extra>%{fullData.name}</extra>",
            )
        )
        for t in sorted(set([*targets, src])):
            fig.add_annotation(
                x=t,
                y=n,
                text=f"<b>{t}</b>",
                yshift=20,
                showarrow=False,
                font_color=INK if t == src else color,
            )
    fig.update_xaxes(title="Seconds in bucket", range=[198, 341], tick0=210, dtick=15)
    fig.update_yaxes(range=[4.6, -0.7], tickvals=list(range(5)), ticktext=[r[0] for r in rows])
    return title(
        fig,
        "At second 270, which prediction errors can we observe?",
        "Circles mark origins. Diamonds mark target observations. Shaded times are "
        "still in the future. The dotted line is now.",
        489,
        205,
        74,
        108,
    )


def heat(
    fig: go.Figure,
    z: np.ndarray,
    columns: list[str],
    rows: list[str],
    span: float,
    digits: int = 2,
    col: int = 1,
) -> None:
    fig.add_trace(
        go.Heatmap(
            x=columns,
            y=rows,
            z=z,
            colorscale=SCALE,
            zmin=-span,
            zmax=span,
            texttemplate="%{z:+." + str(digits) + "f}",
            textfont=dict(size=14, color=INK),
            xgap=2,
            ygap=2,
            hovertemplate="%{y}<br>%{x}   %{z:+.5f}<extra></extra>",
            showscale=False,
        ),
        1,
        col,
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=col)
    fig.update_xaxes(side="top", showgrid=False, row=1, col=col)


def gains() -> go.Figure:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.68, 0.32], horizontal_spacing=0.035)
    d = read("folds").sort("start")
    summary = read("summary")
    rows = list(NAMES.values())
    all_folds = np.stack([d.filter(pl.col("arm") == k)["gain"].to_numpy() for k in NAMES])
    pooled = np.array(
        [summary.filter(pl.col("arm") == k).select("gain", "vs_long").row(0) for k in NAMES]
    )
    heat(fig, all_folds * 1000, DATES, rows, 6)
    heat(fig, pooled * 1000, ["Pooled vs S4", "Pooled vs S8"], rows, 6, col=2)
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    return title(
        fig,
        "Does pretraining improve forward MAE?",
        "Gains in thousandths of a bp. Each window compares with four supervised "
        "epochs (S4). Color saturates at ±6. Green favors pretraining.",
        803,
        228,
        36,
        129,
    )


def panels() -> go.Figure:
    fig = duo("Pooled MAE in bp", "Mean training seconds per window", 0.1)
    summary = read("summary")
    cost = read("fits").group_by("arm").agg(pl.col("total_seconds").mean())
    y = list(BACKBONES.values())
    for task, label, color, shift in [
        ("scratch", "S4", GRAY, -0.18),
        ("future", "60 s JEPA + S4", TEAL, 0),
        ("long", "S8", BLUE, 0.18),
    ]:
        keys = [k + "_" + task for k in BACKBONES]
        for j, (source, feature) in enumerate([(summary, "mae"), (cost, "total_seconds")], 1):
            x = [source.filter(pl.col("arm") == k)[feature][0] for k in keys]
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=np.arange(len(y)) + shift,
                    mode="markers",
                    name=label,
                    marker=dict(color=color, size=11),
                    showlegend=j == 1,
                    legendgroup=task,
                    text=y,
                    hovertemplate="%{text}   %{x:.5f}<extra>%{fullData.name}</extra>",
                ),
                1,
                j,
            )
    fig.update_yaxes(
        tickvals=list(range(len(y))), ticktext=y, range=[len(y) - 0.5, -0.5], showgrid=True
    )
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_xaxes(type="log", tickvals=[2, 5, 10, 20, 50, 100], row=1, col=2)
    return title(
        fig,
        "Model choice and training cost",
        "One seed. Lower is better on both axes. The time axis is logarithmic. "
        "Elapsed times include concurrent work and exclude data preparation.",
        522,
        163,
        103,
        144,
    )


def probes() -> go.Figure:
    fig = duo("Current raw snapshot", "Snapshot plus economic history", 0.09)
    fields = ["auction_delta", "book_delta", "logspread_delta", "wap_return"]
    tasks = ["scratch", "future", "raw", "shuffle", "multi", "views"]
    labels = ["Random", "60 s JEPA", "Direct raw", "Rotated", "Multi-horizon", "Cross-view"]
    for c, file in enumerate(("probes", "history"), 1):
        tab = (
            read(file)
            .filter(pl.col("slice") == "all")
            .group_by("task", "field")
            .agg((1 - pl.col("state_sse").sum() / pl.col("base_sse").sum()).alias("delta"))
        )
        gain = np.array(
            [
                [
                    tab.filter(pl.col("task") == task, pl.col("field") == k)["delta"][0]
                    for k in fields
                ]
                for task in tasks
            ]
        )
        heat(
            fig,
            100 * gain,
            ["Auction", "Book", "Spread", "WAP"],
            labels,
            2.5 if c == 1 else 1,
            3,
            c,
        )
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.layout.annotations[0].y = 1.15
    fig.layout.annotations[1].y = 1.15
    return title(
        fig,
        "What can a linear readout extract from the frozen state?",
        "Reduction in forward squared error (%). Green favors adding the state. "
        "Each panel has its own color scale. Outcomes are 60-second changes.",
        490,
        145,
        39,
        168,
    )


def geometry() -> go.Figure:
    fig = duo("Effective rank out of 32 channels", "Skill over the teacher's current state", 0.15)
    choices = ["scratch", "future", "multi", "shuffle", "relative", "views"]
    names = ["Random", "60 s", "Multi", "Rotated", "Relative", "Views"]
    raw = read("geometry")
    d = raw.group_by("task").agg(pl.col("rank", "residual_rank").mean())
    for k, name, color in (
        ("rank", "All variation", BLUE),
        ("residual_rank", "Stock and tick removed", TEAL),
    ):
        fig.add_trace(
            go.Bar(
                x=names,
                y=[d.filter(pl.col("task") == v)[k][0] for v in choices],
                name=name,
                marker_color=color,
                hovertemplate="%{x}   %{y:.2f}<extra>%{fullData.name}</extra>",
            ),
            1,
            1,
        )
    for task, name, color in [
        ("future", "60 s", TEAL),
        ("multi", "Multi", BLUE),
        ("shuffle", "Rotated", RED),
    ]:
        a = raw.filter(pl.col("task") == task).sort("start")
        fig.add_trace(
            go.Scatter(
                x=DATES,
                y=a["skill"],
                mode="lines+markers",
                name=name,
                line_color=color,
                marker_size=9,
                hovertemplate="%{x}   %{y:.2%}<extra>%{fullData.name}</extra>",
            ),
            1,
            2,
        )
    fig.update_yaxes(tickformat=".0%", row=1, col=2)
    fig.update_xaxes(tickangle=-22, row=1, col=1)
    return title(
        fig,
        "Variation in the representation and prediction of its future state",
        "Left shows mean rank across windows. Right compares forecasts to "
        "persistence for the same teacher at 60 seconds. Higher skill is better.",
        540,
        70,
        130,
        139,
    ).update_layout(legend_y=-0.29)


def surprise() -> go.Figure:
    fig = duo(
        "Mean average precision across windows",
        "Precision above the training 99th percentile",
        0.11,
    )
    data = read("surprise").filter(pl.col("phase") == "all")
    for col in (1, 2):
        for rule, label, color in (
            ("level", "Level", BLUE),
            ("relative", "Stock and tick adjusted", TEAL),
        ):
            scores = []
            for k in ("latent_error", "latent_move", "last_move"):
                v = data.filter(pl.col("signal") == k, pl.col("transform") == rule)
                val = (
                    v["ap"].mean()
                    if col == 1
                    else float(v["hits"].sum()) / float(v["flagged"].sum())
                )
                scores.append(val)
            fig.add_trace(
                go.Bar(
                    x=["Forecast error", "Latent change", "WAP move"],
                    y=scores,
                    texttemplate="%{y:.1%}",
                    textposition="outside",
                    cliponaxis=False,
                    name=label,
                    legendgroup=rule,
                    showlegend=col == 1,
                    marker_color=color,
                ),
                1,
                col,
            )
        rate = float((data["rate"] * data["n"]).sum()) / float(data["n"].sum())
        fig.add_hline(y=rate, line_dash="dot", line_color=INK, row=1, col=col)
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    return title(
        fig,
        "Can a surprise observed now flag the next large relative move?",
        "Event threshold is |target| > 20 bp. Dotted lines show prevalence. WAP "
        "uses the last 10 seconds. Alert precision pools all flagged rows.",
        511,
        77,
        100,
        149,
    )


def allocation() -> go.Figure:
    fig = duo("Gain over the incumbent", "Gain over the same 10% allocation to S8", 0.09)
    tab = read("bands")
    arms = [
        *(k + "_future" for k in BACKBONES),
        "13_tcn_multi",
        "13_tcn_views",
        "13_auction_hierarchy",
    ]
    names = [NAMES[k] for k in arms]
    for j, k in enumerate(("blend_gain", "blend_long"), 1):
        a = tab.filter(pl.col("metric") == k)
        values = (
            np.array(
                [
                    a.filter(pl.col("arm") == key).select("gain", "lower", "upper").row(0)
                    for key in arms
                ]
            )
            * 1000
        )
        x, lo, hi = values.T
        color = TEAL if j == 1 else BLUE
        fig.add_trace(
            go.Scatter(
                x=x,
                y=names,
                mode="markers",
                marker=dict(size=9, color=color),
                error_x=dict(
                    type="data", array=hi - x, arrayminus=x - lo, color=color, thickness=1.6
                ),
                showlegend=False,
                hovertemplate="%{y}<br>%{x:+.4f}<extra></extra>",
            ),
            1,
            j,
        )
        fig.add_vline(x=0, line_color=INK, line_dash="dot", row=1, col=j)
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    return title(
        fig,
        "Does a 10% allocation earn its place in the existing ensemble?",
        "Gain in thousandths of a bp. Positive favors JEPA. Approximate 95% bands "
        "adjust for 18 alternatives separately for each comparison.",
        552,
        210,
        48,
        152,
    )


def transfer() -> go.Figure:
    fig = duo("MAE gain by forward window", "Cumulative error saved over 120 dates", 0.11)
    daily = read("tree_days")
    for k, label, color in [("future", "101 + JEPA", TEAL), ("random", "101 + random", BLUE)]:
        delta = (daily["base"] - daily[k]).to_numpy()
        gain = delta.reshape(-1, 30).sum(1) * 1000 / daily["n"].to_numpy().reshape(-1, 30).sum(1)
        fig.add_trace(
            go.Bar(
                x=DATES,
                y=gain,
                marker_color=color,
                name=label,
                legendgroup=k,
                hovertemplate="%{x}   %{y:+.4f}<extra>%{fullData.name}</extra>",
            ),
            1,
            1,
        )
        fig.add_trace(
            go.Scatter(
                x=daily["date"],
                y=delta.cumsum(),
                mode="lines",
                name=label,
                showlegend=False,
                legendgroup=k,
                line_color=color,
            ),
            1,
            2,
        )
    fig.update_yaxes(title="Thousandths of a bp", row=1, col=1)
    fig.update_yaxes(title="Sum of differences, bp", row=1, col=2)
    fig.update_xaxes(tickvals=[330, 360, 390, 420, 449], row=1, col=2)
    for x in STARTS[1:]:
        fig.add_vline(x=x - 0.5, line_color="#93a6b7", line_dash="dot", row=1, col=2)
    return title(
        fig,
        "Do 32 frozen features help the 101-field CatBoost model?",
        "Both additions use the same history and network. Positive values favor the "
        "added features. The dotted lines separate forward windows.",
        505,
        90,
        100,
        142,
    )


def slices() -> go.Figure:
    fig = make_subplots(rows=1, cols=1)
    d = read("summary")
    keys = [
        "13_tcn_future",
        "13_tcn_release",
        "13_tcn_placebo",
        "13_tcn_multi",
        "13_graph_peer",
        "13_auction_hierarchy",
        "13_tcn_relative",
        "101_tcn_future",
        "1384_tcn_future",
    ]
    values = np.array(
        [
            d.filter(pl.col("arm") == k).select("gain", "release", "late", "tail").row(0)
            for k in keys
        ]
    )
    heat(
        fig,
        1000 * values,
        ["All scored rows", "240-290 s", "490-540 s", "Past P99 exceeded"],
        [NAMES[k] for k in keys],
        12,
    )
    return title(
        fig,
        "Does a pooled gain survive the auction phase and the tail?",
        "MAE gain over S4 within each slice, in thousandths of a bp. Tail uses each "
        "training window's P99 of |target|. Color saturates at ±12.",
        540,
        224,
        40,
        132,
    )


def clock() -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13, row_heights=[0.63, 0.37]
    )
    d = (
        read("clock")
        .group_by("second", "signal", "transform")
        .agg(pl.col("flagged", "hits", "events", "n").sum())
        .sort("second")
    )
    for signal, transform, label, color in (
        ("latent_error", "level", "Latent forecast error", TEAL),
        ("latent_error", "relative", "Adjusted error", BLUE),
        ("last_move", "level", "Last WAP move", GOLD),
    ):
        a = d.filter(pl.col("signal") == signal, pl.col("transform") == transform)
        fig.add_trace(
            go.Scatter(
                x=a["second"],
                y=a["flagged"] / a["n"],
                name=label,
                line=dict(width=2.75, color=color),
                mode="lines+markers",
                marker_size=5,
                hovertemplate="%{x} s   %{y:.2%}<extra>%{fullData.name}</extra>",
            ),
            1,
            1,
        )
    base = d.filter(pl.col("signal") == "latent_error", pl.col("transform") == "level")
    fig.add_trace(
        go.Bar(
            x=base["second"],
            y=base["events"] / base["n"],
            name="Event prevalence",
            marker_color="#7590a5",
            hovertemplate="%{x} s   %{y:.2%}<extra>%{fullData.name}</extra>",
            showlegend=False,
        ),
        2,
        1,
    )
    fig.add_hline(y=0.01, line_color=GRAY, line_dash="dot", row=1, col=1)
    fig.add_vline(x=300, line_dash="dot", line_color=INK)
    fig.update_yaxes(title="Alert fraction", tickformat=".1%", row=1, col=1)
    fig.update_yaxes(title="Event fraction", tickformat=".1%", row=2, col=1)
    fig.update_xaxes(tickvals=list(range(60, 541, 30)), range=[52, 548])
    fig.update_xaxes(title="Seconds in bucket", row=2, col=1)
    return title(
        fig,
        "Does the alert follow the auction clock?",
        "Each detector has its own historical 99th percentile. The lower panel shows "
        "future |target| > 20 bp. Vertical line marks second 300.",
        615,
        110,
        127,
        104,
    ).update_layout(legend_y=-0.215)


def pipeline() -> go.Figure:
    fig = go.Figure()
    fig.update_xaxes(visible=False, range=[0, 106], fixedrange=True)
    fig.update_yaxes(visible=False, range=[0, 50], fixedrange=True)

    def box(x: float, y: float, label: str, sub: str, color: str, fill: str) -> None:
        fig.add_shape(
            type="rect",
            x0=x - 11,
            x1=x + 11,
            y0=y - 4.8,
            y1=y + 4.8,
            line=dict(color=color, width=1.3),
            fillcolor=fill,
        )
        fig.add_annotation(
            x=x,
            y=y,
            text=f"<b>{label}</b><br>{sub}",
            showarrow=False,
            xanchor="center",
            yanchor="middle",
            font_size=15,
            font_color=color,
        )

    def arrow(a: float, b: float, x: float, y: float, color: str) -> None:
        fig.add_annotation(
            x=x,
            y=y,
            ax=a,
            ay=b,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            arrowcolor=color,
            arrowhead=2,
            arrowsize=1.1,
            arrowwidth=1.9,
            showarrow=True,
            text="",
        )

    box(12, 27, "Context", "History through t", BLUE, "#edf3fb")
    box(39, 27, "Online encoder", "Stem + context", BLUE, "#edf3fb")
    box(66, 27, "Predictor", "State + horizon", BLUE, "#edf3fb")
    box(93, 27, "Latent loss", "Squared error", BLUE, "#edf3fb")
    for i in [12, 39, 66]:
        arrow(i + 11, 27, i + 16, 27, BLUE)
    box(12, 7, "Withheld view", "Snapshot at t + h", GOLD, "#fff6e9")
    box(39, 7, "Teacher stem", "Moving average", GOLD, "#fff6e9")
    box(66, 7, "Target state", "Stop gradient", GOLD, "#fff6e9")
    arrow(23, 7, 28, 7, GOLD)
    arrow(50, 7, 55, 7, GOLD)
    arrow(39, 22.2, 39, 11.8, GOLD)
    fig.add_annotation(x=40, y=17, text="EMA", xanchor="left", showarrow=False, font_color=GOLD)
    fig.add_shape(type="line", x0=77, x1=93, y0=7, y1=7, line=dict(color=GOLD, width=1.9))
    arrow(93, 7, 93, 22.2, GOLD)
    box(39, 44, "Context state", "32 channels", TEAL, "#e9f6f3")
    box(66, 44, "Frozen features", "Tree or ridge", TEAL, "#e9f6f3")
    box(93, 44, "Fine-tuning", "Encoder + head", TEAL, "#e9f6f3")
    arrow(39, 31.8, 39, 39.2, TEAL)
    arrow(50, 44, 55, 44, TEAL)
    fig.add_annotation(x=79.5, y=44, text="or", showarrow=False, font_color=TEAL)
    fig.add_annotation(
        x=12, y=44, text="<b>After pretraining</b>", showarrow=False, font_size=16, font_color=TEAL
    )
    return title(
        fig,
        "One training objective, two ways to reuse the encoder",
        "Blue learns to predict the hidden view. Gold supplies its target. Green shows "
        "the downstream paths that can run with current information.",
        590,
        38,
        30,
        114,
    )


def render(names: list[str]) -> None:
    catalog = {
        "timing": timing,
        "windows": windows,
        "clock": clock,
        "pipeline": pipeline,
        "gains": gains,
        "panels": panels,
        "probes": probes,
        "geometry": geometry,
        "surprise": surprise,
        "allocation": allocation,
        "transfer": transfer,
        "slices": slices,
    }
    chosen = names or list(catalog)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    figs: list[go.Figure | dict] = [catalog[k]() for k in chosen]
    for name, fig in zip(chosen, figs, strict=True):
        assert isinstance(fig, go.Figure)
        fig.write_html(str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id="jepa-" + name)
    pio.write_images(figs, [str(PUBLIC / f"{name}.png") for name in chosen], scale=1.2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("figures", nargs="*")
    render(p.parse_args().figures)
