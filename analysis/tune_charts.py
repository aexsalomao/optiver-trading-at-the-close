"""Decision plots for the full-size Optiver neural study."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from analysis.neural_models import MODELS
from analysis.tune_models import PROFILES
from analysis.tune_panels import FOLDS, LATER
from analysis.tune_report import NAMES, PUBLIC

INK = "#132f44"
TEAL = "#007d71"
RED = "#b9502f"
BLUE = "#4168ad"


def paths(curves):
    """Use actual epoch numbers. Each point pools losses over the four windows."""
    fig = make_subplots(
        rows=1,
        cols=5,
        shared_yaxes=True,
        horizontal_spacing=0.025,
        subplot_titles=[NAMES[k] for k in MODELS],
    )
    colors = [BLUE, "#7f62a7", TEAL, RED, "#987225"]
    for col, model in enumerate(MODELS, 1):
        for p, color in zip(PROFILES, colors, strict=True):
            d = curves.filter((pl.col("model") == model) & (pl.col("profile") == p)).sort("epoch")
            fig.add_trace(
                go.Scatter(
                    x=d["epoch"],
                    y=d["mae"],
                    name=p,
                    mode="lines+markers",
                    marker=dict(size=7),
                    line=dict(width=2.4, color=color),
                    legendgroup=p,
                    showlegend=col == 1,
                    hovertemplate=p + " · epoch %{x}<br>MAE %{y:.6f}<extra></extra>",
                ),
                1,
                col,
            )
    fig.update_xaxes(tickvals=[2, 4, 6, 8], title="Epoch", range=[1.5, 8.5])
    fig.update_yaxes(title="MAE (bps)", row=1, col=1)
    fig.update_yaxes(tickformat=".3f")
    return style(
        fig,
        "When did validation error start rising?",
        "Each line connects three saved checkpoints. "
        "C had the lowest pooled MAE at epoch two in all five models.",
        495,
        98,
    ).update_layout(legend_y=1.10, margin_t=166)


def heatmap(curves):
    fig = go.Figure()
    values = []
    annotations = []
    for model in MODELS:
        g = curves.filter(pl.col("model") == model)
        by_code = [
            g.filter(pl.col("profile") == c).sort("epoch").tail(1).row(0, named=True)
            for c in PROFILES
        ]
        annotations.append([f"{row['mae']:.5f}" for row in by_code])
        values.append([row["improvement"] for row in by_code])
    cap = np.abs(values).max()
    fig.add_trace(
        go.Heatmap(
            z=values,
            text=annotations,
            texttemplate="%{text}",
            textfont_size=18,
            zmin=-cap,
            zmax=cap,
            colorscale=[[0, "#ec9977"], [0.5, "#f4f6f8"], [1, "#4fc2ab"]],
            x=[f"{k} · {p.epochs} epochs" for k, p in PROFILES.items()],
            y=[NAMES[k] for k in MODELS],
            xgap=5,
            ygap=5,
            hovertemplate="%{y} · %{x}<br>MAE %{text}<br>Gain over A %{z:.6f}<extra></extra>",
            colorbar=dict(title="MAE gain", len=0.86, thickness=15),
        )
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(side="top")
    return style(
        fig,
        "How the 25 configurations finished",
        "Pooled MAE at the final epoch. Green beats A in the same row. Lower MAE is better.",
        510,
        158,
    )


def style(fig, title, subtitle, height, left):
    fig.update_layout(
        template="plotly_white",
        width=1150,
        height=height,
        font=dict(family="Arial", size=15, color=INK),
        margin=dict(l=left, r=50, t=142, b=54),
        title=dict(
            text="<b>" + title + "</b>",
            x=0.035,
            y=0.96,
            subtitle=dict(text=subtitle, font=dict(size=15, color="#466477")),
        ),
        legend=dict(orientation="h", y=1.12, x=0, yanchor="bottom"),
    )
    return fig


def later(df):
    fig = make_subplots(rows=1, cols=2, column_widths=[0.51, 0.49], horizontal_spacing=0.13)
    for col, variant in enumerate(("full", "clean"), 1):
        for i, (role, label, color) in enumerate(
            [
                ("reference", "A5", BLUE),
                ("stop", "Stop only", RED),
                ("selected", "Tuned", TEAL),
            ]
        ):
            view = df.filter((pl.col("panel") == variant) & (pl.col("role") == role))
            assert tuple(view["model"]) == MODELS
            gain = view["improvement"].to_numpy()
            hi = view["upper"].to_numpy()
            lo = view["lower"].to_numpy()
            pos = np.arange(5) + (i - 1) * 0.225
            fig.add_trace(
                go.Scatter(
                    x=gain,
                    y=pos,
                    name=label,
                    legendgroup=role,
                    showlegend=col == 1,
                    mode="markers",
                    marker=dict(color=color, size=9),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=hi - gain,
                        arrayminus=gain - lo,
                        color=color,
                        thickness=1.6,
                        width=4,
                    ),
                    text=[NAMES[k] for k in MODELS],
                    hovertemplate=label + " · %{text}<br>MAE gain %{x:.6f}<extra></extra>",
                ),
                1,
                col,
            )
        fig.update_yaxes(
            tickvals=list(range(5)),
            ticktext=[NAMES[k] for k in MODELS],
            range=[4.6, -0.6],
            showgrid=False,
            row=1,
            col=col,
        )
        fig.update_xaxes(
            zeroline=True,
            zerolinewidth=2,
            zerolinecolor="#708999",
            title="1,384 fields" if col == 1 else "1,252 fields without tree forecasts",
            row=1,
            col=col,
        )
    fig.update_xaxes(matches="x")
    return style(
        fig,
        "Which 75/25 blends beat the original on days 450 to 479?",
        "Positive values mean lower MAE than 5.835927. "
        "Bars show paired 95% block bootstrap intervals.",
        600,
        140,
    ).update_layout(legend_y=1.02)


def replay(daily, phases):
    """Show dates and auction phases on the same five-window horizontal scale."""
    starts = (*FOLDS, LATER)
    labels = [f"{s} to {s + 29}" for s in starts]
    labels[-1] += " · later"
    fig = make_subplots(rows=2, cols=1, row_heights=[0.64, 0.36], vertical_spacing=0.23)
    fig.add_vrect(
        x0=LATER - 0.5,
        x1=LATER + 29.5,
        row=1,
        col=1,
        fillcolor="#edf2fb",
        layer="below",
        line_width=0,
        exclude_empty_subplots=False,
    )
    for i, s in enumerate(starts):
        block = daily.filter(pl.col("start") == s).sort("date_id")
        mean = np.average(block["gain"], weights=block["labels"])
        wins = (block["gain"] > 0).sum()
        color = TEAL if s < LATER else BLUE
        fig.add_trace(
            go.Bar(
                x=block["date_id"],
                y=block["gain"],
                width=0.72,
                marker_color=[color if g > 0 else RED for g in block["gain"]],
                customdata=block.select("original", "a5").to_numpy(),
                hovertemplate="Day %{x}<br>Original %{customdata[0]:.6f}"
                "<br>Updated %{customdata[1]:.6f}<br>Gain %{y:+.6f}<extra></extra>",
            ),
            1,
            1,
        )
        fig.add_shape(
            type="line",
            x0=s + 0.2,
            x1=s + 28.8,
            y0=mean,
            y1=mean,
            line=dict(color=INK, width=2.3),
            row=1,
            col=1,
        )
        if i:
            fig.add_vline(x=s - 0.5, row=1, col=1, line_color="#c4d3dd", line_width=1)
        fig.add_annotation(
            x=s + 14.5,
            y=0.042,
            text=f"<b>{wins}/30 days</b><br>{mean:+.6f}",
            font=dict(color=color, size=15),
            showarrow=False,
            row=1,
            col=1,
        )
    fig.add_hline(y=0, row=1, col=1, line_color="#7b8d9b", line_width=1)
    lost = daily.filter(pl.col("gain") <= 0)
    fig.add_trace(
        go.Scatter(
            x=lost["date_id"],
            y=lost["gain"],
            mode="markers+text",
            marker=dict(size=6, color=RED),
            text=lost["date_id"].cast(pl.String),
            textposition="bottom center",
            textfont_color=RED,
            hovertemplate="Day %{x}<br>Gain %{y:+.6f}<extra></extra>",
        ),
        1,
        1,
    )
    fig.update_xaxes(
        tickvals=[s + 14.5 for s in starts],
        ticktext=labels,
        range=[329.5, 479.5],
        showgrid=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title="Daily MAE gain (bps)",
        range=[-0.012, 0.047],
        tickformat=".2f",
        row=1,
        col=1,
    )
    fig.add_annotation(
        text="<b>Mean gain by auction time</b>     ·     seconds in bucket",
        x=0,
        y=0.355,
        xref="paper",
        yref="paper",
        xanchor="left",
        showarrow=False,
        font=dict(size=16),
    )
    z = phases.sort("phase", "start")["gain"].to_numpy().reshape(3, 5)
    fig.add_trace(
        go.Heatmap(
            x=labels,
            y=["0 to 290 s", "300 to 480 s", "490 to 540 s"],
            z=z,
            colorscale=[[0, "#f2f6f7"], [1, "#41b4a1"]],
            zmin=0,
            zmax=z.max(),
            xgap=4,
            ygap=4,
            showscale=False,
            texttemplate="%{z:+.6f}",
            textfont_size=16,
            hovertemplate="Dates %{x}<br>%{y}<br>Gain %{z:+.6f}<extra></extra>",
        ),
        2,
        1,
    )
    fig.update_yaxes(autorange="reversed", row=2, col=1)
    return style(
        fig,
        "Where did the updated TCN blend gain ground?",
        "Each bar compares one day with the original 75/25 blend. Dark lines mark window gains. "
        "Red labels mark losses.",
        705,
        140,
    ).update_layout(showlegend=False, margin_t=105)


def partners(daily):
    """Compare each TCN forecast on its own and as a 25% partner, against the same tree."""
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.07,
        subplot_titles=["Four windows · 330 to 449", "Later check · 450 to 479"],
    )
    names = ["A2", "A4", "A5", "Prior choice"]
    for col, sub in enumerate(
        (daily.filter(pl.col("start") < LATER), daily.filter(pl.col("start") == LATER)), 1
    ):
        x = []
        for prefix in ("net_", ""):
            x.append(
                np.array(
                    [
                        np.average(sub["tree"] - sub[prefix + k], weights=sub["labels"])
                        for k in ("a2", "a4", "a5", "tuned")
                    ]
                )
            )
        for i in range(len(names)):
            fig.add_shape(
                type="line",
                x0=x[0][i],
                x1=x[1][i],
                y0=i,
                y1=i,
                line=dict(width=3, color="#bbcad3"),
                layer="below",
                row=1,
                col=col,
            )
        for j, (name, color, marker) in enumerate(
            [("TCN alone", BLUE, "circle"), ("75% CatBoost + 25% TCN", TEAL, "diamond")]
        ):
            fig.add_trace(
                go.Scatter(
                    x=x[j],
                    y=np.arange(4),
                    mode="markers+text",
                    name=name,
                    marker=dict(size=12, color=color, symbol=marker),
                    text=[f"{v:+.5f}" for v in x[j]],
                    textfont=dict(color=color, size=13),
                    textposition="top center" if j == 0 else "bottom center",
                    customdata=names,
                    legendgroup=name,
                    showlegend=col == 1,
                    hovertemplate="%{customdata} · "
                    + name
                    + "<br>MAE gain %{x:+.7f}<extra></extra>",
                ),
                1,
                col,
            )
    fig.update_yaxes(range=[3.6, -0.6], tickvals=list(range(4)), ticktext=names, showgrid=False)
    fig.update_xaxes(
        range=[-0.015, 0.0148],
        zeroline=True,
        zerolinewidth=2,
        zerolinecolor="#8194a2",
        tickformat=".3f",
        dtick=0.005,
        title="MAE gain over CatBoost (bps)",
    )
    return style(
        fig,
        "The strongest standalone TCN can lose its edge in a blend",
        "Same 1,252 inputs and three seeds. Positive values beat CatBoost. "
        "The prior choice starts at A5 and then uses D4.",
        540,
        135,
    ).update_layout(legend_y=1.125, margin_t=177)


def render():
    curve = pl.read_csv(PUBLIC / "curves.csv")
    daily = pl.read_csv(PUBLIC / "daily.csv")
    figs = [
        heatmap(curve),
        paths(curve),
        later(pl.read_csv(PUBLIC / "later_blends.csv")),
        replay(daily, pl.read_csv(PUBLIC / "phases.csv")),
        partners(daily),
    ]
    names = ["profiles", "checkpoints", "confirmation", "replay", "partners"]
    for name, fig in zip(names, figs, strict=True):
        fig.write_html(
            str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id="tuning-" + name
        )
    pio.write_images(figs, [str(PUBLIC / f"{name}.png") for name in names], scale=1.35)


if __name__ == "__main__":
    render()
