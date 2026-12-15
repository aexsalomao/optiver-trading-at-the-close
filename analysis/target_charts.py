"""Plot the stability and uncertainty of the 25 matched comparisons."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl

from analysis.target_history import PUBLIC
from analysis.target_report import PRIMARY

TITLES = [
    "Stock profile",
    "Auction clock",
    "Recent scale",
    "Directional drift",
    "Single signal bins",
    "Shrinkage by stock",
    "Joint states",
    "Stock responses",
    "Prior minute",
    "Reversal pressure",
    "Unfinished forecast",
    "Historical error",
    "Error direction",
    "Completed error",
    "Predicted risk",
    "Peer network",
    "Directed response",
    "Target factors",
    "Peer errors",
    "Direction and size",
    "Quantiles",
    "Partial least squares",
    "Tree regions",
    "Nearest states",
    "Daily calibration",
]
LABELS = [f"{i:02}   {v}" for i, v in enumerate(TITLES, 1)]
INK = "#15354a"
GREEN = "#007560"
RED = "#ab4340"


def stability(data: dict) -> go.Figure:
    values = 1000 * np.array(
        [
            [
                *[data[k][f"d{s}"] for s in (330, 360, 390, 420)],
                data[k]["vs_control"],
                data[k[:2] + "_alt"]["vs_control"],
            ]
            for k in PRIMARY
        ]
    )
    mx = float(np.max(abs(values)))
    fig = go.Figure(
        go.Heatmap(
            x=["330-359", "360-389", "390-419", "420-449", "Pooled", "Alternative"],
            y=LABELS,
            z=values,
            zmin=-mx,
            zmax=mx,
            xgap=3,
            ygap=3,
            colorscale=[[0, "#e8836e"], [0.5, "#f1f5f8"], [1, "#3fbca3"]],
            texttemplate="%{z:+.2f}",
            textfont={"color": "#082534", "size": 15},
            showscale=False,
            hovertemplate="%{y} · %{x}<br>Gain %{z:+.4f} in 10⁻³ bps<extra></extra>",
        )
    )
    fig.update_xaxes(side="top", tickfont={"size": 14})
    for x in (3.5, 4.5):
        fig.add_vline(x=x, line_color="#93aabb", line_width=1.5)
    decorate(
        fig,
        "Which signals held up over time?",
        "Centered MAE gain over the matched correction, in 10⁻³ bps. Green means lower error. "
        "The alternative pools all dates.",
    )
    return fig


def uncertainty(data: dict) -> go.Figure:
    def arr(key: str) -> np.ndarray:
        return 1000 * np.array([data[k][key] for k in PRIMARY])

    x = arr("vs_control")
    fig = go.Figure()
    for prefix, color, width in (("simultaneous_", "#becfda", 7), ("", "#385e7f", 2)):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=LABELS,
                mode="markers",
                marker={"size": 8, "color": [GREEN if v > 0 else RED for v in x]},
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=arr(prefix + "high") - x,
                    arrayminus=x - arr(prefix + "low"),
                    thickness=width,
                    color=color,
                    width=0,
                ),
                hovertemplate="%{y}<br>Gain %{x:+.4f} in 10⁻³ bps<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_width=1.2, line_color=INK, line_dash="dot")
    fig.update_xaxes(
        title="Centered MAE gain over the matched correction (10⁻³ bps)",
        zeroline=False,
        gridcolor="#e1eaf0",
    )
    decorate(
        fig,
        "How uncertain is each improvement?",
        "Dots show pooled gains. Dark bars show individual 95% intervals. "
        "Light bars account for testing all 25 primary designs.",
    )
    return fig


def decorate(fig: go.Figure, title: str, sub: str) -> None:
    fig.update_layout(
        template="plotly_white",
        font={"family": "Arial", "size": 15, "color": INK},
        title=dict(
            text=f"<b>{title}</b>",
            x=0.035,
            y=0.978,
            font={"size": 24},
            subtitle={"text": sub, "font": {"size": 15, "color": "#4b6172"}},
        ),
        margin=dict(l=218, r=45, t=118, b=75),
        height=1010,
        width=1100,
        showlegend=False,
    )
    fig.update_yaxes(
        autorange="reversed", tickfont={"size": 14}, showgrid=True, gridcolor="#edf3f6", ticks=""
    )


def contributions() -> go.Figure:
    rows = pl.read_csv(PUBLIC / "tails.csv").filter(pl.col("design") == "compact").sort("start")
    n = rows["tail_rows"] + rows["other_rows"]
    x = [f"{s}-{s + 29}" for s in rows["start"]]
    tail = (rows["tail_gain"] * rows["tail_rows"] / n).to_numpy() * 1000
    other = (rows["other_gain"] * rows["other_rows"] / n).to_numpy() * 1000
    fig = go.Figure()
    for name, color, vals in (
        ("Large moves", GREEN, tail),
        ("Other rows", "#bd724d", other),
        ("Net gain", INK, tail + other),
    ):
        fig.add_bar(
            x=x,
            y=vals,
            name=name,
            marker_color=color,
            width=0.24,
            texttemplate="%{y:+.2f}",
            textposition="outside",
        )
    fig.update_layout(
        title=dict(
            text="<b>Large moves account for the eight-input refit's pooled gain</b>",
            subtitle=dict(
                text="Contribution to centered MAE gain vs wide, "
                "weighted by each group's share of rows."
            ),
        ),
        template="plotly_white",
        font=dict(size=15, color=INK),
        barmode="group",
        width=1040,
        height=540,
        margin=dict(t=145, b=60, l=90, r=70),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
    )
    fig.update_yaxes(title="Contribution (10⁻³ bps)", range=[-8, 13], zerolinecolor=INK)
    return fig


def main() -> None:
    data = {r["design"]: r for r in pl.read_csv(PUBLIC / "scores.csv").to_dicts()}
    figures = {
        "stability": stability(data),
        "uncertainty": uncertainty(data),
        "contributions": contributions(),
    }
    for name, fig in figures.items():
        fig.write_html(
            str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id="target-" + name
        )
    pio.write_images(
        fig=list(figures.values()),
        file=[str(PUBLIC / f"{name}.png") for name in figures],
        scale=1.25,
    )


if __name__ == "__main__":
    main()
