"""Render the 25 within-family ablations and a common-scale catalogue overview."""

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.index_history import PUBLIC
from analysis.synthetic_index import FOLDS

C = pl.col
INK = "#12344b"
GREEN = "#007960"
RED = "#b44a45"
BLUE = "#3957a0"
LABELS = [
    "Constituent identity",
    "Book distribution",
    "Relative normalization",
    "Leave-one-out peers",
    "Weight groups",
    "Momentum",
    "Auction dislocations",
    "Signed imbalance",
    "Matching and resolution",
    "Book pressure",
    "Liquidity stress",
    "Price response",
    "Breadth",
    "Concentration",
    "Comovement",
    "Persistence",
    "Auction clock",
    "Tails",
    "Coverage",
    "Lead-lag",
    "Beta residuals",
    "Peer networks",
    "Conditional weights",
    "Joint regimes",
    "Auxiliary predictions",
]
RECIPE = {
    "main": "Primary",
    "equal": "Equal weights",
    "local": "Local only",
    "identity": "Weight only",
    "coarse": "Three tiers",
    "moments": "Moments",
    "contrast": "Mean difference",
    "robust": "Median / MAD",
    "center": "Raw + center",
    "inclusive": "Include self",
    "liquidity": "Depth peers",
    "mid": "Mid 60s",
    "ref": "Reference 60s",
    "reference": "Reference only",
    "sign": "Side only",
    "notional": "Signed size",
    "wap": "WAP location",
    "uncapped": "No cap",
    "simple": "Sign product",
    "top1": "Largest 1",
    "top10": "Largest 10",
    "minutes": "Minute",
    "release": "Two phases",
    "clock": "Clock only",
    "p10": "10% tails",
    "p01": "1% tails",
    "fixed": "Fixed mass",
    "coverage": "Coverage only",
    "one": "One lag",
    "own": "Own lag",
    "all": "All peers",
    "ols": "Unshrunk",
    "unit": "Unit loading",
    "peer": "Exclude self",
    "four": "4 clusters",
    "twelve": "12 clusters",
    "pc1": "1 component",
    "pc6": "6 components",
    "pooled": "Pooled fit",
    "half": "Half strength",
    "three": "3 clusters",
    "eight": "8 clusters",
    "inputs": "Separate inputs",
    "products": "Products only",
    "raw": "Raw forecast",
    "direct": "Direct forecast",
    **{f"t{n}": f"{n} seconds" for n in (10, 20, 30, 60, 120, 180)},
}
WINDOWS = [f"{s}-{s + 29}" for s in FOLDS]


def design(name: str) -> str:
    _, key, mode = name.split("_")
    return f"{RECIPE[key]} · {mode.replace('NC', 'N+C')}"


def family(data: pl.DataFrame, i: int) -> go.Figure:
    rows = data.filter(C("model").str.starts_with(f"{i:02}_"))
    labels = [design(v) for v in rows["model"]]
    values = (
        rows.select(*(f"gain_{s}" for s in FOLDS), "gain", "half", "centered_gain").to_numpy()
        * 1000
    )
    bound = max(np.abs(values).max(), 0.1)
    fig = go.Figure(
        go.Heatmap(
            z=values,
            x=[*WINDOWS, "Pooled", "Half step", "Centered"],
            y=labels,
            colorscale=[[0, RED], [0.5, "#f5f6f2"], [1, GREEN]],
            zmin=-bound,
            zmax=bound,
            texttemplate="%{z:+.2f}",
            textfont={"size": 13},
            hovertemplate="%{y}<br>%{x} · %{z:+.4f} in 10⁻³ bps<extra></extra>",
            xgap=2,
            ygap=2,
            showscale=False,
        )
    )
    fig.update_xaxes(side="top", tickfont={"size": 13}, fixedrange=True)
    fig.update_yaxes(autorange="reversed", fixedrange=True)
    fig.update_layout(
        width=1070,
        height=149 + 34 * len(labels),
        margin=dict(l=214, r=22, t=121, b=20),
        title=dict(text=f"{i:02}  {LABELS[i - 1]}    ·    MAE gain in 10⁻³ bps", x=0.036, y=0.965),
        annotations=[
            dict(
                xref="paper",
                yref="paper",
                x=0,
                y=1 + 63 / (34 * len(labels)),
                xanchor="left",
                yanchor="middle",
                showarrow=False,
                font=dict(size=13, color="#526474"),
                text="Positive favors the candidate. The last columns test two adjustments.",
            )
        ],
    )
    return fig


def overview(data: pl.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=True,
        horizontal_spacing=0.08,
        subplot_titles=("Numerical", "Categorical"),
    )
    labels = [f"{i + 1:02}   {s}" for i, s in enumerate(LABELS)]
    selected = data.filter(C("model").str.contains("_main_[NC]$"))
    limits = selected.select("simultaneous_lo", "simultaneous_hi").to_numpy() * 1000
    for col, mode in enumerate(("N", "C"), 1):
        sub = selected.filter(C("model").str.ends_with("_" + mode)).sort("model")
        x = 1000 * sub["gain"].to_numpy()
        for j, (low, high) in enumerate([("simultaneous_lo", "simultaneous_hi"), ("lo", "hi")]):
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=labels,
                    mode="markers",
                    marker=dict(size=8 if j else 0.1, color=[GREEN if v > 0 else RED for v in x]),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=1000 * sub[high].to_numpy() - x,
                        arrayminus=x - 1000 * sub[low].to_numpy(),
                        color=INK if j else "#b8c7d2",
                        thickness=1.8,
                        width=2,
                    ),
                    hovertemplate="%{y}<br>%{x:+.4f} in 10⁻³ bps<extra></extra>",
                ),
                row=1,
                col=col,
            )
    fig.update_xaxes(
        zeroline=True,
        zerolinecolor="#536670",
        range=[limits.min() - 0.08, limits.max() + 0.08],
        title="Gain (10⁻³ bps)",
    )
    fig.update_yaxes(
        autorange="reversed", showgrid=True, gridcolor="#f1f4f7", tickfont={"size": 13}
    )
    fig.update_layout(
        width=1130,
        height=1030,
        showlegend=False,
        title=dict(text="Does one family improve the wide CatBoost forecast?", x=0.036, y=0.98),
        margin=dict(l=237, r=42, t=125, b=74),
    )
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=0,
        y=1.092,
        xanchor="left",
        showarrow=False,
        text="Dark bars show pointwise 95% intervals. Light bars adjust for all 50 tests.",
    )
    return fig


def main() -> None:
    import plotly.io as pio

    data = pl.read_csv(PUBLIC / "scores.csv")
    figs = {"overview": overview(data), **{f"{i:02}": family(data, i) for i in range(1, 26)}}
    for name, fig in figs.items():
        fig.update_layout(template="plotly_white", font={"size": 14, "color": INK})
        fig.write_html(str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id=f"idx-{name}")
    pio.write_images(
        fig=list(figs.values()), file=[str(PUBLIC / f"{name}.png") for name in figs], scale=1.25
    )


if __name__ == "__main__":
    main()
