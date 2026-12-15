"""Static and interactive comparisons of neural models, ensembles and controls."""

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from analysis.neural_metrics import FOLDS, GRID, MODELS, NAMES, PUBLIC

INK = "#15354a"
GREEN = "#007966"
BLUE = "#3666a3"
ORANGE = "#b65b31"
PALETTE = (BLUE, GREEN, "#8052a2", ORANGE, "#a44068", INK)
ORDER = (*MODELS, "five")
LABELS = [NAMES[k] for k in ORDER]
ABBR = {
    "no_id": "No ID embedding",
    "short": "7 ticks",
    "flat": "Flattened history",
    "pool": "Equal pooling",
    "weighted": "Index pooling",
    "day": "Full day",
    "reset": "Reset at 300 s",
    "random": "Random neighbors",
    "fixed": "Fixed pooling",
    "mlp": "No graph",
}


def look(fig: go.Figure, title: str, sub: str, height: int, left: int = 170) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        width=1120,
        height=height,
        title=dict(
            text=f"<b>{title}</b>",
            x=0.03,
            y=0.975,
            font={"size": 24},
            subtitle={"text": sub, "font": {"size": 15, "color": "#4b6172"}},
        ),
        margin=dict(t=142, r=50, b=72, l=left),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
        font={"family": "Arial", "size": 15, "color": INK},
        hovermode="closest",
    )
    return fig


def candidate(scores: dict) -> go.Figure:
    key = "tree+tcn_clean@25"
    df = pl.read_csv(PUBLIC / "windows.csv").filter(pl.col("design") == key).sort("start")
    fig = go.Figure()
    for name, ref, color in (
        ("101 inputs", "wide", BLUE),
        ("109 inputs", "compact", "#8d6094"),
        ("1,384 inputs", "tree", GREEN),
    ):
        col = "gain_" + ref
        gains = np.array([*df[col].to_list(), scores[key][col]]) * 1000
        fig.add_bar(
            x=[*[f"{s}\N{EN DASH}{s + 29}" for s in FOLDS], "Pooled"],
            y=gains,
            marker_color=color,
            name=name,
            texttemplate="%{y:+.2f}",
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x} · %{y:+.3f}<extra>%{fullData.name}</extra>",
        )
    fig.update_layout(barmode="group", bargap=0.22, bargroupgap=0.09)
    fig.update_yaxes(
        title="MAE reduction (10⁻³ bps)",
        gridcolor="#e8edf0",
        zerolinecolor=INK,
        range=[-7, 26],
    )
    fig.add_vline(x=3.5, line_width=1, line_dash="dot", line_color=INK)
    return look(
        fig,
        "The TCN blend beats full CatBoost in all four windows",
        "75% full CatBoost + 25% independent TCN. Each bar compares the blend "
        "with one CatBoost reference. Higher is better.",
        505,
        88,
    )


def comparison(scores: dict) -> go.Figure:
    fig = go.Figure()
    for title, tag, color, shift in (
        ("No CatBoost inputs", "{}_clean", ORANGE, -0.22),
        ("All inputs", "{}_all", BLUE, 0.0),
        ("Half all-input NN, half CatBoost", "tree+{}_all@50", GREEN, 0.22),
    ):
        entries = [scores[tag.format(k)] for k in ORDER]
        x, lo, hi = 1000 * np.array(
            [[r[c] for r in entries] for c in ("gain_tree", "lo_tree", "hi_tree")]
        )
        fig.add_scatter(
            x=x,
            y=np.arange(len(entries)) + shift,
            customdata=LABELS,
            mode="markers",
            marker=dict(color=color, size=11),
            name=title,
            error_x=dict(
                type="data",
                symmetric=False,
                array=hi - x,
                arrayminus=x - lo,
                color=color,
                width=3,
                thickness=2,
            ),
            hovertemplate="%{customdata} · %{x:+.3f}<extra>%{fullData.name}</extra>",
        )
    fig.add_vline(x=0, line_dash="dot", line_color=INK, line_width=1.5)
    fig.update_yaxes(
        range=[5.5, -0.5],
        tickmode="array",
        tickvals=np.arange(6),
        ticktext=LABELS,
        gridcolor="#ecf1f4",
    )
    fig.update_xaxes(
        zeroline=False, gridcolor="#ecf1f4", title="MAE reduction vs full CatBoost (10⁻³ bps)"
    )
    return look(
        fig,
        "Do neural predictions improve on the same-feature CatBoost?",
        "Right of zero means lower centered MAE. Bars show paired pointwise 95% intervals.",
        660,
    )


def blends(scores: dict) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=2,
        shared_yaxes=False,
        horizontal_spacing=0.10,
        subplot_titles=("Against 101-input CatBoost", "Against 1,384-input CatBoost"),
    )
    for column, ref in enumerate(("wide", "tree"), 1):
        for k, color in zip(ORDER, PALETTE, strict=True):
            designs = [ref, *[f"{ref}+{k}_all@{alpha}" for alpha in GRID[1:-1]], k + "_all"]
            y = [1000 * scores[d]["gain_" + ref] for d in designs]
            fig.add_trace(
                go.Scatter(
                    x=GRID,
                    y=y,
                    mode="lines+markers",
                    name=NAMES[k],
                    legendgroup=k,
                    showlegend=column == 1,
                    line=dict(color=color, width=3.5 if k == "five" else 2),
                    marker=dict(size=8),
                    hovertemplate="%{x}% neural · %{y:+.3f}<extra>%{fullData.name}</extra>",
                ),
                row=1,
                col=column,
            )
        fig.add_hline(y=0, line_dash="dot", line_color=INK, line_width=1.2, row=1, col=column)
    fig.update_xaxes(tickmode="array", tickvals=GRID, ticksuffix="%", title="Neural share")
    fig.update_yaxes(zeroline=False, gridcolor="#e8edf0", title="Gain (10⁻³ bps)")
    look(
        fig,
        "How much neural signal belongs in a blend?",
        "Each curve uses all neural inputs. Compare with the tree in each panel. "
        "Positive values improve centered MAE.",
        585,
        98,
    )
    fig.update_layout(margin_t=182, legend_y=1.11)
    return fig


def heatmap(values: np.ndarray, labels: list[str], title: str, sub: str) -> go.Figure:
    values = values * 1000
    bound = float(np.max(abs(values))) or 1.0
    fig = go.Figure(
        go.Heatmap(
            x=[*[f"{s}-{s + 29}" for s in FOLDS], "Pooled"],
            y=labels,
            z=values,
            zmin=-bound,
            zmax=bound,
            showscale=False,
            texttemplate="%{z:+.2f}",
            textfont=dict(size=15, color="#0b2536"),
            colorscale=[[0, "#eb927f"], [0.5, "#f1f5f8"], [1, "#58c4af"]],
            xgap=3,
            ygap=3,
            hovertemplate="%{y} · %{x}<br>%{z:+.4f} in 10⁻³ bps<extra></extra>",
        )
    )
    fig.add_vline(x=3.5, line_color="#879eae", line_width=2)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top")
    look(fig, title, sub, 188 + len(labels) * 42, 310)
    fig.update_layout(margin_b=34, margin_t=134)
    return fig


def windows(scores: dict) -> go.Figure:
    rows = pl.read_csv(PUBLIC / "windows.csv")
    designs = [f"{m}_all" for m in ORDER] + [f"tree+{m}_all@50" for m in ORDER]
    labels = LABELS + ["50% " + v + " + tree" for v in LABELS]
    z = []
    for k in designs:
        subset = rows.filter(pl.col("design") == k).sort("start")
        z.append([*subset["gain_tree"].to_list(), scores[k]["gain_tree"]])
    fig = heatmap(
        np.array(z),
        labels,
        "Does the result survive a change of window?",
        "Centered MAE gain vs full CatBoost in 10⁻³ bps. Green means lower error. "
        "All neural inputs included.",
    )
    fig.add_hline(y=5.5, line_color="#879eae", line_width=2)
    return fig


def ablations() -> go.Figure:
    rows = pl.read_csv(PUBLIC / "paired.csv").filter(
        pl.col("family").is_in(["architecture", "no_edges"])
    )
    refs = [r["reference"].split("_all")[0] for r in rows.to_dicts()]
    labels = [
        NAMES[r["candidate"].split("_")[0]] + " vs " + ABBR[b]
        for r, b in zip(rows.to_dicts(), refs, strict=True)
    ]
    return heatmap(
        rows.select(*[f"d{s}" for s in FOLDS], "gain").to_numpy(),
        labels,
        "Which architectural choices earn their place?",
        "Single seed, all inputs. Green favors the model on the left. "
        "Values show centered MAE reductions in 10⁻³ bps.",
    )


def main() -> None:
    scores = {r["design"]: r for r in pl.read_csv(PUBLIC / "scores.csv").to_dicts()}
    charts = dict(
        candidate=candidate(scores),
        comparison=comparison(scores),
        windows=windows(scores),
        blends=blends(scores),
        ablations=ablations(),
    )
    for name, fig in charts.items():
        fig.write_html(
            str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id=f"neural-{name}"
        )
    pio.write_images(
        fig=list(charts.values()), file=[str(PUBLIC / f"{s}.png") for s in charts], scale=1.25
    )


if __name__ == "__main__":
    main()
