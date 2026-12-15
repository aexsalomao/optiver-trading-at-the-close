"""Plot aggregate index diagnostics and out-of-time model comparisons."""

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.feature_eda_deepdive import FOLDS
from analysis.synthetic_index import ASSETS, SIGNALS

C = pl.col
TEAL = "#007767"
INK = "#17334a"
GOLD = "#b46520"
WINDOWS = [f"{s}-{s + 29}" for s in FOLDS]


def export(figure: go.Figure, name: str) -> None:
    figure.update_layout(template="plotly_white", font={"color": INK, "size": 14})
    figure.write_html(str(ASSETS / f"{name}.html"), include_plotlyjs="cdn")
    figure.write_image(str(ASSETS / f"{name}.png"), scale=1.35)


def concentration() -> None:
    data = pl.read_csv(ASSETS / "weights.csv")
    weights = data["weight_330"]
    groups = (
        data.group_by("weight_330")
        .agg(pl.len().alias("n"), C("weight_330").sum().alias("mass"))
        .sort("weight_330", descending=True)
    )
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.19,
        column_widths=[0.57, 0.43],
        subplot_titles=("Weight by stock ID", "Total weight by tier"),
    )
    fig.add_trace(
        go.Scatter(
            x=data["stock_id"].to_list(),
            y=weights.to_list(),
            mode="markers",
            marker={"color": [GOLD if w >= 0.02 else TEAL for w in weights], "size": 8},
            hovertemplate="Stock %{x}<br>Weight %{y:.1%}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    labels = [f"{n} \u00d7 {w:.1%}" for w, n in groups.select("weight_330", "n").rows()]
    fig.add_trace(
        go.Bar(
            y=labels,
            x=groups["mass"].to_list(),
            orientation="h",
            marker_color=[GOLD if w >= 0.02 else TEAL for w in groups["weight_330"]],
            texttemplate="%{x:.0%}",
            textposition="outside",
            hovertemplate="%{y}<br>Combined weight %{x:.1%}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(row=1, col=1, tickformat=".1%", range=[-0.001, 0.044], title="Index weight")
    fig.update_xaxes(row=1, col=1, title="Stock ID", tickvals=[0, 40, 80, 120, 160, 199])
    fig.update_xaxes(row=1, col=2, tickformat=".0%", range=[0, 0.29], title="Share of index")
    fig.update_yaxes(row=1, col=2, autorange="reversed")
    fig.update_layout(
        width=1080,
        height=455,
        showlegend=False,
        margin={"l": 78, "r": 32, "t": 106, "b": 65},
        title={"text": "Ten stocks account for 30% of the synthetic index", "y": 0.955},
    )
    export(fig, "weights")


def signals() -> None:
    lag = pl.read_csv(ASSETS / "lag.csv")
    profiles = pl.read_csv(ASSETS / "signals.csv")
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.20,
        column_widths=[0.44, 0.56],
        subplot_titles=("Previous target reconstruction", "Next target by relative signal"),
    )
    for name, color in (("equal", GOLD), ("index", TEAL)):
        sub = lag.filter(C("method") == name).sort("start")
        fig.add_trace(
            go.Scatter(
                x=WINDOWS,
                y=sub["mae"].to_list(),
                mode="lines+markers+text",
                text=[f"{v:.4f}" for v in sub["mae"]],
                textposition="top center",
                line_color=color,
                marker_size=9,
                name=f"{name.title()} weights",
                hovertemplate="%{x}<br>MAE %{y:.5f} bps<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
    names = ["Trailing 60 s", "Reference gap", "Book pressure", "Auction revision"]
    positions = [0.15, 0.05, -0.05, -0.15]
    for start, color, jitter in zip(FOLDS, [INK, TEAL, "#6973a4", GOLD], positions, strict=True):
        sub = pl.DataFrame({"signal": SIGNALS}).join(
            profiles.filter(C("start") == start), on="signal", maintain_order="left"
        )
        diff = sub["high_median"] - sub["low_median"]
        fig.add_trace(
            go.Scatter(
                x=diff.to_list(),
                y=[3 - i + jitter for i in range(4)],
                mode="markers",
                name=f"{start}-{start + 29}",
                marker_color=color,
                marker_size=9,
                customdata=list(zip(names, sub["rho"].to_list(), strict=True)),
                hovertemplate="%{customdata[0]}<br>High minus low %{x:.3f} bps"
                "<br>Rank correlation %{customdata[1]:.3f}<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=2,
        )
    fig.update_xaxes(title="Validation days", row=1, col=1, type="category")
    fig.update_yaxes(
        title="MAE (bps, log scale)",
        type="log",
        range=[-2.75, 0.52],
        tickvals=[0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2],
        row=1,
        col=1,
    )
    fig.update_yaxes(tickvals=[3, 2, 1, 0], ticktext=names, row=1, col=2)
    fig.update_xaxes(
        title="High minus low median target (bps)",
        row=1,
        col=2,
        zerolinecolor="#65798b",
        range=[-2.9, 2.9],
    )
    fig.update_layout(
        width=1160,
        height=520,
        margin={"t": 104, "l": 90, "r": 45, "b": 118},
        legend={"orientation": "h", "x": 0.05, "y": -0.25},
        title={"text": "A close match to the past and a weaker link to the future", "y": 0.96},
    )
    export(fig, "signals")


def gains() -> None:
    data = pl.read_csv(ASSETS / "scores.csv").filter(C("reference") == "baseline")
    labels = {"weight_only": "Weight alone", "equal": "Equal context", "index": "Index context"}
    for model, label in (
        ("baseline", "Wide"),
        ("equal", "Equal context"),
        ("index", "Index context"),
    ):
        for suffix, kind in (
            ("equal_1", "equal center"),
            ("weighted_0.5", "half index center"),
            ("weighted_1", "full index center"),
            ("orthogonal_half", "half projection"),
            ("orthogonal", "full projection"),
        ):
            labels[f"{model}_{suffix}"] = f"{label} + {kind}"
    selected = pl.DataFrame({"variant": list(labels)}).join(
        data, on="variant", maintain_order="left"
    )
    values = selected.select(*(f"gain_{s}" for s in FOLDS), "gain")
    bound = values.select(pl.max_horizontal(pl.all().abs()).max()).item()
    fig = go.Figure(
        go.Heatmap(
            z=values.rows(),
            x=[*WINDOWS, "Pooled"],
            y=list(labels.values()),
            colorscale=[[0, "#ad3f52"], [0.5, "#f6f6f1"], [1, TEAL]],
            zmin=-bound,
            zmax=bound,
            xgap=2,
            ygap=2,
            colorbar={"title": "Gain (bps)", "len": 0.7},
            texttemplate="%{z:+.5f}",
            hovertemplate="%{y}<br>%{x} · %{z:+.6f} bps<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(side="top")
    fig.update_layout(
        width=1135,
        height=795,
        margin={"l": 295, "r": 95, "t": 108, "b": 30},
        title={"text": "Forward MAE gain against the unchanged wide CatBoost", "y": 0.96},
    )
    export(fig, "gains")


def lag_comparison() -> None:
    results = pl.read_csv(ASSETS / "lag-refits.csv")
    fig = go.Figure()
    for ref, method, color, shift in (
        ("baseline", "equal", GOLD, 0.17),
        ("baseline", "index", TEAL, 0),
        ("equal", "index", INK, -0.17),
    ):
        rows = [
            results.filter(
                C("reference") == ("baseline" if ref == "baseline" else f"equal_{kind}"),
                C("variant") == f"{method}_{kind}",
            ).row(0, named=True)
            for kind in ("number", "category")
        ]
        label = "Index vs equal" if ref == "equal" else f"{method.title()} vs wide"
        fig.add_trace(
            go.Scatter(
                name=label,
                mode="markers",
                x=[r["gain"] for r in rows],
                y=[1 + shift, 0 + shift],
                marker={"size": 12, "color": color},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [r["hi"] - r["gain"] for r in rows],
                    "arrayminus": [r["gain"] - r["lo"] for r in rows],
                    "color": color,
                },
                customdata=["Numerical", "Categorical"],
                hovertemplate="%{customdata} · %{x:+.6f} bps<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        title="One added feature · previous 60-second relative return",
        width=970,
        height=435,
        legend={"orientation": "h", "x": 0.18, "y": -0.28},
        margin={"l": 130, "r": 50, "t": 75, "b": 116},
    )
    fig.update_xaxes(
        title="MAE gain in bps with paired 95% intervals · positive favors the first model",
        tickformat=".5f",
        zerolinecolor="#65798b",
        zerolinewidth=2,
    )
    fig.update_yaxes(
        tickvals=[0, 1], ticktext=["Categorical", "Numerical"], range=[-0.4, 1.4], showgrid=False
    )
    export(fig, "lag-refits")


if __name__ == "__main__":
    concentration()
    signals()
    gains()
    lag_comparison()
