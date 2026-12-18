"""Publication plots made entirely from the public aggregate tables."""

import argparse

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from analysis.outlier_inventory import PUBLIC
from analysis.tune_panels import FOLDS

INK, TEAL, RED, GOLD, BLUE, PURPLE = (
    "#122c40",
    "#00786a",
    "#b8432a",
    "#ae7717",
    "#3867ac",
    "#795793",
)
PALETTE = [BLUE, TEAL, PURPLE, RED]
DATES = [f"{s}-{s + 29}" for s in FOLDS]


def table(name):
    f = pl.read_csv(PUBLIC / f"{name}.csv", infer_schema_length=None)
    return f.filter(pl.col("start") < 450) if "start" in f.columns else f


def style(fig, title, caption, h=510, left=90):
    fig.update_layout(
        template="plotly_white",
        font=dict(family="Segoe UI, Arial", size=14, color=INK),
        title=dict(
            text=f"<b>{title}</b><br><span style='font-size:15px;color:#455e70'>{caption}</span>",
            x=0.035,
            y=1 - 40 / h,
            xanchor="left",
            yanchor="top",
            font_size=23,
        ),
        legend=dict(orientation="h", x=0, y=-0.20, xanchor="left", yanchor="top", font_size=13),
        height=h,
        width=1140,
        margin=dict(t=142, l=left, r=48, b=116),
        hovermode="closest",
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    fig.update_xaxes(gridcolor="#e4edf2", zerolinecolor="#94abbb", showline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e4edf2", zerolinecolor="#94abbb", showline=False, automargin=True)
    fig.update_annotations(font_size=16, font_color=INK)
    return fig


def duo(a, b, gap=0.12):
    return make_subplots(rows=1, cols=2, horizontal_spacing=gap, subplot_titles=[a, b])


def line(x, y, label, color, legend=True, dash=None):
    return go.Scatter(
        x=x,
        y=y,
        name=label,
        line=dict(color=color, width=2.6, dash=dash),
        marker_size=6,
        mode="lines+markers",
        showlegend=legend,
        legendgroup=label,
    )


def burden():
    fig = duo(
        "Fraction of rows, absolute error and squared error", "Where the absolute error comes from"
    )
    z = table("strata").group_by("group").agg(pl.col("n", "absolute", "squared").sum())
    tail = z.filter(pl.col("group") == "tail").row(0, named=True)
    total = z.filter(pl.col("group") == "all").row(0, named=True)
    pct = [tail[k] / total[k] for k in ("n", "absolute", "squared")]
    fig.add_trace(
        go.Bar(
            x=["Rows", "Absolute", "Squared"],
            y=pct,
            marker_color=[BLUE, TEAL, RED],
            text=pct,
            texttemplate="%{text:.2%}",
            textposition="outside",
            showlegend=False,
        ),
        1,
        1,
    )
    e = (
        table("errors")
        .filter((pl.col("model") == "blend") & pl.col("group").str.starts_with("bucket"))
        .group_by("group")
        .agg(pl.col("absolute", "n").sum())
        .sort("group")
    )
    names = ["0-50", "50-90", "90-95", "95-99", "99-99.9", "99.9+"]
    y = e["absolute"] / total["absolute"]
    fig.add_trace(
        go.Bar(
            y=names,
            x=y,
            marker_color=[TEAL] * 4 + [RED] * 2,
            orientation="h",
            text=y,
            texttemplate="%{text:.1%}",
            textposition="outside",
            showlegend=False,
        ),
        1,
        2,
    )
    fig.update_yaxes(tickformat=".0%", range=[0, 0.34], row=1, col=1)
    fig.update_yaxes(autorange="reversed", type="category", row=1, col=2)
    fig.update_xaxes(
        tickformat=".0%",
        range=[0, 0.57],
        title="Share by historical |y| percentile band",
        row=1,
        col=2,
    )
    return style(
        fig,
        "Large moves account for 7.24% of the blend's absolute error",
        "Left · outcomes above the training 99th percentile of |y|. "
        "Right · all 1,319,944 scored rows on dates 330-449.",
        495,
    ).update_layout(margin_b=78)


def context():
    fig = duo("By auction second", "By stock, ordered by absolute-tail frequency")
    for col, axis in enumerate(["seconds_in_bucket", "stock_id"], 1):
        a = (
            table("segments")
            .filter(pl.col("axis") == axis)
            .group_by("level")
            .agg(pl.col("tail", "x", "local", "n").sum())
        )
        a = a.sort("level") if col == 1 else a.sort(["tail", "level"], descending=[True, False])
        x = a["level"] if col == 1 else np.arange(1, 201)
        for key, label, color in [
            ("tail", "Large |y|", RED),
            ("local", "Unusual y for stock and phase", BLUE),
            ("x", "Calibrated X flag", TEAL),
        ]:
            tr = line(x, a[key] / a["n"], label, color, col == 1)
            tr.update(
                mode="lines",
                customdata=a["level"],
                hovertemplate=axis + " %{customdata} · %{y:.2%}",
            )
            fig.add_trace(tr, 1, col)
    fig.add_vline(x=300, line_dash="dot", line_color=INK, row=1, col=1)
    fig.update_xaxes(title="Seconds in bucket", row=1, col=1)
    fig.update_xaxes(title="Rank out of 200 stocks", row=1, col=2)
    fig.update_yaxes(tickformat=".1%")
    return style(
        fig,
        "The clock and stock identity change what counts as extreme",
        "Fold-specific P99 thresholds. The dotted line marks the first indicative prices. "
        "Each stock keeps its rank across all three curves.",
        555,
    )


def detectors():
    fig = duo("Frequency versus tail precision", "Which input sets off the alarm?", 0.24)
    z = (
        table("scores")
        .group_by("method")
        .agg(pl.col("flagged", "total", "tail_hits", "tail").sum(), pl.col("roc").mean())
    )
    for keys, label, color in [
        (["shrink", "mcd", "pca", "local", "autoencoder", "isolation"], "Multivariate", PURPLE),
        (["weighted", "loo", "xs"], "Same tick", BLUE),
        (["balanced"], "Calibrated", TEAL),
    ]:
        a = z.filter(pl.col("method").is_in(keys)).sort("method")
        fig.add_trace(scatter(a, label, color), 1, 1)
        z = z.filter(~pl.col("method").is_in(keys))
    fig.add_trace(scatter(z, "Historical", GOLD), 1, 1)
    fig.add_hline(y=13327 / 1319944, line_dash="dot", line_color=INK, row=1, col=1)
    a = (
        table("leaders")
        .group_by("field", "rule")
        .agg(pl.col("rows").sum())
        .pivot(index="field", on="rule", values="rows")
        .sort("balanced")
    )
    for k, label, color in [("balanced", "Calibrated maximum", TEAL), ("raw", "Raw maximum", RED)]:
        fig.add_trace(
            go.Bar(
                y=[
                    t.replace("auction_share_revision_10s", "share revision").replace("_", " ")
                    for t in a["field"]
                ],
                x=a[k] / a[k].sum(),
                name=label,
                marker_color=color,
                orientation="h",
            ),
            1,
            2,
        )
    fig.update_xaxes(tickformat=".1%", title="Flag rate", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", title="Fraction flagged with large |y|", row=1, col=1)
    fig.update_xaxes(tickformat=".0%", title="Share of all alarms", row=1, col=2)
    return style(
        fig,
        "How often does an unusual input precede a large move?",
        "Each detector uses its training P99. The dotted line is the pooled tail rate. "
        "Hover for detector names and mean AUC.",
        590,
    ).update_layout(barmode="group")


def scatter(a, label, color):
    return go.Scatter(
        x=a["flagged"] / a["total"],
        y=a["tail_hits"] / a["flagged"],
        mode="markers",
        name=label,
        text=a["method"],
        customdata=a["roc"],
        marker=dict(size=12, color=color, line_width=1, line_color="white"),
        hovertemplate="%{text} · flagged %{x:.2%}<br>Precision %{y:.2%}"
        " · AUC %{customdata:.3f}<extra></extra>",
    )


def peers():
    fig = duo(
        "Average absolute change in the far-gap statistic", "Largest change in any one snapshot"
    )
    z = (
        table("propagation")
        .filter(pl.col("field") == "far_gap")
        .group_by("method")
        .agg(pl.col("mean").mean(), pl.col("maximum").max())
        .sort("mean")
    )
    for j, k in enumerate(["mean", "maximum"], 1):
        fig.add_trace(
            go.Bar(
                y=z["method"],
                x=z[k],
                text=z[k],
                textposition="outside",
                texttemplate="%{text:.2f}",
                orientation="h",
                marker_color=[TEAL] * 5 + [RED] * 2,
                showlegend=False,
            ),
            1,
            j,
        )
        fig.update_xaxes(
            type="log",
            range=[-1.3, 1.12] if j == 1 else [0.25, 3.2],
            dtick=1,
            title="Absolute change, bps · log scale",
            row=1,
            col=j,
        )
    return style(
        fig,
        "One far price can move the index-weighted average by 514 bps",
        "Replace only the stock farthest from the same-tick median with that median. "
        "Each method sees the same 3,000 snapshots.",
        510,
        115,
    ).update_layout(margin_b=85)


def risk():
    fig = duo("Calibration for |y| above 20 bps", "Blend error across risk deciles")
    z = (
        table("strata")
        .filter(pl.col("group").str.starts_with("risk_"))
        .with_columns(rank=pl.col("group").str.slice(5).cast(pl.Int32))
    )
    for j, s in enumerate(FOLDS):
        a = z.filter(pl.col("start") == s).sort("rank")
        fig.add_trace(line(a["p"], a["event"], DATES[j], PALETTE[j]), 1, 1)
        fig.add_trace(line(a["rank"], a["mae"], DATES[j], PALETTE[j], False), 1, 2)
    fig.add_trace(
        line([0, 0.18], [0, 0.18], "Perfect calibration", INK, True, "dot").update(mode="lines"),
        1,
        1,
    )
    fig.update_xaxes(title="Mean predicted risk", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title="Observed rate", tickformat=".0%", row=1, col=1)
    fig.update_xaxes(title="Risk decile · lowest to highest", dtick=1, row=1, col=2)
    fig.update_yaxes(title="MAE, bps", row=1, col=2)
    return style(
        fig,
        "The risk score separates quiet and expensive rows",
        "Each dot uses one validation decile. Probabilities come from the preceding 60 dates. "
        "A high probability carries no direction.",
        550,
    )


def field_chart():
    fig = duo("Highest rates beyond ±6", "Rate of saturated cells by source")
    z = table("fields").filter(pl.col("kind") == "numeric")

    def rates(axis):
        return (
            z.group_by(axis)
            .agg(pl.col("cap_valid", "cap_train", "train", "visible").sum())
            .with_columns(
                valid=pl.col("cap_valid") / pl.col("visible"),
                fit=pl.col("cap_train") / pl.col("train"),
            )
        )

    for j, key in enumerate(["name", "source"], 1):
        a = rates(key).filter(pl.col("visible") > 0).sort("valid").tail(12)
        for k, label, c in (("fit", "Training history", BLUE), ("valid", "Forward windows", TEAL)):
            fig.add_trace(
                go.Bar(
                    x=a[k],
                    y=a[key],
                    name=label,
                    orientation="h",
                    marker_color=c,
                    legendgroup=label,
                    showlegend=j == 1,
                ),
                1,
                j,
            )
    fig.update_xaxes(tickformat=".2%")
    return style(
        fig,
        "Which fields lose their extremes before training?",
        "Fraction of observed values outside ±6 training SD after the original size transforms. "
        "Windows pool by observed cells.",
        600,
        235,
    )


def render(which):
    catalog = {
        "burden": burden,
        "clock": context,
        "detectors": detectors,
        "peers": peers,
        "risk": risk,
        "fields": field_chart,
        **model_figures(),
    }
    names = which or list(catalog)
    figs = [catalog[k]() for k in names]
    for name, fig in zip(names, figs, strict=True):
        fig.write_html(
            str(PUBLIC / f"{name}.html"), include_plotlyjs="cdn", div_id="outlier-" + name
        )
    pio.write_images(figs, [str(PUBLIC / f"{name}.png") for name in names], scale=1.25)


def allocation():
    a = table("allocation").filter(pl.col("period") == "four")
    fig = duo("Fixed blend across 120 dates", "How stable was the gain over 75/25?")
    z = a.filter(pl.col("model") == "fixed")
    weight = z["arm"].cast(pl.Float64)
    fig.add_trace(line(weight, z["mae"], "Pooled MAE", INK, False), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=[0.25, 0.5],
            y=z.filter(pl.col("arm").is_in(["0.25", "0.5"]))["mae"],
            mode="markers",
            marker=dict(size=13, color=[RED, TEAL]),
            name="Reference and challenger",
            showlegend=False,
        ),
        1,
        1,
    )
    for s, label, c in zip(FOLDS, DATES, PALETTE, strict=True):
        fig.add_trace(line(weight, z[f"d{s}"] * 1000, label, c), 1, 2)
    fig.update_xaxes(tickformat=".0%", dtick=0.25, title="TCN share · balance in CatBoost")
    fig.update_yaxes(title="MAE, bps", tickformat=".3f", row=1, col=1)
    fig.update_yaxes(title="Gain, thousandths of a bp", row=1, col=2)
    return style(
        fig,
        "The simpler change was to raise the TCN share for everyone",
        "The red point uses 25% TCN. The green point uses 50%. "
        "On the right, positive values favor changing the mix.",
        545,
    )


def heatmap(frame, names, labels, title, subtitle, clip):
    d = frame.filter(pl.col("model") == "screen", pl.col("seeds") == 1)
    x = [*DATES, "Pooled"]
    values = []
    for name in names:
        row = d.filter(pl.col("arm") == name).row(0, named=True)
        values.append([1000 * row[k] for k in ("d330", "d360", "d390", "d420", "delta")])
    a = np.array(values)
    colors = [[0, "#e38b6f"], [0.5, "#f6f9fa"], [1, "#67b9a6"]]
    fig = go.Figure(
        go.Heatmap(
            x=x,
            y=labels,
            z=a,
            zmin=-clip,
            zmax=clip,
            colorscale=colors,
            texttemplate="%{z:+.2f}",
            textfont=dict(size=14, color=INK),
            xgap=2,
            ygap=2,
            showscale=False,
            hovertemplate="%{x} · %{y} · %{z:+.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return style(fig, title, subtitle, 185 + 33 * len(names), 250).update_layout(
        margin_b=34, margin_t=144
    )


def screen():
    names = [
        "x_cell_add",
        "x_cell_split",
        "x_cell",
        "split3",
        "split6",
        "balanced",
        "peer_mean",
        "peer_winsor",
        "peer_delta_index",
        "x_asinh1",
        "x_tanh1",
        "x_winsor0.001",
        "x_mad",
        "x_gauss",
        "x_rank",
        "drop_x",
        "drop_y",
    ]
    labels = [
        "Add stock-phase scores",
        "Add scores, flags and excess",
        "Replace with scores",
        "Split beyond ±3",
        "Split beyond ±6",
        "Calibrated alerts",
        "Peer mean",
        "Winsorized peer",
        "Index residual only",
        "asinh(z)",
        "tanh(z)",
        "Winsorize 0.1% per side",
        "Median and MAD",
        "Normal scores",
        "Midranks",
        "Remove X alerts",
        "Remove large labels",
    ]
    return heatmap(
        table("ablations"),
        names,
        labels,
        "Which treatments help the smaller network?",
        "Gain in thousandths of a bp versus its control. Green helps. "
        "Colors saturate at ±6. One seed, all training rows.",
        6,
    )


def objectives():
    names = [
        "y_abs20",
        "y_mad3",
        "w_down3_1",
        "w_inverse",
        "w_up2.0",
        "w_flat",
        "loss_huber2",
        "loss_huber6",
        "loss_pseudo2",
        "loss_pseudo6",
        "loss_logcosh2",
        "loss_logcosh6",
        "loss_student2",
        "loss_student6",
        "mix_xyfr",
        "risk_all",
        "soft0.95",
    ]
    labels = [
        "Cap y at ±20",
        "Cap y at ±3 local scales",
        "Downweight · c=3, g=1",
        "Inverse local scale",
        "Double local tail weight",
        "Uniform weights",
        "Huber · 2",
        "Huber · 6",
        "Pseudo-Huber · 2",
        "Pseudo-Huber · 6",
        "Log cosh · 2",
        "Log cosh · 6",
        "Log penalty · 2",
        "Log penalty · 6",
        "X, y, flags and Huber",
        "Six risk estimates",
        "Soft experts at P95",
    ]
    return heatmap(
        table("ablations"),
        names,
        labels,
        "Which changes to the objective survive the next window?",
        "Gain in thousandths of a bp versus weighted MAE. "
        "Colors saturate at ±1.5. Read the values for larger losses.",
        1.5,
    )


def caps():
    z = table("ablations").filter(pl.col("seeds") == 1)
    fig = duo("All 1,384 fields · tighten from ±6 to ±3", "Independent TCN · change the ±6 cap")
    a = z.filter(pl.col("model") == "full")
    fig.add_trace(
        go.Bar(
            x=1000 * a["delta"],
            y=["MLP", "TCN", "Attention", "GRU", "Graph"],
            orientation="h",
            marker_color=RED,
            showlegend=False,
            error_x=dict(
                type="data",
                symmetric=False,
                array=1000 * (a["hi"] - a["delta"]),
                arrayminus=1000 * (a["delta"] - a["lo"]),
                color=INK,
                thickness=1.5,
            ),
        ),
        1,
        1,
    )
    names = ["3", "4", "6", "8", "12", "open"]
    for k, label, c in (("tcn", "TCN", BLUE), ("blend", "75/25 blend", TEAL)):
        m = dict(z.filter(pl.col("model") == k).select("arm", "delta").iter_rows())
        fig.add_trace(
            line(
                ["±3", "±4", "±6", "±8", "±12", "None"],
                [1000 * m.get(n, 0) for n in names],
                label,
                c,
            ),
            1,
            2,
        )
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(title="Gain, thousandths of a bp", row=1, col=1)
    fig.update_yaxes(title="Gain, thousandths of a bp", row=1, col=2)
    fig.update_xaxes(title="Training and inference cap", row=1, col=2)
    return style(
        fig,
        "More aggressive input clipping cost accuracy in all five networks",
        "One seed per comparison. Bars show pointwise 95% paired date-block intervals. "
        "The right panel uses 1,252 fields.",
        555,
        115,
    )


def confirmation():
    z = table("ablations")
    choices = [
        ("screen", "x_cell_add", "Add 13 scores"),
        ("screen", "x_cell_split", "Scores and excess"),
        ("screen", "loss_huber6", "Small net · Huber 6"),
        ("screen", "mix_xyfr", "Joint treatment"),
        ("tree", "tree_risk", "Tree · add risk"),
        ("tree", "tree_y20", "Tree · cap y"),
        ("tree", "tree_robust", "Tree · robust peers + flags"),
        ("tcn", "open", "TCN · no cap"),
        ("tcn", "huber6", "TCN · Huber 6"),
        ("blend", "open", "Blend · no cap"),
        ("blend", "huber6", "Blend · Huber 6"),
    ]
    fig = duo("Development · dates 330-449", "Later replay · dates 450-479", 0.075)
    for j, period, c in [(1, "four", TEAL), (2, "later", BLUE)]:
        rows = []
        for k, arm, _ in choices:
            rows.append(
                z.filter(
                    (pl.col("period") == period)
                    & (pl.col("model") == k)
                    & (pl.col("arm") == arm)
                    & (pl.col("seeds") == (1 if k == "tree" else 3))
                ).row(0, named=True)
            )
        v, lo, hi = (np.array([r[key] * 1000 for r in rows]) for key in ("delta", "lo", "hi"))
        fig.add_trace(
            go.Scatter(
                x=v,
                y=[k for _, _, k in choices],
                mode="markers",
                error_x=dict(
                    type="data",
                    array=hi - v,
                    arrayminus=v - lo,
                    symmetric=False,
                    color=c,
                    thickness=1.7,
                    width=4,
                ),
                marker=dict(size=10, color=c),
                showlegend=False,
            ),
            1,
            j,
        )
        fig.add_vline(x=0, line_color=INK, line_width=1, row=1, col=j)
    fig.update_yaxes(autorange="reversed")
    fig.update_yaxes(showticklabels=False, row=1, col=2)
    fig.update_xaxes(range=[-9, 9], dtick=3, title="Gain, thousandths of a bp")
    return style(
        fig,
        "Did the improvements survive a three-seed replay?",
        "Each row uses its own control. Trees use one fit per window. "
        "Whiskers are pointwise 95% intervals. Positive favors treatment.",
        625,
        224,
    ).update_layout(margin_b=80)


def decision():
    fig = duo("Where the gain came from", "How much the two changes saved over time", 0.16)
    daily = table("contrast_days").filter(pl.col("arm") == "half_huber").sort("date")
    incremental = table("contrast_days").filter(pl.col("arm") == "loss_given_half").sort("date")
    dates = daily["date"].to_numpy()
    n = daily["n"].to_numpy().reshape(-1, 30).sum(1)
    for color, name, gains in [
        (BLUE, "Raise TCN share from 25% to 50%", daily["gain"] - incremental["gain"]),
        (TEAL, "Switch the TCN to Huber at 50%", incremental["gain"]),
    ]:
        fig.add_trace(
            go.Bar(
                x=[*DATES, "450-479*"],
                y=gains.to_numpy().reshape(-1, 30).sum(1) * 1000 / n,
                marker_color=color,
                name=name,
            ),
            1,
            1,
        )
    for label, gains, c in [
        ("Body", daily["gain"] - daily["tail_gain"], INK),
        ("Tail", daily["tail_gain"], RED),
    ]:
        fig.add_trace(line(dates, gains.cum_sum(), label, c).update(mode="lines"), 1, 2)
    fig.add_vline(x=449.5, line_color=INK, line_dash="dot", row=1, col=2)
    fig.update_yaxes(title="Gain, thousandths of a bp", row=1, col=1)
    fig.update_yaxes(title="Cumulative absolute error saved, bp", row=1, col=2)
    fig.update_xaxes(title="Forecast window", tickangle=-15, row=1, col=1)
    fig.update_xaxes(title="Date ID", tickvals=[330, 360, 390, 420, 450, 479], row=1, col=2)
    return style(
        fig,
        "The blend improved on both ordinary and extreme moves",
        "Against 75% CatBoost and 25% MAE-trained TCN. "
        "The asterisk and dotted line mark the later replay.",
        555,
    ).update_layout(barmode="relative", legend_y=-0.29, margin_b=136)


def model_figures():
    return {
        "decision": decision,
        "allocation": allocation,
        "inputs": screen,
        "objectives": objectives,
        "caps": caps,
        "confirmation": confirmation,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("figures", nargs="*")
    render(p.parse_args().figures)
