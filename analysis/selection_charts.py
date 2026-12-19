"""Build the feature-selection atlas from the aggregate results, without a model cache."""

import argparse
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl

from analysis.jepa_charts import BLUE, DATES, GOLD, GRAY, INK, RED, SCALE, TEAL, duo, title
from analysis.selection_data import KGRID, PUBLIC, WORK


def read(key: str) -> pl.DataFrame:
    return pl.read_csv(FOLDER / f"{key}.csv", infer_schema_length=None)


def lookup(key: str = "mae") -> dict:
    return dict(read("summary").select("arm", key).iter_rows())


def bars(
    fig: go.Figure,
    labels: list[str],
    values: list | np.ndarray,
    col: int,
    color: str = TEAL,
    fmt: str = ".2f",
) -> None:
    fig.add_trace(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=color,
            showlegend=False,
            texttemplate="%{x:" + fmt + "}",
            textposition="auto",
            textangle=0,
        ),
        1,
        col,
    )
    fig.update_yaxes(autorange="reversed", row=1, col=col)


def heat(
    matrix: np.ndarray, labels: list[str], caption: str, sub: str, cols: list[str] = DATES
) -> go.Figure:
    cap = max(0.0001, float(np.quantile(abs(matrix), 0.95)))
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=cols,
            y=labels,
            zmin=-cap,
            zmax=cap,
            colorscale=SCALE,
            xgap=2,
            ygap=2,
            texttemplate="%{z:+.2f}",
            textfont=dict(color=INK, size=14),
            showscale=False,
            hovertemplate="%{y} · %{x}<br>%{z:+.3f} milli-bp<extra></extra>",
        )
    )
    fig.update_xaxes(side="top", type="category")
    fig.update_yaxes(autorange="reversed")
    return title(fig, caption, sub, height=165 + 40 * len(labels), left=224, top=124, bottom=30)


def structure() -> go.Figure:
    r = read("ranks")
    fig = duo("Encoded columns per source", "Distinct columns after pruning")
    t = (
        r.group_by("source")
        .agg((pl.len() / 4).alias("fields"), (pl.col("unique_train").sum() / 4).alias("kept"))
        .sort("fields", descending=True)
    )
    for key, label, color in [
        ("fields", "Original", BLUE),
        ("kept", "Training representatives", TEAL),
    ]:
        fig.add_trace(
            go.Bar(
                name=label,
                x=t["source"],
                y=t[key],
                marker_color=color,
                texttemplate="%{y:.0f}",
                textposition="outside",
            ),
            1,
            1,
        )
    u = read("subsets").group_by("arm").agg(pl.col("k").mean())
    k = dict(u.iter_rows())
    names = ["unique", "active", "rho0.995", "clusters", "rho0.95", "rho0.8"]
    bars(
        fig,
        ["Exact", "Active", "|r| < .995", "Star groups", "|r| < .95", "|r| < .80"],
        [k["path_" + j] for j in names],
        2,
        BLUE,
        ".0f",
    )
    fig.update_yaxes(range=[0, 870], row=1, col=1)
    return title(
        fig,
        "How much of the panel repeats?",
        "Counts averaged over the four training histories. Pruning at each "
        "correlation threshold starts from the exact representatives.",
        bottom=115,
    )


def relevance() -> go.Figure:
    fig = duo("All eligible fields", "Strong individual signals", 0.145)
    r = (
        read("ranks")
        .group_by("name", "excluded_from_clean")
        .agg(pl.col("mi", "gain", "train").mean())
        .sort("gain", descending=True)
    )
    for excluded, color, label in [
        (False, BLUE, "Independent panel"),
        (True, RED, "Excluded from independent panel"),
    ]:
        d = r.filter(pl.col("excluded_from_clean") == excluded)
        fig.add_trace(
            go.Scatter(
                x=d["mi"] * 1000,
                y=d["gain"] * 1000,
                mode="markers",
                marker=dict(size=7, color=color, opacity=0.57),
                name=label,
                text=d["name"],
                hovertemplate="%{text}<br>%{x:.2f} mnats · %{y:.2f} milli-bp<extra></extra>",
            ),
            1,
            1,
        )
    sub = r.filter(~pl.col("excluded_from_clean")).head(9)
    bars(fig, sub["name"].to_list(), sub["gain"].to_numpy() * 1000, 2, TEAL, ".1f")
    fig.update_xaxes(title_text="Training mutual information (millinats)", row=1, col=1)
    fig.update_yaxes(title_text="Forward gain vs zero (milli-bp)", row=1, col=1)
    fig.update_xaxes(title_text="Forward gain vs zero (milli-bp)", row=1, col=2)
    return title(
        fig,
        "Detecting dependence and predicting the median",
        "One point per field, equal weight per window. The right panel excludes prior "
        "model outputs and related controls.",
        bottom=132,
        height=586,
    )


def interactions() -> go.Figure:
    t = (
        read("pairs")
        .group_by("left", "right", "shrink")
        .agg((1000 * (pl.col("add") - pl.col("joint"))).mean().alias("gain"))
        .sort("shrink", "left", "right")
    )
    tags = dict(
        signed_auction_share="Auction",
        book_pressure="Book",
        wap_return_60s="Return",
        spread_bps="Spread",
        seconds_in_bucket="Clock",
        reference_gap="Ref. gap",
        matched_growth="Matching",
        auction_share_revision_10s="Revision",
        f00_base_prediction="Prior",
    )
    labels = [tags[a] + " / " + tags[b] for a, b in t.head(12).select("left", "right").iter_rows()]
    z = t["gain"].to_numpy().reshape(2, -1).T
    order = np.argsort(-z[:, 0])
    return heat(
        z[order],
        [labels[i] for i in order],
        "Which two-way tables beat an additive forecast?",
        "Mean forward gain in milli-bp. Positive favors the joint forecast. Columns "
        "vary the support penalty in the joint table.",
        ["50 pseudo-observations", "500 pseudo-observations"],
    )


def budget() -> go.Figure:
    fig = go.Figure()
    v = lookup()

    def curve(k: str) -> list[float]:
        return [v[f"path_size_{k}_{n}"] for n in KGRID]

    random = np.array([curve(f"random{i}") for i in range(5)])
    for j, values in enumerate((random.max(0), random.min(0))):
        fig.add_trace(
            go.Scatter(
                x=KGRID,
                y=values,
                mode="lines",
                line_width=0,
                fill="tonexty" if j else "none",
                fillcolor="rgba(86,107,129,.18)",
                hoverinfo="skip",
                showlegend=False,
            )
        )
    fig.add_trace(
        go.Scatter(
            x=KGRID, y=random.mean(0), line=dict(color=GRAY, dash="dot"), name="Random · five draws"
        )
    )
    for key, name, color in [
        ("tree", "Tree", TEAL),
        ("shap", "SHAP", BLUE),
        ("stable", "Stability", INK),
        ("mi", "Mutual information", RED),
    ]:
        fig.add_trace(
            go.Scatter(
                x=KGRID,
                y=curve(key),
                mode="lines+markers",
                line_color=color,
                name=name,
                hovertemplate="%{x} fields · %{y:.6f}<extra>" + name + "</extra>",
            )
        )
    fig.update_xaxes(
        type="log",
        tickvals=[k for k in KGRID if k != 1252],
        title_text="Field budget · logarithmic scale",
    )
    fig.update_yaxes(title_text="Forward MAE (bp)")
    return title(
        fig,
        "Tiny panels depend on the selector",
        "All 1,384 fields are eligible, including prior predictions. The ribbon spans "
        "the five random subsets at each budget.",
        height=574,
        bottom=134,
    )


def spectrum() -> go.Figure:
    fig = duo("Training variance explained", "Forward error by retained dimension")
    for n, t in enumerate(read("spectrum").sort("start", "component").partition_by("start")):
        fig.add_trace(
            go.Scatter(
                x=t["component"],
                y=t["cumulative"],
                line=dict(color=[TEAL, BLUE, GOLD, RED][n], width=1.6),
                showlegend=False,
                name=DATES[n],
            ),
            1,
            1,
        )
    v = lookup()
    for key, count, label, color in [
        ("numeric_pca", [16, 32, 101, 250, 1032], "Numeric PCA", TEAL),
        ("pca", [16, 32, 101, 250, 1384], "Response PCA", RED),
        ("krylov", [1, 4, 8, 16, 32], "Supervised Krylov", BLUE),
    ]:
        y = [v["path_" + key + str(k)] if k != 1384 else v["path_full"] for k in count]
        fig.add_trace(
            go.Scatter(x=count, y=y, mode="lines+markers", line_color=color, name=label), 1, 2
        )
    fig.update_yaxes(tickformat=".0%", title_text="Cumulative share", row=1, col=1)
    fig.update_yaxes(title_text="MAE (bp)", row=1, col=2)
    fig.update_xaxes(
        type="log", title_text="Dimensions retained", tickvals=[1, 4, 16, 32, 101, 250, 1032]
    )
    return title(
        fig,
        "Variance coverage does not determine the best forecast",
        "Four nearly overlapping spectra at left. Each curve at right has its own "
        "input representation and ridge readout.",
        height=548,
        bottom=124,
    )


def rankings() -> go.Figure:
    t = read("stability").join(read("summary"), on="arm").sort("gain", descending=True)
    fig = duo(
        "Gain against the original 101 (milli-bp)", "Fields common to all four selections", 0.17
    )
    names = [
        x.removeprefix("path_top_")
        .replace("path_mrmr_mi", "discrete mRMR")
        .replace("conditional_score", "conditional")
        .replace("neural", "integrated gradients")
        .replace("strong", "strong elastic")
        for x in t["arm"]
    ]
    bars(fig, names, 1000 * t["gain"].to_numpy(), 1, BLUE)
    bars(fig, names, t["common"].to_numpy(), 2, TEAL, "d")
    return title(
        fig,
        "Stable membership and low MAE are different objectives",
        "99 selected fields plus stock and clock. Scores exclude prior model outputs "
        "and exact training duplicates.",
        height=878,
        left=155,
        bottom=58,
    )


def wrappers() -> go.Figure:
    t = read("wrappers")
    keys = ["forward", "backward", "recursive", "floating", "random_search"]
    z = []
    for k in keys:

        def series(key: str) -> np.ndarray:
            return t.filter(pl.col("method") == key).sort("start")["inner"].to_numpy()

        w = read("windows").filter(pl.col("arm") == "wrap_" + k).sort("start")
        z.append([np.mean(series("static") - series(k)), *w["gain"].to_list()])
    return heat(
        1000 * np.array(z),
        ["Forward", "Backward", "Recursive", "Floating", "Random search"],
        "Did the inner search survive the next month?",
        "Gain in milli-bp vs keeping all 85 static fields. The left column averages "
        "inner scores. The remaining columns are forward tests.",
        ["Inner mean", *DATES],
    )


def families() -> go.Figure:
    v = lookup()
    groups = sorted(
        [k.removeprefix("path_expert_") for k in v if k.startswith("path_expert_")],
        key=lambda k: v["path_expert_" + k],
    )
    fig = duo("Family + stock and clock · MAE (bp)", "Cost of removing family (milli-bp)", 0.15)
    fig.add_trace(
        go.Scatter(
            y=groups,
            x=[v["path_expert_" + k] for k in groups],
            mode="markers",
            marker=dict(size=11, color=BLUE),
            showlegend=False,
        ),
        1,
        1,
    )
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    bars(fig, groups, np.array([v["path_drop_" + k] - v["path_full"] for k in groups]) * 1000, 2)
    return title(
        fig,
        "A useful family can be replaceable",
        "All other families are refit at right. Positive means removal raised MAE. "
        "Prior prediction features dominate the deletion test.",
        height=656,
        left=118,
        bottom=50,
    )


def lineage() -> go.Figure:
    fig = go.Figure()
    v = lookup()
    groups = ["history", "catalogue", "eda", "wide", "benchmark"]
    for control, prefix, label, color in [
        ("full", "without_", "All 1,384", BLUE),
        ("clean", "clean_no_", "Independent 1,252", TEAL),
    ]:
        values = [1000 * (v["path_" + prefix + k] - v["path_" + control]) for k in groups]
        fig.add_trace(
            go.Bar(
                x=["Target history", "Synthetic index", "EDA", "Original wide", "Benchmark"],
                y=values,
                name=label,
                marker_color=color,
                texttemplate="%{y:+.3f}",
                textposition="outside",
                cliponaxis=False,
            )
        )
    fig.update_yaxes(title_text="Increase after removal (milli-bp)", range=[-2, 16])
    return title(
        fig,
        "What can prior forecasts replace?",
        "Cost of deleting each source and refitting the remaining fields. "
        "The original wide deletion keeps stock and clock.",
        bottom=110,
    )


def stability() -> go.Figure:
    t = read("windows").sort("start")
    keys = ["stable", "strong", "separation", "pearson", "mi", "shap", "tree", "neural", "residual"]
    labels = [
        "Stability",
        "Strong elastic",
        "Median separation",
        "Pearson",
        "Mutual information",
        "SHAP",
        "Tree",
        "Integrated gradients",
        "Residual",
    ]
    z = np.stack([t.filter(pl.col("arm") == "path_top_" + k)["gain"].to_numpy() for k in keys])
    return heat(
        1000 * z,
        labels,
        "Which selections survived the final window?",
        "Gain in milli-bp vs the original additive 101. Each selector picks 99 "
        "independent representatives plus stock and clock.",
    )


def pruning() -> go.Figure:
    w = read("windows").sort("start")
    t = read("subsets")
    base = w.filter(pl.col("arm") == "path_full")["mae"].to_numpy()
    keys = ["unique", "active", "rho0.995", "rho0.95", "clusters", "rho0.8"]
    names = [
        "Exact",
        "Active",
        "Similarity < .995",
        "Similarity < .95",
        "Star groups",
        "Similarity < .8",
    ]
    z = []
    labels = []
    for k, name in zip(keys, names, strict=True):
        key = "path_" + k
        count = np.mean(t.filter(pl.col("arm") == key)["k"].to_numpy())
        labels.append(f"{name} · {count:,.0f}")
        z.append(base - w.filter(pl.col("arm") == key)["mae"].to_numpy())
    return heat(
        1000 * np.stack(z),
        labels,
        "What does pruning cost?",
        "Gains in milli-bp vs all 1,384 inputs. Each row gives the mean retained "
        "field count. Red indicates higher MAE.",
    )


def reliability() -> go.Figure:
    fig = duo("Fields passing a training diagnostic", "Top-100 retention under perturbation", 0.16)
    r = read("ranks").sort("start")
    for key, label, color in [
        ("p", "Unadjusted", GRAY),
        ("bh", "BH", BLUE),
        ("adjusted", "Max statistic", TEAL),
    ]:
        counts = r.group_by("start").agg((pl.col(key) <= 0.05).sum()).sort("start")
        fig.add_trace(go.Bar(x=DATES, y=counts[key], name=label, marker_color=color), 1, 1)
    t = read("stress").group_by("change").agg(pl.col("common").mean()).sort("common")
    bars(
        fig,
        ["Sign only", "Zero tail", "Inflate X", "Cap Y", "Zero X"],
        t["common"].to_numpy(),
        2,
        GOLD,
        ".1%",
    )
    fig.update_xaxes(range=[0, 1], tickformat=".0%", row=1, col=2)
    fig.update_yaxes(title_text="Count at 5% cutoff", row=1, col=1)
    return title(
        fig,
        "Screening sensitivity has two scales",
        "Five-day sign flips at left are a reference under symmetry assumptions. "
        "Retention at right compares perturbed and original scores.",
        height=532,
        bottom=110,
    )


def importance() -> go.Figure:
    r = (
        read("ranks")
        .filter(pl.col("permutation").is_finite())
        .group_by("name")
        .agg(pl.len(), pl.col("permutation", "conditional").mean())
        .filter(pl.col("len") >= 2)
        .sort("permutation", descending=True)
        .head(10)
    )
    fig = go.Figure()
    for key, color, label in [
        ("permutation", BLUE, "Within snapshot"),
        ("conditional", TEAL, "Within snapshot and one other feature bin"),
    ]:
        fig.add_trace(
            go.Bar(
                x=r[key] * 1000,
                y=r["name"],
                name=label,
                marker_color=color,
                orientation="h",
                customdata=r["len"],
                hovertemplate="%{y} · %{x:.2f} milli-bp · %{customdata} histories<extra></extra>",
            )
        )
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="MAE increase (milli-bp)")
    return title(
        fig,
        "The cost of breaking a signal depends on what stays fixed",
        "Historical split of a reduced tree model. Only fields measured at two or "
        "more origins. The conditional shuffle is approximate.",
        height=625,
        left=198,
        bottom=132,
    )


def slices() -> go.Figure:
    t = (
        read("segments")
        .group_by("arm", "slice")
        .agg((pl.col("loss").sum() / pl.col("n").sum()).alias("mae"))
    )
    cols = [
        "early",
        "release",
        "middle",
        "late",
        "spread_low",
        "spread_high",
        "noise_low",
        "noise_high",
        "major",
        "tail",
    ]
    v = {(k, s): m for k, s, m in t.iter_rows()}
    keys = ["tree", "stable", "plus", "tree200", "residual", "mrmr", "neural"]
    z = np.array([[v["s8_wide_2026", s] - v["s8_" + k + "_2026", s] for s in cols] for k in keys])
    return heat(
        z.T * 1000,
        [
            "0-230 s",
            "240-290 s",
            "300-480 s",
            "490-540 s",
            "Tight spread",
            "Wide spread",
            "Low noise",
            "High noise",
            "Major stocks",
            "Target tail",
        ],
        "Where do the alternative S8 selections help?",
        "Difference vs S8 on the original 101, in milli-bp. Red means worse. Slices "
        "overlap. The target tail is retrospective.",
        ["Tree", "Stable", "+49", "Tree 200", "Residual", "mRMR proxy", "IG"],
    )


PICKS = {
    "s8_compact_2026": "S8 · 35",
    "s8_random0_2026": "S8 · random",
    "s8_tree_2026": "S8 · tree",
    "s8_tree200_2026": "S8 · tree 200",
    "s8_stable_2026": "S8 · stability",
    "s8_mrmr_2026": "S8 · mRMR proxy",
    "s8_residual_2026": "S8 · residual",
    "s8_neural_2026": "S8 · integrated gradients",
    "s8_plus_2026": "S8 · original + 49",
    "s8_full_2026": "S8 · all",
    "s8_wide_mean": "S8 · original, three seeds",
    "s8_tree_mean": "S8 · tree, three seeds",
    "s8_plus_mean": "S8 · +49, three seeds",
    "cb_tree": "CatBoost · tree",
    "cb_stacked": "CatBoost · with priors",
    "cb_plus": "CatBoost · original + 49",
    "a5_tree": "A5 · tree",
    "a5_plus": "A5 · original + 49",
}


def refits() -> go.Figure:
    t = read("windows").sort("start")
    z = np.array([t.filter(pl.col("arm") == key)["gain"].to_list() for key in PICKS])
    return heat(
        z * 1000,
        list(PICKS.values()),
        "Feature selection behaves differently across models",
        "Full-history refits. Positive values are MAE savings in milli-bp against "
        "each architecture's 101-field control.",
    )


def mix() -> go.Figure:
    t = read("summary").filter(pl.col("arm").is_in(list(PICKS))).sort("blend_gain", descending=True)
    fig = go.Figure()
    for k, label, color in [
        ("s8", "Supervised S8", TEAL),
        ("cb", "CatBoost", BLUE),
        ("a5", "Context A5", GOLD),
    ]:
        g = t.filter(pl.col("arm").str.starts_with(k))
        v = g["blend_gain"].to_numpy() * 1000
        fig.add_trace(
            go.Scatter(
                x=v,
                y=[PICKS[x] for x in g["arm"]],
                mode="markers",
                marker=dict(size=9, color=color),
                name=label,
                error_x=dict(
                    type="data",
                    array=g["blend_hi"].to_numpy() * 1000 - v,
                    arrayminus=v - g["blend_lo"].to_numpy() * 1000,
                    thickness=1.7,
                    width=4,
                ),
                hovertemplate="%{y} · %{x:.3f} milli-bp<extra></extra>",
            )
        )
    fig.update_yaxes(
        categoryorder="array", categoryarray=[PICKS[x] for x in t["arm"]], autorange="reversed"
    )
    fig.add_vline(x=0, line_color=INK, line_dash="dot")
    fig.update_xaxes(title_text="MAE gain vs 6.095948 (milli-bp) · right is better")
    fig.update_layout(legend_y=-0.13)
    return title(
        fig,
        "Should a different panel take the 10% ensemble slot?",
        "Fixed 90% anchor. Paired 95% intervals resample five-day blocks within "
        "windows. Intervals exclude search and refit uncertainty.",
        height=788,
        left=226,
        bottom=130,
    )


def seed_panel() -> go.Figure:
    t = read("summary")
    fig = duo("Standalone S8 MAE (bp)", "Ensemble MAE (bp)", 0.12)
    for n, label, color in [
        ("wide", "Original 101", TEAL),
        ("tree", "Tree 101", BLUE),
        ("plus", "Original + 49", RED),
    ]:
        keys = [f"s8_{n}_{s}" for s in [2026, 2027, 2028, "mean"]]
        for i, key in enumerate(["mae", "blend"]):
            v = dict(t.select("arm", key).iter_rows())
            fig.add_trace(
                go.Scatter(
                    y=[v[k] for k in keys],
                    x=["Seed 2026", "Seed 2027", "Seed 2028", "Mean pred."],
                    name=label,
                    line_color=color,
                    marker_size=10,
                    legendgroup=n,
                    showlegend=not i,
                    mode="markers+lines",
                ),
                1,
                i + 1,
            )
    fig.update_yaxes(tickformat=".4f")
    return title(
        fig,
        "Averaging seeds can change the decision",
        "Each marker pools 1,319,944 forward labels. Mean pred. averages forecasts "
        "before computing MAE.",
        height=500,
        bottom=115,
    )


def allocation() -> go.Figure:
    t = read("matched").filter(pl.col("block") == 5)
    fig = duo("Original 101 across seeds", "Three-seed averages across panels")
    for n, panels in enumerate(
        [
            ["wide_2026", "wide_2027", "wide_2028", "wide_mean"],
            ["wide_mean", "plus_mean", "tree_mean"],
        ]
    ):
        for k, key in enumerate(panels):
            label = {
                "wide_mean": "Original mean",
                "tree_mean": "Tree mean",
                "plus_mean": "+49 mean",
            }.get(key, key[-4:])
            d = dict(t.select("arm", "mae").iter_rows())
            color = [BLUE, GOLD, RED, TEAL][k] if not n else [TEAL, GOLD, RED][k]
            v = [d[f"s8_{key}_share{i}"] for i in (5, 10, 20)]
            fig.add_trace(
                go.Scatter(
                    x=[5, 10, 20],
                    y=v,
                    name=label,
                    line_color=color,
                    mode="lines+markers",
                    marker_size=9,
                    showlegend=not (n and k == 0),
                ),
                1,
                n + 1,
            )
    fig.update_xaxes(tickvals=[5, 10, 20], ticksuffix="%", title_text="S8 share of forecast")
    fig.update_yaxes(tickformat=".4f", range=[6.0935, 6.0997])
    fig.update_yaxes(title_text="MAE (bp)", row=1, col=1)
    return title(
        fig,
        "Changing the allocation with the same features",
        "Both panels use the same scale. The rest of the blend is split equally "
        "between archived CatBoost and Huber A5.",
        height=540,
        bottom=135,
    )


def forward() -> go.Figure:
    t = read("forward_days").filter(pl.col("seed") == "2026", pl.col("date") < 480).sort("date")
    days = t["date"].to_numpy()
    gain = 1000 * t["gain"].to_numpy()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=days,
            y=gain,
            marker_color=[TEAL if g > 0 else RED for g in gain],
            customdata=t.select("old", "new").to_numpy(),
            hovertemplate="Date %{x} · %{y:+.3f} milli-bp<br>45/45/10 · %{customdata[0]:.6f}"
            "<br>40/40/20 · %{customdata[1]:.6f}<extra></extra>",
            showlegend=False,
        )
    )
    for block, part in enumerate(gain.reshape(6, 5)):
        left = days[5 * block] - 0.4
        fig.add_trace(
            go.Scatter(
                x=[left, left + 4.8],
                y=[part.mean()] * 2,
                mode="lines",
                line=dict(color=INK, width=4),
                name="Five-date average",
                showlegend=False,
                hovertemplate="Block mean · %{y:+.3f} milli-bp<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_color=GRAY, line_width=1)
    fig.update_xaxes(title_text="Forward date ID", tickmode="linear", dtick=1, tickangle=-45)
    fig.update_yaxes(title_text="MAE saved (milli-bp)")
    return title(
        fig,
        "When did the higher S8 allocation help?",
        "Positive bars favor 40/40/20 over 45/45/10. Dark lines show five-date averages. "
        "Each date contains 11,000 scored rows.",
        height=480,
        bottom=95,
    )


def forward_clock() -> go.Figure:
    t = read("forward_clock")
    rows = []
    for period in ("450-479", "480"):
        for seed in ("2026", "2027", "2028", "mean"):
            rows.append(
                t.filter(pl.col("period") == period, pl.col("seed") == seed)
                .sort("first")["gain"]
                .to_numpy()
            )
    labels = [
        f"{p} · {k}"
        for p in ["450-479", "480 only"]
        for k in ["S8 2026", "S8 2027", "S8 2028", "Mean forecast"]
    ]
    return heat(
        np.array(rows) * 1000,
        labels,
        "Where does the gain come from?",
        "MAE saved by 40/40/20 in milli-bp. The lower half covers just one date. "
        "Only the S8 initialization varies.",
        ["0-230 s", "240-290 s", "300-480 s", "490-540 s"],
    )


FOLDER: Path = PUBLIC
CATALOG = {
    "structure": structure,
    "relevance": relevance,
    "interactions": interactions,
    "budget": budget,
    "spectrum": spectrum,
    "rankings": rankings,
    "pruning": pruning,
    "stability": stability,
    "wrappers": wrappers,
    "families": families,
    "lineage": lineage,
    "allocation": allocation,
    "reliability": reliability,
    "importance": importance,
    "slices": slices,
    "refits": refits,
    "mix": mix,
    "seeds": seed_panel,
    "forward": forward,
    "forward_clock": forward_clock,
}


def render(names: list[str]) -> None:
    chosen = names or list(CATALOG)
    figs: list[go.Figure | dict] = [CATALOG[k]() for k in chosen]
    for name, fig in zip(chosen, figs, strict=True):
        assert isinstance(fig, go.Figure)
        fig.write_html(
            str(FOLDER / f"{name}.html"), include_plotlyjs="cdn", div_id="selection-" + name
        )
    pio.write_images(figs, [str(FOLDER / f"{k}.png") for k in chosen], scale=1.2)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preview", action="store_true")
    p.add_argument("figures", nargs="*")
    args = p.parse_args()
    if args.preview:
        FOLDER = WORK / "preview"
    render(args.figures)
