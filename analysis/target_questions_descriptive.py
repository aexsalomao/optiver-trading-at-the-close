"""Target diagnostics, auction associations, and hypothetical quote markouts."""

from collections.abc import Callable

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from analysis.target_eda import correlation_plot, lag_correlations

type AddAnswer = Callable[[int, str, str, str, go.Figure], None]

KEYS = ["stock_id", "date_id", "seconds_in_bucket"]
Y = pl.col("target")
SECOND = pl.col("seconds_in_bucket")
STOCK_TIME = ["stock_id", "seconds_in_bucket"]
SIZE_LABELS = ["0-10%", "10-30%", "30-60%", "60-100%"]


def line(x: list, y: list, xlabel: str, ylabel: str) -> go.Figure:
    return go.Figure(go.Scatter(x=x, y=y, mode="lines+markers")).update_layout(
        xaxis_title=xlabel, yaxis_title=ylabel
    )


def grouped_bars(groups: list, series: dict[str, list], xlabel: str, ylabel: str) -> go.Figure:
    return go.Figure(
        [go.Bar(x=groups, y=values, name=name) for name, values in series.items()]
    ).update_layout(barmode="group", xaxis_title=xlabel, yaxis_title=ylabel)


def exact_wap(frame: pl.DataFrame, offset: int) -> pl.DataFrame:
    shifted = frame.select(
        "stock_id",
        "date_id",
        (SECOND - offset).alias("seconds_in_bucket"),
        pl.col("wap").alias("other_wap"),
    )
    return frame.join(shifted, on=KEYS).filter((pl.col("wap") > 0) & (pl.col("other_wap") > 0))


def auction_inputs(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        (pl.col("bid_size") + pl.col("ask_size")).alias("depth"),
        (
            20_000
            * (pl.col("ask_price") - pl.col("bid_price"))
            / (pl.col("ask_price") + pl.col("bid_price"))
        ).alias("spread"),
        (pl.col("imbalance_size") / (pl.col("imbalance_size") + pl.col("matched_size"))).alias(
            "imb_share"
        ),
    ).with_columns(
        ((pl.col("bid_size") - pl.col("ask_size")) / pl.col("depth")).alias("book_pressure"),
        (pl.col("imb_share") * pl.col("imbalance_buy_sell_flag")).alias("auction_pressure"),
    )


def alignment_and_missing(frame: pl.DataFrame, add: AddAnswer) -> None:
    lags = [50, 60, 70]
    errors = []
    matched = []
    p99 = 0.0
    # Use identical starting rows at all three horizons.
    common = frame.filter(Y.is_not_null() & (SECOND <= 470)).select(*KEYS, "target", "wap")
    for lag in lags:
        other = frame.select(
            "stock_id",
            "date_id",
            (SECOND - lag).alias("seconds_in_bucket"),
            pl.col("wap").alias(f"wap_{lag}"),
        )
        common = common.join(other, on=KEYS).filter(pl.col(f"wap_{lag}") > 0)
    common = common.filter(pl.col("wap") > 0)
    for lag in lags:
        deviations = (
            common.with_columns(
                ((pl.col(f"wap_{lag}") / pl.col("wap") - 1) * 10_000 - Y).alias("index_return")
            )
            .select(
                (
                    pl.col("index_return")
                    - pl.col("index_return").median().over("date_id", "seconds_in_bucket")
                ).abs()
            )
            .to_series()
        )
        errors.append(deviations.mean())
        matched.append(deviations.len())
        if lag == 60:
            p99 = deviations.quantile(0.99, interpolation="linear")
    figure = go.Figure(
        go.Bar(
            x=[f"{lag} s" for lag in lags],
            y=errors,
            text=errors,
            texttemplate="%{y:.4f}",
            textposition="outside",
        )
    )
    figure.update_layout(yaxis_title="Mean disagreement (bps)")
    add(
        1,
        "Are labels aligned to 60 seconds?",
        f"**Yes, where the later WAP is visible.** Across {matched[1]:,} common rows, "
        f"the implied index return differs from its timestamp median by **{errors[1]:.4f} bps** "
        f"on average at 60 seconds, versus {errors[0]:.2f} at 50 and {errors[2]:.2f} at 70. "
        f"The 60-second 99th percentile error is {p99:.4f} bps. "
        "The CSV ends at second 540, so later endpoints fall outside this check.",
        """Join the same stock and day at t+50, t+60 and t+70; keep only common valid starts.
For each horizon, implied index return = 10,000 * (later WAP / WAP - 1) - target.
Within each day and second, subtract the cross-stock median.
Plot mean absolute disagreement across rows.""",
        figure,
    )

    missing = frame.filter(Y.is_null())
    by_time = (
        frame.group_by("seconds_in_bucket")
        .agg(Y.is_null().sum().alias("missing"))
        .sort("seconds_in_bucket")
    )
    stocks = missing.group_by("stock_id").len().sort("len", descending=True)
    days = missing.group_by("date_id").len().sort("len", descending=True)
    peak = by_time.sort("missing", descending=True).row(0, named=True)
    figure = go.Figure(go.Bar(x=by_time["seconds_in_bucket"], y=by_time["missing"]))
    figure.update_layout(xaxis_title="Seconds into auction", yaxis_title="Missing labels")
    add(
        2,
        "Where are targets missing?",
        f"**{missing.height:,} labels ({missing.height / frame.height:.4%})** are missing "
        f"across {stocks.height} stocks and {days.height} days. The largest stock count is "
        f"{stocks['len'][0]} (ID {stocks['stock_id'][0]}). The largest day count is "
        f"{days['len'][0]} (day {days['date_id'][0]}). The busiest missing-label time is "
        f"second {peak['seconds_in_bucket']} with {peak['missing']} missing.",
        """Flag blank, NaN or infinite targets before filtering.
Count flagged rows by stock ID, trading day and auction second.
Plot flagged counts per second; divide the overall count by all rows for the rate.""",
        figure,
    )


def tails_and_bias(frame: pl.DataFrame, add: AddAnswer) -> None:
    size = np.sort(frame["target"].abs().to_numpy())[::-1]
    cumulative = np.cumsum(size)
    shares = [1, 2, 5, 10, 20, 50, 100]
    contribution = [
        100 * cumulative[int(np.ceil(size.size * p / 100)) - 1] / cumulative[-1] for p in shares
    ]
    figure = line(
        shares,
        contribution,
        "Largest observations (% of rows)",
        "Share of total absolute target (%)",
    )
    figure.add_scatter(
        x=[0, 100], y=[0, 100], mode="lines", name="Equal contribution", line=dict(dash="dot")
    )
    figure.data[0].name = "Observed contribution"
    add(
        3,
        "How much movement comes from rare extremes?",
        f"The largest **1% contribute {contribution[0]:.1f}%** of total absolute target. "
        f"The largest **5% contribute {contribution[2]:.1f}%**. "
        "These shares also describe where the error of a constant zero prediction comes from.",
        """Sort absolute targets from largest to smallest.
For each p, sum the largest ceil(p * N) magnitudes.
Divide by the sum over all rows and plot the cumulative share.""",
        figure,
    )

    rng = np.random.default_rng(17)
    results = []
    for key in ["seconds_in_bucket", "stock_id"]:
        day_group = frame.group_by("date_id", key).agg(Y.median().alias("median"))
        panel = day_group.pivot(on=key, index="date_id", values="median").sort("date_id")
        ids = sorted(int(column) for column in panel.columns if column != "date_id")
        values = panel.select([str(value) for value in ids]).to_numpy()
        draws = np.stack(
            [
                np.nanmedian(values[rng.integers(0, values.shape[0], values.shape[0])], axis=0)
                for _ in range(400)
            ]
        )
        half = values.shape[0] // 2
        early = (
            panel.head(half)
            .select(pl.exclude("date_id").median())
            .select([str(value) for value in ids])
            .to_numpy()[0]
        )
        late = (
            panel.slice(half)
            .select(pl.exclude("date_id").median())
            .select([str(value) for value in ids])
            .to_numpy()[0]
        )
        low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
        results.append((ids, np.nanmedian(values, axis=0), low, high, early, late))
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Auction time", "Stock persistence"),
        horizontal_spacing=0.16,
    )
    seconds, center, low, high, _, _ = results[0]
    figure.add_trace(
        go.Scatter(x=seconds, y=high, mode="lines", line_width=0, showlegend=False), row=1, col=1
    )
    figure.add_trace(
        go.Scatter(
            x=seconds, y=low, mode="lines", line_width=0, fill="tonexty", name="95% day bootstrap"
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(x=seconds, y=center, mode="lines", name="Typical day"), row=1, col=1
    )
    ids, _, lo, hi, early, late = results[1]
    observed = np.isfinite(early) & np.isfinite(late)
    persistence = float(np.corrcoef(early[observed], late[observed])[0, 1])
    figure.add_trace(
        go.Scatter(
            x=early,
            y=late,
            mode="markers",
            text=ids,
            hovertemplate="Stock %{text}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    figure.update_xaxes(title_text="Auction second", row=1, col=1)
    figure.update_yaxes(title_text="Typical-day median (bps)", row=1, col=1)
    figure.update_xaxes(title_text="Early-half median (bps)", row=1, col=2)
    figure.update_yaxes(title_text="Late-half median (bps)", row=1, col=2)
    add(
        4,
        "Is directional bias persistent?",
        f"Typical-day medians by second range from **{min(center):+.2f} to "
        f"{max(center):+.2f} bps**. Across stocks, early versus late typical-day medians "
        f"have correlation **{persistence:+.2f}** for {observed.sum()} IDs present in both "
        "halves. Day-bootstrap intervals exclude zero "
        f"for {np.count_nonzero((lo > 0) | (hi < 0))}/{len(ids)} stocks before adjustment "
        "for testing many stocks. The right panel shows how well stock bias repeats.",
        """Take the median signed target within each day and stock, or day and second.
Use the median of those daily medians to give days equal weight.
Resample whole days 400 times for pointwise 95% intervals.
Compare stock medians in the earlier and later halves of the calendar.""",
        figure,
    )


def auction_transition(frame: pl.DataFrame, add: AddAnswer) -> None:
    before = SECOND.is_between(180, 210)
    bump = SECOND.is_between(240, 270)
    differences = []
    figure = go.Figure()
    for key, name in [("date_id", "Days"), ("stock_id", "Stocks")]:
        delta = (
            frame.filter(Y.is_not_null() & (before | bump))
            .group_by(key)
            .agg(
                Y.abs().filter(bump).mean().alias("bump"),
                Y.abs().filter(before).mean().alias("before"),
            )
            .with_columns((pl.col("bump") - pl.col("before")).alias("change"))
            .drop_nulls("change")["change"]
        )
        differences.append((int((delta > 0).sum()), delta.len(), delta.median()))
        # Export binned counts, not single-day or single-stock values in the HTML.
        counts, edges = np.histogram(delta.to_numpy(), bins=30)
        figure.add_bar(
            x=(edges[1:] + edges[:-1]) / 2,
            y=100 * counts / delta.len(),
            width=np.diff(edges),
            name=name,
            opacity=0.62,
        )
    figure.update_layout(
        barmode="overlay",
        xaxis_title="Bump minus earlier mean |y| (bps)",
        yaxis_title="Share in each bin (%)",
    )
    figure.add_vline(x=0, line_dash="dot")
    d, dn, dm = differences[0]
    s, sn, sm = differences[1]
    add(
        5,
        "Is the 250-270 second bump widespread?",
        f"Mean absolute target rises on **{d}/{dn} days** and for **{s}/{sn} stocks** "
        f"when comparing seconds 240-270 with 180-210. Median increases are {dm:+.2f} bps "
        f"per day and {sm:+.2f} bps per stock. Each histogram is normalized separately.",
        """Within each day and, separately, each stock, average |target| in both windows.
Subtract the earlier average from the bump average.
Count positive differences and plot each distribution as percentages.""",
        figure,
    )

    window = frame.filter(SECOND.is_between(180, 360))
    short = exact_wap(frame.filter(SECOND.is_between(170, 360)), -10)
    series = (
        window.group_by("seconds_in_bucket")
        .agg(
            Y.abs().mean().alias("target"),
            pl.col("near_price").is_not_null().mean().alias("near_available"),
        )
        .join(
            short.group_by("seconds_in_bucket").agg(
                ((pl.col("wap") / pl.col("other_wap") - 1) * 10_000).abs().mean().alias("short_wap")
            ),
            on="seconds_in_bucket",
        )
        .sort("seconds_in_bucket")
    )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    x = series["seconds_in_bucket"]
    figure.add_trace(go.Scatter(x=x, y=series["target"], name="Forward 60 s |target|"))
    figure.add_trace(go.Scatter(x=x, y=series["short_wap"], name="Trailing 10 s |stock WAP|"))
    figure.add_trace(
        go.Scatter(
            x=x,
            y=100 * series["near_available"],
            name="Near price available",
            line=dict(dash="dot"),
        ),
        secondary_y=True,
    )
    figure.add_vline(x=300, line_dash="dash")
    figure.update_layout(xaxis_title="Seconds into auction", margin_r=76)
    figure.update_yaxes(title_text="Mean magnitude (bps)", secondary_y=False)
    figure.update_yaxes(
        title_text="Near price available (%)", range=[0, 105], dtick=25, secondary_y=True
    )
    pre = series.filter(SECOND == 270)["short_wap"].item()
    post = series.filter(SECOND == 310)["short_wap"].item()
    pressure = (
        auction_inputs(frame.filter(SECOND.is_in([260, 270, 290, 300])))
        .select(*KEYS, "auction_pressure")
        .filter(pl.col("auction_pressure").is_finite())
    )
    pressure_change = (
        pressure.join(
            pressure.select(
                "stock_id",
                "date_id",
                (SECOND + 10).alias("seconds_in_bucket"),
                pl.col("auction_pressure").alias("past"),
            ),
            on=KEYS,
        )
        .group_by("seconds_in_bucket")
        .agg(((pl.col("auction_pressure") - pl.col("past")).abs().mean() * 100).alias("change"))
        .sort("seconds_in_bucket")["change"]
    )
    add(
        6,
        "Does the bump align with auction repricing?",
        f"**The timing is consistent with repricing around 3:55 p.m.** Trailing 10-second "
        f"stock WAP moves rise from {pre:.2f} bps at second 270 to {post:.2f} at 310. "
        f"The mean 10-second change in signed unmatched share is {pressure_change[0]:.1f} "
        f"percentage points at 270 and {pressure_change[1]:.1f} at 300. "
        "The near indicative price appears at 300. Targets stamped 250-270 already span "
        "that transition because they look 60 seconds ahead. The two lines use different "
        "horizons and only the target subtracts the index. This event study establishes timing "
        "and cannot isolate the effect of the release from simultaneous order flow. "
        "[Nasdaq auction timeline](https://www.nasdaqtrader.com/content/productsservices/"
        "Trading/ClosingCrossfaq.pdf)",
        """For each second, compute mean |forward 60-second target|.
Join the same stock and day at t-10 and compute mean |10,000 * (WAP_t / WAP_t-10 - 1)|.
At 270 and 300, also average absolute 10-second changes in signed unmatched share.
On the right axis plot the percentage of rows with a finite near price.
Mark second 300, the transition to full imbalance information.""",
        figure,
    )


def stock_dispersion(frame: pl.DataFrame, add: AddAnswer) -> None:
    stocks = (
        frame.group_by("stock_id")
        .agg(
            Y.abs().median().alias("median"),
            Y.abs().quantile(0.99, interpolation="linear").alias("p99"),
            (Y.abs() > 20).mean().alias("tail"),
        )
        .sort("stock_id")
    )
    figure = go.Figure(
        go.Scatter(
            x=stocks["median"],
            y=stocks["p99"],
            mode="markers",
            text=stocks["stock_id"],
            marker=dict(
                color=stocks["tail"] * 100,
                colorscale="Cividis",
                showscale=True,
                colorbar=dict(title="Above 20 bps (%)"),
                size=8,
            ),
            hovertemplate="Stock %{text}<br>Median %{x:.2f}<br>P99 %{y:.2f}<extra></extra>",
        )
    ).update_layout(
        xaxis_title="Median absolute target (bps)",
        yaxis_title="99th percentile absolute target (bps)",
    )
    split = (
        frame.group_by("stock_id")
        .agg(
            Y.abs()
            .filter(pl.col("date_id") < 240)
            .quantile(0.99, interpolation="linear")
            .alias("early"),
            Y.abs()
            .filter(pl.col("date_id") >= 240)
            .quantile(0.99, interpolation="linear")
            .alias("late"),
        )
        .drop_nulls()
    )
    persistence = split.select(pl.corr("early", "late", method="spearman")).item()
    method = """Group finite targets by stock and take their absolute values.
For each stock compute the median, 99th percentile, and share greater than 20 bps.
Repeat the tail percentile before and after day 240 and correlate the stock rankings.
Plot one point per stock and color it by that tail share."""
    add(
        7,
        "Which stocks have larger or heavier tails?",
        f"Median absolute target ranges from **{stocks['median'].min():.2f} to "
        f"{stocks['median'].max():.2f} bps** across stocks. Their 99th percentiles range "
        f"from {stocks['p99'].min():.2f} to {stocks['p99'].max():.2f} bps. "
        f"The largest 99th percentile belongs to stock ID "
        f"{stocks.sort('p99', descending=True)['stock_id'][0]}. Color measures the "
        f"frequency of moves over 20 bps. Tail-size rankings before and after day 240 "
        f"have Spearman rank correlation **{persistence:.2f}** over {split.height} shared "
        "stocks. This measures whether large tails tend to recur in the same names.",
        method,
        figure,
    )


def dependence(frame: pl.DataFrame, add: AddAnswer) -> None:
    correlations = lag_correlations(frame)
    values = correlations["correlation"].to_list()
    add(
        15,
        "What dependence survives non-overlapping windows?",
        f"Within a stock and day, pooled correlation is **{values[0]:+.3f} at 10 s**, "
        f"**{values[3]:+.3f} at 60 s**, and {values[4]:+.3f} at 120 s. "
        "Windows at 60 seconds share an endpoint and their return intervals do not overlap. "
        "The slight reversal at 60 seconds is descriptive. These target lags are diagnostics "
        "and actual label availability is governed by the competition API.",
        """For each lag, join the same stock and day at t and t-lag.
Keep pairs with two finite targets. Compute Pearson correlation across all pairs.
Compare overlapping lags (10-30 s) with lags of 60 s or longer.""",
        correlation_plot(correlations),
    )

    # Pairwise-complete moments across common day/second snapshots.
    values = (
        frame.select(*KEYS, "target")
        .pivot(on="stock_id", index=["date_id", "seconds_in_bucket"], values="target")
        .drop("date_id", "seconds_in_bucket")
        .to_numpy()
    )
    present = np.isfinite(values).astype(float)
    aligned = np.nan_to_num(values, nan=0.0)
    count = present.T @ present
    sums = aligned.T @ present
    sums_sq = (aligned**2).T @ present
    covariance = aligned.T @ aligned - sums * sums.T / count
    variance = sums_sq - sums**2 / count
    upper = np.triu_indices(count.shape[0], 1)
    pair_corr = (covariance / np.sqrt(variance * variance.T))[upper]
    extreme = (np.abs(aligned) > 20).astype(float)
    both = (extreme.T @ extreme / count)[upper]
    marginal = extreme.T @ present / count
    independence = (marginal * marginal.T)[upper]
    hist, edges = np.histogram(pair_corr, bins=40)
    figure = go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=hist, width=np.diff(edges)))
    figure.update_layout(xaxis_title="Same-timestamp target correlation", yaxis_title="Stock pairs")
    add(
        16,
        "How much common movement remains after index subtraction?",
        f"Across {pair_corr.size:,} stock pairs, the median same-timestamp correlation is "
        f"**{np.median(pair_corr):+.3f}**. Both stocks exceed 20 bps in magnitude on "
        f"**{np.mean(both):.2%}** of paired snapshots on average, versus "
        f"{np.mean(independence):.2%} using the product of each pair's marginal rates. "
        "Near-zero signed correlation can coexist with simultaneous large moves.",
        """For each stock pair, match finite targets at the same day and second.
Compute Pearson correlation; plot the distribution across stock pairs.
Compare the observed joint tail rate with the product of the two marginal tail rates.
Average those rates equally across pairs.""",
        figure,
    )


def descriptive(raw: pl.DataFrame, add: AddAnswer) -> None:
    valid = raw.filter(Y.is_not_null())
    alignment_and_missing(raw, add)
    tails_and_bias(valid, add)
    auction_transition(raw, add)
    stock_dispersion(valid, add)
    dependence(valid, add)


def magnitude_bucket() -> pl.Expr:
    share = pl.col("imb_share")
    return (
        pl.when(share < 0.10)
        .then(0)
        .when(share < 0.30)
        .then(1)
        .when(share < 0.60)
        .then(2)
        .otherwise(3)
    )


def market_signals(raw: pl.DataFrame, add: AddAnswer) -> None:
    frame = (
        auction_inputs(raw.filter(Y.is_not_null()))
        .filter(
            pl.col("imb_share").is_between(0, 1)
            & pl.col("imbalance_buy_sell_flag").is_in([-1.0, 0.0, 1.0])
        )
        .with_columns(magnitude_bucket().alias("size_bin"))
    )
    side = pl.col("imbalance_buy_sell_flag").cast(pl.Int8)
    signed = (
        frame.with_columns((side * (pl.col("size_bin") + 1)).alias("signed_bin"))
        .group_by("signed_bin")
        .agg(Y.median().alias("median"), (Y > 0).mean().alias("positive"))
        .sort("signed_bin")
    )
    names = [
        "None"
        if number == 0
        else f"{'Buy' if number > 0 else 'Sell'} {SIZE_LABELS[abs(number) - 1]}"
        for number in signed["signed_bin"]
    ]
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(go.Bar(x=names, y=signed["median"], name="Median target"))
    figure.add_trace(
        go.Scatter(
            x=names, y=signed["positive"] * 100, name="Positive targets", mode="lines+markers"
        ),
        secondary_y=True,
    )
    figure.update_yaxes(title_text="Median target (bps)", secondary_y=False)
    figure.update_yaxes(title_text="Positive targets (%)", dtick=1, secondary_y=True)
    figure.update_xaxes(tickangle=-22)
    add(
        8,
        "Does auction imbalance predict direction?",
        f"In the largest imbalance group, median target is **{signed['median'][0]:+.2f} "
        f"bps for sells** and **{signed['median'][-1]:+.2f} bps for buys**. "
        f"The positive-target rates are {signed['positive'][0]:.1%} and "
        f"{signed['positive'][-1]:.1%}, respectively. These pooled associations motivate "
        "a later-day test of predictive value.",
        """imbalance share = unmatched dollars / (unmatched + matched dollars).
Bin shares at 10%, 30%, and 60%; split by buy or sell flag and keep a neutral group.
Plot median signed target and percentage of targets above zero in each group.""",
        figure,
    )

    active = frame.filter((side.abs() == 1) & (pl.col("depth") > 0)).with_columns(
        (Y * side).alias("aligned"),
        (pl.col("depth") <= pl.col("depth").median().over(STOCK_TIME)).alias("thin"),
    )
    depth = active.group_by(*STOCK_TIME, "size_bin", "thin").agg(
        pl.col("aligned").mean().alias("response"), pl.len().alias("rows")
    )
    paired = (
        depth.filter(pl.col("thin"))
        .drop("thin")
        .join(
            depth.filter(~pl.col("thin")).drop("thin"),
            on=[*STOCK_TIME, "size_bin"],
            suffix="_deep",
        )
        .with_columns(pl.min_horizontal("rows", "rows_deep").alias("weight"))
    )
    depth_stats = (
        paired.group_by("size_bin")
        .agg(
            ((pl.col("response") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("thin"),
            ((pl.col("response_deep") * pl.col("weight")).sum() / pl.col("weight").sum()).alias(
                "deep"
            ),
        )
        .sort("size_bin")
    )
    figure = grouped_bars(
        SIZE_LABELS,
        {
            "Thinner book": depth_stats["thin"].to_list(),
            "Deeper book": depth_stats["deep"].to_list(),
        },
        "Unmatched share of auction interest",
        "Side-aligned mean target (bps)",
    )
    add(
        9,
        "Does unmatched interest matter more in a thin book?",
        f"At 60-100% unmatched share, the target aligned to the auction side averages "
        f"**{depth_stats['thin'][-1]:+.2f} bps in thinner books** and "
        f"**{depth_stats['deep'][-1]:+.2f} bps in deeper books**. Positive values point "
        "in the direction of the imbalance. The comparison pairs the same stock, second, "
        "and imbalance-size bucket.",
        """Within stock and second, split bid_size + ask_size at its median.
Compute mean(target * auction side) per stock, second, size bucket and depth group.
Keep strata with both depth groups. Weight each stratum by its smaller group count.
Plot the weighted thinner and deeper means for each imbalance-size bucket.""",
        figure,
    )

    sides = active.group_by(*STOCK_TIME, "size_bin", "imbalance_buy_sell_flag").agg(
        pl.col("aligned").median().alias("response"), pl.len().alias("rows")
    )
    matched = (
        sides.filter((side == 1) & (pl.col("rows") >= 10))
        .drop("imbalance_buy_sell_flag")
        .join(
            sides.filter((side == -1) & (pl.col("rows") >= 10)).drop("imbalance_buy_sell_flag"),
            on=[*STOCK_TIME, "size_bin"],
            suffix="_sell",
        )
        .with_columns(pl.min_horizontal("rows", "rows_sell").alias("weight"))
    )
    symmetry = (
        matched.group_by("size_bin")
        .agg(
            ((pl.col("response") * pl.col("weight")).sum() / pl.col("weight").sum()).alias("buy"),
            ((pl.col("response_sell") * pl.col("weight")).sum() / pl.col("weight").sum()).alias(
                "sell"
            ),
        )
        .sort("size_bin")
    )
    figure = grouped_bars(
        SIZE_LABELS,
        {"Buy": symmetry["buy"].to_list(), "Sell (sign reversed)": symmetry["sell"].to_list()},
        "Unmatched share of auction interest",
        "Weighted average of stratum medians (bps)",
    )
    gap = symmetry["buy"][-1] - symmetry["sell"][-1]
    add(
        10,
        "Are buying and selling imbalances symmetric?",
        f"For the largest size bucket, matched-stratum medians average "
        f"**{symmetry['buy'][-1]:+.2f} bps for buys** and "
        f"**{symmetry['sell'][-1]:+.2f} bps for sign-reversed sells**, "
        f"a buy-minus-sell difference of {gap:+.2f} bps. The chart compares sides "
        "at the same stock, second, and normalized size bucket.",
        """Within each stock, second and size bucket, calculate median(y) for buys
and median(-y) for sells. Keep strata with at least 10 rows on each side.
Average the paired medians with weights equal to the smaller side's count.""",
        figure,
    )

    agreement = (
        active.filter(pl.col("book_pressure").is_finite() & (pl.col("book_pressure") != 0))
        .with_columns((side * pl.col("book_pressure") > 0).alias("agree"))
        .group_by("agree")
        .agg(
            pl.col("aligned").median().alias("median"),
            (pl.col("aligned") > 0).mean().alias("same_sign"),
        )
        .sort("agree")
    )
    figure = go.Figure(go.Bar(x=["Oppose", "Agree"], y=agreement["median"]))
    figure.update_layout(yaxis_title="Median target in auction direction (bps)")
    add(
        11,
        "What if auction and regular-book pressure disagree?",
        f"When both sides point the same way, the median side-aligned target is "
        f"**{agreement['median'][1]:+.2f} bps**, versus "
        f"**{agreement['median'][0]:+.2f} bps** when they oppose. The target follows the "
        f"auction side in {agreement['same_sign'][1]:.1%} versus "
        f"{agreement['same_sign'][0]:.1%} of cases. These are pooled comparisons.",
        """Book pressure = (bid size - ask size) / (bid size + ask size).
Keep rows with nonzero auction side and book pressure.
Split on whether their signs match; summarize target * auction side.""",
        figure,
    )

    liquidity = auction_inputs(raw.filter(Y.is_not_null())).filter(
        pl.col("spread").is_finite() & (pl.col("spread") >= 0) & (pl.col("depth") > 0)
    )
    figures = {}
    for key in ["spread", "depth"]:
        bands = (
            liquidity.with_columns(
                (
                    pl.col(key).rank(method="average").over(STOCK_TIME) / pl.len().over(STOCK_TIME)
                ).alias("rank")
            )
            .with_columns(((pl.col("rank") * 4).ceil().clip(1, 4)).cast(pl.Int32).alias("quartile"))
            .group_by("quartile")
            .agg(Y.abs().mean().alias("magnitude"), (Y.abs() > 20).mean().alias("tail"))
            .sort("quartile")
        )
        figures[key] = bands
    figure = grouped_bars(
        ["Lowest", "Q2", "Q3", "Highest"],
        {
            label: (100 * figures[key]["tail"]).to_list()
            for key, label in [("spread", "Spread"), ("depth", "Book depth")]
        },
        "Rank within stock and auction second",
        "Targets beyond ±20 bps (%)",
    )
    spread, depth = figures["spread"], figures["depth"]
    add(
        13,
        "Do wide spreads or shallow books precede larger moves?",
        f"From narrowest to widest spread quartile, the tail rate changes from "
        f"**{spread['tail'][0]:.1%} to {spread['tail'][-1]:.1%}** and mean absolute target "
        f"from {spread['magnitude'][0]:.2f} to {spread['magnitude'][-1]:.2f} bps. "
        f"From shallowest to deepest, the tail rate changes from **{depth['tail'][0]:.1%} "
        f"to {depth['tail'][-1]:.1%}** and mean absolute target from "
        f"{depth['magnitude'][0]:.2f} to {depth['magnitude'][-1]:.2f} bps. "
        "Rank each measure separately. Tied values share a rank.",
        """Compute spread in bps of the midpoint and depth as bid plus ask dollars.
Within each stock and second, rank each measure across days and assign quartiles.
Pool rows by quartile and compute mean |y| and the share with |y| > 20 bps.""",
        figure,
    )


def quote_risk(raw: pl.DataFrame, add: AddAnswer) -> None:
    frame = exact_wap(
        raw.select(
            *KEYS,
            "wap",
            "bid_price",
            "ask_price",
            "bid_size",
            "ask_size",
            "imbalance_size",
            "matched_size",
            "imbalance_buy_sell_flag",
        ),
        60,
    )
    frame = (
        auction_inputs(frame)
        .filter((pl.col("bid_price") > 0) & (pl.col("ask_price") >= pl.col("bid_price")))
        .with_columns(
            (10_000 * (pl.col("other_wap") / pl.col("bid_price") - 1)).alias("buy"),
            (10_000 * (1 - pl.col("other_wap") / pl.col("ask_price"))).alias("sell"),
            pl.when(SECOND.is_between(240, 290))
            .then(pl.lit("240-290 s"))
            .when(SECOND < 240)
            .then(pl.lit("0-230 s"))
            .otherwise(pl.lit("300-480 s"))
            .alias("stage"),
            pl.when(pl.col("spread") <= pl.col("spread").median().over(STOCK_TIME))
            .then(pl.lit("≤ median"))
            .otherwise(pl.lit("> median"))
            .alias("spread_group"),
        )
    )
    markouts = (
        frame.group_by("stage", "spread_group")
        .agg(
            (pl.col("buy") < 0).mean().alias("buy"),
            (pl.col("sell") < 0).mean().alias("sell"),
            pl.col("buy").quantile(0.05, interpolation="linear").alias("buy_p05"),
            pl.col("sell").quantile(0.05, interpolation="linear").alias("sell_p05"),
        )
        .sort("stage", "spread_group")
    )
    figure = grouped_bars(
        [
            f"{stage}<br>{spread}"
            for stage, spread in markouts.select("stage", "spread_group").iter_rows()
        ],
        {
            "Bid / hypothetical buy": (100 * markouts["buy"]).to_list(),
            "Ask / hypothetical sell": (100 * markouts["sell"]).to_list(),
        },
        "Starting time and spread relative to its stock/second median",
        "Negative 60-second markouts (%)",
    )
    worst = markouts.sort("buy_p05").row(0, named=True)
    worst_sell = markouts.sort("sell_p05").row(0, named=True)
    add(
        22,
        "Which quote conditions show the most adverse movement?",
        f"Across {frame.height:,} observable quote-to-WAP comparisons, the deepest "
        f"buy-side 5th percentile is **{worst['buy_p05']:.2f} bps** "
        f"({worst['stage']}, spread {worst['spread_group']}). On the sell side it is "
        f"**{worst_sell['sell_p05']:.2f} bps** ({worst_sell['stage']}, "
        f"spread {worst_sell['spread_group']}). Bars show how often markouts are negative. "
        "These absolute stock-price moves assume a hypothetical execution at the quote. "
        "Estimating realized P&L requires actual fills, queue position, and costs.",
        """Join each quote to the same day and stock's WAP exactly 60 seconds later.
Buy markout = 10,000 * (later WAP / current bid - 1).
Sell markout = 10,000 * (1 - later WAP / current ask).
Group by auction stage and spread above or below the stock/second median.
Plot the share of negative markouts. Compute the fifth percentile for tail severity.
The final eligible start is second 480 because later WAP must be visible.""",
        figure,
    )
