"""Test same-stock and cross-sectional Optiver feature interactions."""

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import plotly.graph_objects as go
import polars as pl
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import FOLDS, KEYS, TEST_DAYS, TIME, TRAIN_DAYS, load_data
from analysis.feature_eda_discoveries import (
    ROUNDS,
    SEED,
    TRAIN_ROWS,
    Fold,
    Result,
    previous,
    run_fold,
    snapshot_transforms,
    summarize,
    with_history,
)
from analysis.feature_eda_transforms import ratio

SNAP = ("date_id", TIME)
REV = "auction_share_revision_10s"
WAP = "wap_change_30s"
SHARE_FLOOR = 0.002
MIN_BATCH = 30
MIN_PEERS = 8
ANCHORS = (REV, "imbalance_buy_sell_flag_lag_10s", "wap_relative_30s")
BREADTH = ("batch_breadth", "batch_active")
DISPERSION = ("batch_iqr", "batch_abs_revision")
CONCENTRATION = ("batch_top5", "batch_effective_breadth")
HIST_COMPONENTS = ("hist_mean", "hist_sd", "hist_median", "hist_mad")
CONDITIONAL_INPUTS = (
    "spread_log",
    "log_depth",
    "recent_noise",
    "book_pressure",
    "bid_queue_update",
    "ask_queue_update",
    "signed_auction_share",
    "auction_phase",
)
FACTORS = ("market_wap", "market_auction")
BETAS = ("factor_wap_beta", "factor_joint_wap_beta", "factor_auction_beta")
PEER_FAMILIES = ("liquidity", "comove")


@dataclass(frozen=True)
class Setting:
    label: str
    columns: tuple[str, ...]
    reference: int = 0
    primary: bool = False


@dataclass(frozen=True)
class Study:
    key: str
    title: str
    control: tuple[str, ...]
    settings: tuple[Setting, ...]


STUDIES = (
    Study(
        "confirmation",
        "Auction pressure and displayed book",
        (),
        (
            Setting("Signed product", ("pressure_product",)),
            Setting(
                "Agreement and opposition", ("pressure_agree", "pressure_oppose"), primary=True
            ),
        ),
    ),
    Study(
        "absorption",
        "Imbalance absorption and matched growth",
        ("unmatched_log_change", "matched_log_change"),
        (
            Setting("Signed change product", ("absorption_product",)),
            Setting("Matched rise vs no rise", ("absorption", "unpaired_fall"), primary=True),
        ),
    ),
    Study(
        "indicative",
        "Indicative prices and continuous quotes",
        (
            "far_near_wedge",
            "near_revision",
            "far_gap_revision",
            "near_in_spreads",
            "near_gap_lag_30s",
            "spread_log",
        ),
        (
            Setting("Far\u2013near revision", ("wedge_revision",)),
            Setting("Convergence \u00d7 WAP", ("aligned_convergence", "opposed_convergence")),
            Setting(
                "Both interactions",
                ("wedge_revision", "aligned_convergence", "opposed_convergence"),
                primary=True,
            ),
        ),
    ),
    Study(
        "book_flow",
        "Order-book flow and liquidity",
        ("bid_queue_update", "ask_queue_update", "spread_log", "log_depth"),
        (
            Setting("Net endpoint flow", ("net_flow",)),
            Setting(
                "Net flow \u00d7 liquidity",
                ("net_flow", "flow_spread", "flow_thin_book"),
                reference=1,
                primary=True,
            ),
        ),
    ),
    Study(
        "historical",
        "Historical stock and clock standardization",
        HIST_COMPONENTS,
        (
            Setting("Mean and SD z-score", ("historical_z",)),
            Setting("Median and MAD z-score", ("historical_robust",), primary=True),
            Setting("Training decile rank", ("historical_rank",)),
        ),
    ),
    Study(
        "conditional",
        "Conditional and multivariate standardization",
        (*CONDITIONAL_INPUTS, "conditional_center", "conditional_scale"),
        (
            Setting("Conditional residual", ("conditional_residual",)),
            Setting("Conditional scale and residual", ("conditional_z",), primary=True),
        ),
    ),
    Study(
        "batch_norm",
        "Contemporaneous cross-sectional standardization",
        (
            "batch_revision_median",
            "batch_revision_mad",
            "historical_robust",
            "batch_historical_median",
            "batch_historical_mad",
        ),
        (
            Setting("Batch median subtraction", ("batch_centered",)),
            Setting("Batch robust z-score", ("batch_z",), primary=True),
            Setting("Batch percentile rank", ("batch_rank",)),
            Setting("Stock-then-batch robust z", ("batch_historical_z",)),
        ),
    ),
    Study(
        "distribution",
        "Batch breadth, dispersion and concentration",
        ("batch_revision_median", "batch_wap_median"),
        (
            Setting("Breadth and active share", BREADTH),
            Setting("IQR and mean absolute revision", DISPERSION),
            Setting("Top five + effective breadth", CONCENTRATION),
            Setting("Top 20 + effective breadth", ("batch_top20", "batch_effective_breadth")),
            Setting(
                "Breadth, dispersion and top five",
                (*BREADTH, *DISPERSION, *CONCENTRATION),
                primary=True,
            ),
        ),
    ),
    Study(
        "dynamics",
        "Cross-sectional dynamics and lead\u2013lag",
        ("batch_breadth", "batch_wap_median"),
        (
            Setting("Peer state 10 seconds ago", ("past_breadth_10", "past_wap_10")),
            Setting("Peer state 30 seconds ago", ("past_breadth_30", "past_wap_30"), primary=True),
            Setting(
                "30-second changes and lead",
                (
                    "past_breadth_30",
                    "past_wap_30",
                    "breadth_change_30",
                    "wap_center_change_30",
                    "revision_with_past_wap",
                ),
                reference=2,
            ),
        ),
    ),
    Study(
        "factors",
        "Common factors and stock-specific residuals",
        (*FACTORS, *BETAS, "factor_single_center", "factor_joint_center"),
        (
            Setting("Unit WAP loading", ("wap_unit_residual",)),
            Setting("Fitted WAP loading", ("wap_single_residual",), primary=True),
            Setting("Fitted WAP and imbalance loadings", ("wap_joint_residual",)),
        ),
    ),
    Study(
        "peers",
        "Peer groups and local spillovers",
        FACTORS,
        (
            Setting(
                "Liquidity peer means", ("liquidity_peer_rev", "liquidity_peer_wap"), primary=True
            ),
            Setting("Co-movement peer means", ("comove_peer_rev", "comove_peer_wap")),
            Setting(
                "Liquidity peer-relative",
                (
                    "liquidity_peer_rev",
                    "liquidity_peer_wap",
                    "liquidity_relative_rev",
                    "liquidity_relative_wap",
                ),
                reference=1,
            ),
            Setting(
                "Co-movement peer-relative",
                (
                    "comove_peer_rev",
                    "comove_peer_wap",
                    "comove_relative_rev",
                    "comove_relative_wap",
                ),
                reference=2,
            ),
        ),
    ),
    Study(
        "state",
        "Global auction state and local signals",
        (*BREADTH, *DISPERSION, *CONCENTRATION),
        (
            Setting(
                "Revision \u00d7 signed breadth",
                ("revision_breadth_agree", "revision_breadth_oppose"),
            ),
            Setting(
                "Revision \u00d7 dispersion and concentration",
                ("revision_dispersion", "revision_concentration"),
            ),
            Setting(
                "Both state interactions",
                (
                    "revision_breadth_agree",
                    "revision_breadth_oppose",
                    "revision_dispersion",
                    "revision_concentration",
                ),
                primary=True,
            ),
        ),
    ),
)


def directional_interaction(signal: pl.Expr, context: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
    agreement = signal.sign() * context
    return signal * agreement.clip(lower_bound=0), signal * (-agreement).clip(lower_bound=0)


def leave_one_out_mean(value: pl.Expr, groups: Sequence[str], minimum: int) -> pl.Expr:
    count = value.count().over(*groups).cast(pl.Int64) - value.is_not_null().cast(pl.Int64)
    total = value.sum().over(*groups) - value.fill_null(0)
    return pl.when(count >= minimum).then(total / count)


def batch_stats(frame: pl.DataFrame) -> pl.DataFrame:
    rev, wap = pl.col(REV), pl.col(WAP)
    valid = rev.count() >= MIN_BATCH
    absolute = rev.abs()
    stats = frame.group_by(*SNAP).agg(
        pl.when(valid).then(rev.median()).alias("batch_revision_median"),
        pl.when(wap.count() >= MIN_BATCH).then(wap.median()).alias("batch_wap_median"),
        pl.when(valid).then(rev.sign().mean()).alias("batch_breadth"),
        pl.when(valid).then((rev != 0).mean()).alias("batch_active"),
        pl.when(valid).then(rev.quantile(0.75) - rev.quantile(0.25)).alias("batch_iqr"),
        pl.when(valid).then(absolute.mean()).alias("batch_abs_revision"),
        pl.when(valid).then(ratio(absolute.top_k(5).sum(), absolute.sum())).alias("batch_top5"),
        pl.when(valid).then(ratio(absolute.top_k(20).sum(), absolute.sum())).alias("batch_top20"),
        pl.when(valid)
        .then(ratio(absolute.sum().pow(2), rev.pow(2).sum()))
        .alias("batch_effective_breadth"),
    )
    for lag in (10, 30):
        lagged = stats.select(
            "date_id",
            (pl.col(TIME) + lag).alias(TIME),
            pl.col("batch_breadth").alias(f"past_breadth_{lag}"),
            pl.col("batch_wap_median").alias(f"past_wap_{lag}"),
        )
        stats = stats.join(lagged, on=SNAP, how="left", validate="1:1")
    return stats


def snapshot_features(raw: pl.DataFrame) -> pl.DataFrame:
    frame = snapshot_transforms(raw, sensitivity=True)
    changes = with_history(
        raw.select(*KEYS, "imbalance_size", "matched_size"),
        lags={10: ("imbalance_size", "matched_size")},
    ).select(
        *KEYS,
        (pl.col("imbalance_size").log1p() - previous("imbalance_size", 10).log1p()).alias(
            "unmatched_log_change"
        ),
        (pl.col("matched_size").log1p() - previous("matched_size", 10).log1p()).alias(
            "matched_log_change"
        ),
    )
    frame = frame.join(changes, on=KEYS, how="left", validate="1:1")
    rev, wap = pl.col(REV), pl.col(WAP)
    pressure = pl.col("book_pressure")
    agree, oppose = directional_interaction(rev, pressure)
    shrink = -pl.col("unmatched_log_change")
    growth = pl.col("matched_log_change")
    side = pl.col("imbalance_buy_sell_flag")
    near, old_near = pl.col("near_gap"), previous("near_gap", 30)
    convergence = (old_near.abs() - near.abs()) * old_near.sign()
    match_wap = old_near.sign() * wap.sign()
    far_revision = pl.col("far_gap") - previous("far_gap", 30)
    net_flow = pl.col("bid_queue_update") - pl.col("ask_queue_update")
    spread_bps = 10_000 * ratio(pl.col("spread"), pl.col("wap"))
    spread_log = spread_bps.clip(lower_bound=0).log1p()
    frame = frame.with_columns(
        (rev * pressure).alias("pressure_product"),
        agree.alias("pressure_agree"),
        oppose.alias("pressure_oppose"),
        (side * shrink * growth).alias("absorption_product"),
        (side * shrink.clip(lower_bound=0) * growth.clip(lower_bound=0)).alias("absorption"),
        (side * shrink.clip(lower_bound=0) * (growth <= 0)).alias("unpaired_fall"),
        (far_revision - pl.col("near_revision")).alias("wedge_revision"),
        (convergence * (match_wap > 0)).alias("aligned_convergence"),
        (convergence * (match_wap <= 0)).alias("opposed_convergence"),
        far_revision.alias("far_gap_revision"),
        net_flow.alias("net_flow"),
        spread_log.alias("spread_log"),
        (net_flow * spread_log).alias("flow_spread"),
        ratio(net_flow, pl.col("log_depth")).alias("flow_thin_book"),
        pl.col("wap_return_10s").abs().alias("recent_noise"),
        leave_one_out_mean(wap, SNAP, MIN_BATCH).alias("market_wap"),
        (100 * leave_one_out_mean(rev, SNAP, MIN_BATCH)).alias("market_auction"),
    )
    stats = batch_stats(frame)
    frame = frame.join(stats, on=SNAP, how="left", validate="m:1")
    centered = rev - pl.col("batch_revision_median")
    state_agree, state_oppose = directional_interaction(rev, pl.col("batch_breadth"))
    count = rev.count().over(*SNAP)
    return frame.with_columns(
        centered.alias("batch_centered"),
        (centered.abs().median().over(*SNAP) * 1.4826).alias("batch_revision_mad"),
        pl.when(count >= MIN_BATCH)
        .then(2 * (rev.rank().over(*SNAP) - 1) / (count - 1) - 1)
        .alias("batch_rank"),
        (pl.col("batch_breadth") - pl.col("past_breadth_30")).alias("breadth_change_30"),
        (pl.col("batch_wap_median") - pl.col("past_wap_30")).alias("wap_center_change_30"),
        (rev * pl.col("past_wap_30")).alias("revision_with_past_wap"),
        state_agree.alias("revision_breadth_agree"),
        state_oppose.alias("revision_breadth_oppose"),
        (rev * pl.col("batch_iqr")).alias("revision_dispersion"),
        (rev * pl.col("batch_top5")).alias("revision_concentration"),
        (wap - pl.col("market_wap")).alias("wap_unit_residual"),
    ).with_columns(
        (
            pl.col("batch_centered") / pl.col("batch_revision_mad").clip(lower_bound=SHARE_FLOOR)
        ).alias("batch_z"),
    )


def historical_reference(history: pl.DataFrame, keys: tuple[str, ...]) -> pl.DataFrame:
    rev = pl.col(REV)
    usable = history.select(*keys, REV).drop_nulls(REV)
    summary = usable.group_by(*keys).agg(
        rev.len().alias("hist_count"),
        rev.mean().alias("hist_mean"),
        rev.std().alias("hist_sd"),
        rev.median().alias("hist_median"),
        *(rev.quantile(i / 10, interpolation="linear").alias(f"decile_{i}") for i in range(1, 10)),
    )
    spread = (
        usable.join(summary.select(*keys, "hist_median"), on=keys, how="left", validate="m:1")
        .group_by(*keys)
        .agg(((rev - pl.col("hist_median")).abs().median() * 1.4826).alias("hist_mad"))
    )
    return summary.join(spread, on=keys, how="left", validate="1:1")


def historical_features(history: pl.DataFrame, context: pl.DataFrame) -> pl.DataFrame:
    return apply_historical(context, *historical_fit(history))


def historical_fit(history: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    phase = ("auction_phase",)
    stock_clock = ("stock_id", *phase)
    columns = (*HIST_COMPONENTS, *(f"decile_{i}" for i in range(1, 10)))
    reference = historical_reference(history, stock_clock).filter(pl.col("hist_count") >= 50)
    fallback = historical_reference(history, phase).select(
        *phase, *(pl.col(name).alias(f"{name}_pooled") for name in columns)
    )
    return reference, fallback


def apply_historical(
    context: pl.DataFrame, reference: pl.DataFrame, fallback: pl.DataFrame
) -> pl.DataFrame:
    phase = ("auction_phase",)
    stock_clock = ("stock_id", *phase)
    columns = (*HIST_COMPONENTS, *(f"decile_{i}" for i in range(1, 10)))
    shaped = (
        context.join(
            reference.select(*stock_clock, *columns), on=stock_clock, how="left", validate="m:1"
        )
        .join(fallback, on=phase, how="left", validate="m:1")
        .with_columns(pl.coalesce(name, f"{name}_pooled").alias(name) for name in columns)
    )
    rev = pl.col(REV)
    rank = (
        pl.sum_horizontal(
            [
                (rev > pl.col(f"decile_{i}")).cast(pl.Float64)
                + 0.5 * (rev == pl.col(f"decile_{i}"))
                for i in range(1, 10)
            ],
            ignore_nulls=False,
        )
        / 9
    )
    shaped = shaped.with_columns(
        ((rev - pl.col("hist_mean")) / pl.col("hist_sd").clip(lower_bound=SHARE_FLOOR)).alias(
            "historical_z"
        ),
        ((rev - pl.col("hist_median")) / pl.col("hist_mad").clip(lower_bound=SHARE_FLOOR)).alias(
            "historical_robust"
        ),
        rank.alias("historical_rank"),
    )
    value = pl.col("historical_robust")
    shaped = shaped.with_columns(
        pl.when(value.count().over(*SNAP) >= MIN_BATCH)
        .then(value.median().over(*SNAP))
        .alias("batch_historical_median"),
    )
    centered = value - pl.col("batch_historical_median")
    return (
        shaped.with_columns(
            (centered.abs().median().over(*SNAP) * 1.4826).alias("batch_historical_mad"),
        )
        .with_columns(
            (centered / pl.col("batch_historical_mad").clip(lower_bound=0.1)).alias(
                "batch_historical_z"
            ),
        )
        .drop(*(f"decile_{i}" for i in range(1, 10)), *(f"{name}_pooled" for name in columns))
    )


def conditional_features(history: pl.DataFrame, context: pl.DataFrame, start: int) -> pl.DataFrame:
    center_model, scale_model = conditional_fit(history, start)
    here = context.select(CONDITIONAL_INPUTS).to_numpy()
    return apply_conditional(context, center_model.predict(here), scale_model.predict(here))


def conditional_fit(history: pl.DataFrame, start: int):
    usable = history.select(*KEYS, *CONDITIONAL_INPUTS, REV).drop_nulls(REV).sort(KEYS)
    training = usable.sample(min(TRAIN_ROWS, usable.height), seed=SEED + start)
    x = training.select(CONDITIONAL_INPUTS).to_numpy()
    y = training[REV].to_numpy()
    center_model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=20))
    scale_model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=20))
    center_model.fit(x, y)
    residual = y - center_model.predict(x)
    scale_model.fit(x, np.log(np.abs(residual) + SHARE_FLOOR))
    return center_model, scale_model


def apply_conditional(
    context: pl.DataFrame, center: np.ndarray, log_scale: np.ndarray
) -> pl.DataFrame:
    scale = np.clip(np.exp(log_scale), SHARE_FLOOR, 2.0)
    return context.with_columns(
        pl.Series("conditional_center", center),
        pl.Series("conditional_scale", scale),
    ).with_columns(
        (pl.col(REV) - pl.col("conditional_center")).alias("conditional_residual"),
        ((pl.col(REV) - pl.col("conditional_center")) / pl.col("conditional_scale")).alias(
            "conditional_z"
        ),
    )


def factor_features(history: pl.DataFrame, context: pl.DataFrame) -> pl.DataFrame:
    return apply_factors(context, factor_fit(history))


def factor_fit(history: pl.DataFrame) -> pl.DataFrame:
    f_wap, f_auction, y = map(pl.col, (*FACTORS, WAP))
    valid = history.select("stock_id", *FACTORS, WAP).drop_nulls()
    stats = valid.group_by("stock_id").agg(
        pl.len().alias("n"),
        f_wap.mean().alias("mu_price"),
        f_auction.mean().alias("mu_auction"),
        y.mean().alias("mu_wap"),
        f_wap.var(ddof=0).alias("v_price"),
        f_auction.var(ddof=0).alias("v_auction"),
        pl.cov(f_wap, f_auction, ddof=0).alias("cov_factors"),
        pl.cov(f_wap, y, ddof=0).alias("cov_price"),
        pl.cov(f_auction, y, ddof=0).alias("cov_auction"),
    )
    scale = valid.select(f_wap.var(ddof=0), f_auction.var(ddof=0)).row(0)
    v_price = pl.col("v_price") + 200 / pl.col("n") * scale[0] + 1e-8
    v_auction = pl.col("v_auction") + 200 / pl.col("n") * scale[1] + 1e-8
    cross = pl.col("cov_factors")
    det = v_price * v_auction - cross.pow(2)
    coefficients = stats.with_columns(
        ratio(pl.col("cov_price"), v_price).alias(BETAS[0]),
        ratio(pl.col("cov_price") * v_auction - pl.col("cov_auction") * cross, det).alias(BETAS[1]),
        ratio(pl.col("cov_auction") * v_price - pl.col("cov_price") * cross, det).alias(BETAS[2]),
    ).select(
        "stock_id",
        *BETAS,
        "mu_price",
        "mu_auction",
        "mu_wap",
    )
    return coefficients


def apply_factors(context: pl.DataFrame, coefficients: pl.DataFrame) -> pl.DataFrame:
    f_wap, f_auction, y = map(pl.col, (*FACTORS, WAP))
    return (
        context.join(coefficients, on="stock_id", how="left", validate="m:1")
        .with_columns(
            (pl.col("mu_wap") - pl.col(BETAS[0]) * pl.col("mu_price")).alias(
                "factor_single_center"
            ),
            (
                pl.col("mu_wap")
                - pl.col(BETAS[1]) * pl.col("mu_price")
                - pl.col(BETAS[2]) * pl.col("mu_auction")
            ).alias("factor_joint_center"),
        )
        .with_columns(
            (y - pl.col("factor_single_center") - pl.col(BETAS[0]) * f_wap).alias(
                "wap_single_residual"
            ),
            (
                y
                - pl.col("factor_joint_center")
                - pl.col(BETAS[1]) * f_wap
                - pl.col(BETAS[2]) * f_auction
            ).alias("wap_joint_residual"),
        )
        .drop("mu_price", "mu_auction", "mu_wap")
    )


def peer_assignments(history: pl.DataFrame) -> pl.DataFrame:
    buckets = (
        history.group_by("stock_id")
        .agg(pl.col("log_depth").median().alias("depth"))
        .sort("depth", "stock_id")
        .with_row_index("index")
        .select(
            "stock_id", (pl.col("index") * 4 // pl.len()).cast(pl.Int32).alias("liquidity_group")
        )
    )
    returns = (
        history.filter(pl.col(TIME) % 30 == 0)
        .select(*KEYS, (pl.col(WAP) - pl.col("batch_wap_median")).alias("relative"))
        .drop_nulls("relative")
        .pivot(on="stock_id", index=SNAP, values="relative")
    )
    stocks = sorted(int(column) for column in returns.columns if column not in SNAP)
    x = returns.select(str(stock) for stock in stocks).to_numpy()
    x = np.nan_to_num(x - np.nanmean(x, axis=0))
    x /= np.linalg.norm(x, axis=0).clip(min=1e-8)
    distances = np.clip(1 - x.T @ x, 0.0, 2.0)
    np.fill_diagonal(distances, 0)
    groups = AgglomerativeClustering(
        n_clusters=min(6, len(stocks)), metric="precomputed", linkage="average"
    ).fit_predict(distances)
    return buckets.join(
        pl.DataFrame({"stock_id": stocks, "comove_group": groups}),
        on="stock_id",
        how="left",
        validate="1:1",
    )


def peer_features(history: pl.DataFrame, context: pl.DataFrame) -> pl.DataFrame:
    return apply_peers(context, peer_assignments(history))


def apply_peers(context: pl.DataFrame, assignments: pl.DataFrame) -> pl.DataFrame:
    grouped = context.join(assignments, on="stock_id", how="left", validate="m:1")
    for family in PEER_FAMILIES:
        group = f"{family}_group"
        keys = (*SNAP, group)
        rev_peer = f"{family}_peer_rev"
        wap_peer = f"{family}_peer_wap"
        grouped = grouped.with_columns(
            pl.coalesce(
                pl.when(pl.col(group).is_not_null()).then(
                    leave_one_out_mean(pl.col(REV), keys, MIN_PEERS)
                ),
                pl.col("market_auction") / 100,
            ).alias(rev_peer),
            pl.coalesce(
                pl.when(pl.col(group).is_not_null()).then(
                    leave_one_out_mean(pl.col(WAP), keys, MIN_PEERS)
                ),
                pl.col("market_wap"),
            ).alias(wap_peer),
        ).with_columns(
            (pl.col(REV) - pl.col(rev_peer)).alias(f"{family}_relative_rev"),
            (pl.col(WAP) - pl.col(wap_peer)).alias(f"{family}_relative_wap"),
        )
    return grouped.drop(*(f"{family}_group" for family in PEER_FAMILIES))


def augment(
    history: pl.DataFrame,
    complete: pl.DataFrame,
    train: pl.DataFrame,
    test: pl.DataFrame,
    start: int,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    columns = tuple(
        dict.fromkeys((*KEYS, *CONDITIONAL_INPUTS, *FACTORS, REV, WAP, "batch_wap_median"))
    )
    context = complete.filter(
        pl.col("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1)
    ).select(columns)
    reference = history.select(columns)
    augmented = historical_features(reference, context)
    augmented = conditional_features(reference, augmented, start)
    augmented = factor_features(reference, augmented)
    augmented = peer_features(reference, augmented)
    joinable = augmented.select(*KEYS, *(name for name in augmented.columns if name not in columns))
    return (
        train.join(joinable, on=KEYS, how="left", validate="1:1", maintain_order="left"),
        test.join(joinable, on=KEYS, how="left", validate="1:1", maintain_order="left"),
    )


class SettingResult(Result):
    label: str
    comparator: str
    common_gain: float
    primary: bool


class StudyResult(TypedDict):
    key: str
    title: str
    control_mae: float
    common_rows: int
    settings: list[SettingResult]


def configurations() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    variants = {"baseline": (), "anchored": ANCHORS}
    cohorts = {}
    for study in STUDIES:
        parent = tuple(dict.fromkeys((*ANCHORS, *study.control)))
        models = [f"{study.key}_{i}" for i in range(len(study.settings) + 1)]
        variants[models[0]] = parent
        for i, setting in enumerate(study.settings, 1):
            variants[models[i]] = tuple(dict.fromkeys((*parent, *setting.columns)))
        cohorts[study.key] = tuple(models)
    return variants, cohorts


def summarize_studies(folds: list[Fold], cohorts: dict[str, tuple[str, ...]]) -> list[StudyResult]:
    studies: list[StudyResult] = []
    for study in STUDIES:
        names = cohorts[study.key]
        labels = ("Components only", *(setting.label for setting in study.settings))
        common = [fold["common"][study.key] for fold in folds]
        common_rows = sum(part[names[0]]["rows"] for part in common)
        if not common_rows:
            raise ValueError(f"No common support for {study.key}.")
        reports: list[SettingResult] = []
        for i, setting in enumerate(study.settings, 1):
            name, reference = names[i], names[setting.reference]
            paired = summarize(folds, reference, variants=(name,))[name]
            common_gain = (
                sum(
                    part[reference]["absolute_error"] - part[name]["absolute_error"]
                    for part in common
                )
                / common_rows
            )
            reports.append(
                {
                    **paired,
                    "label": setting.label,
                    "comparator": labels[setting.reference],
                    "common_gain": common_gain,
                    "primary": setting.primary,
                }
            )
        control_mae = summarize(folds, names[0], variants=(names[0],))[names[0]]["mae"]
        studies.append(
            {
                "key": study.key,
                "title": study.title,
                "common_rows": common_rows,
                "control_mae": control_mae,
                "settings": reports,
            }
        )
    return studies


def write_plots(path: Path, studies: list[StudyResult]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    main_settings = [next(result for result in s["settings"] if result["primary"]) for s in studies]
    values = np.array(
        [
            [*r["fold_gains"], r["early_gain"], r["late_gain"], r["gain"], r["common_gain"]]
            for r in main_settings
        ]
    )
    extent = max(float(np.abs(values).max()), 0.0001)
    summary_plot = go.Figure(
        go.Heatmap(
            z=values,
            y=[s["title"] for s in studies],
            x=[
                *(f"{s}-{s + TEST_DAYS - 1}" for s in FOLDS),
                "Before 300s",
                "From 300s",
                "Pooled",
                "Common rows",
            ],
            texttemplate="%{z:+.4f}",
            zmin=-extent,
            zmax=extent,
            xgap=2,
            ygap=2,
            colorscale=[[0, "#ae4c57"], [0.5, "#f6f4ef"], [1, "#188178"]],
            colorbar={"title": "Gain (bps)"},
        )
    )
    summary_plot.update_layout(
        title="Optiver interactions | MAE gain over matched controls",
        template="plotly_white",
        width=1160,
        height=555,
        margin={"l": 305, "r": 90, "t": 71, "b": 51},
    )
    summary_plot.update_yaxes(autorange="reversed", automargin=True)
    summary_plot.write_image(str(path / "overview.png"), scale=1.5)
    summary_plot.write_html(str(path / "overview.html"), include_plotlyjs="cdn")

    for study in studies:
        settings = study["settings"]
        names = [r["label"] for r in settings]
        plot = go.Figure()
        for label, key, marker in (
            ("All rows", "gain", {"color": "#187c73", "size": 10}),
            ("Common support", "common_gain", {"color": "#9b5e16", "symbol": "diamond-open"}),
            ("Before 300s", "early_gain", {"color": "#6896b5", "symbol": "triangle-up"}),
            ("From 300s", "late_gain", {"color": "#7865a5", "symbol": "triangle-down"}),
        ):
            values = [float(r[key]) for r in settings]
            trace = go.Scatter(
                y=names,
                x=values,
                mode="markers",
                name=label,
                marker=marker,
                customdata=[[r["comparator"], r["mae"]] for r in settings],
                hovertemplate=(
                    "%{y}<br>Gain %{x:+.5f} bps<br>Comparator %{customdata[0]}"
                    "<br>Candidate pooled MAE %{customdata[1]:.5f}<extra></extra>"
                ),
            )
            if key == "gain":
                trace.update(
                    error_x={
                        "type": "data",
                        "symmetric": False,
                        "width": 3,
                        "color": "#789592",
                        "array": [max(0, r["interval"][1] - r["gain"]) for r in settings],
                        "arrayminus": [max(0, r["gain"] - r["interval"][0]) for r in settings],
                    }
                )
            plot.add_trace(trace)
        plot.add_vline(x=0, line_color="#a9b4ba", line_width=1)
        plot.update_layout(
            title=study["title"],
            width=910,
            height=190 + len(settings) * 48,
            template="plotly_white",
            margin={"l": 254, "r": 45, "t": 88, "b": 55},
            legend={"orientation": "h", "x": 0, "y": 1.04, "yanchor": "bottom"},
        )
        plot.update_yaxes(autorange="reversed", automargin=True)
        plot.update_xaxes(title="Paired MAE gain (bps)", tickformat=".4f")
        basename = path / study["key"]
        plot.write_image(str(basename.with_suffix(".png")), scale=1.5)
        plot.write_html(str(basename.with_suffix(".html")), include_plotlyjs="cdn")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/feature_eda_interactions.json")
    )
    parser.add_argument("--plots", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1:
        parser.error("Workers and threads must be positive.")
    if args.plot_only:
        if args.plots is None:
            parser.error("--plot-only requires --plots.")
        write_plots(args.plots, json.loads(args.output.read_text(encoding="utf-8"))["studies"])
        return
    raw = load_data(args.data).filter(
        pl.col("date_id").is_between(FOLDS[0] - TRAIN_DAYS, FOLDS[-1] + TEST_DAYS - 1)
    )
    frame = snapshot_features(raw)
    del raw
    variants, cohorts = configurations()
    print(f"{len(STUDIES)} interaction studies, {len(variants)} model configurations.", flush=True)

    def evaluate(start: int) -> Fold:
        return run_fold(
            frame,
            start,
            args.threads,
            TRAIN_ROWS,
            ROUNDS,
            variants,
            cohorts=cohorts,
            augment=lambda history, train, test: augment(history, frame, train, test, start),
        )

    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(args.workers) as pool:
        folds = list(pool.map(evaluate, FOLDS))
    studies = summarize_studies(folds, cohorts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "folds": folds,
                "configurations": variants,
                "studies": studies,
                "benchmark": summarize(folds, variants=("baseline", "anchored")),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.plots is not None:
        write_plots(args.plots, studies)


if __name__ == "__main__":
    main()
