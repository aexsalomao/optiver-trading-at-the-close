"""Causal categorical representations of the Optiver auction and order book."""

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits

from analysis.feature_eda_deepdive import KEYS, TEST_DAYS, TIME, TRAIN_DAYS
from analysis.feature_eda_discoveries import SEED
from analysis.feature_eda_interactions import REV

SIDE = "imbalance_buy_sell_flag"
JOINT = (
    "book_pressure",
    "reference_in_spreads",
    "signed_auction_share",
    REV,
    "spread_log",
    "matched_relative",
    "wap_return_10s",
)
# Each family contains one representative per question. Sensitivities run separately.
GROUPS = {
    "auction": ("clock_side", "share_side", "match_step", "side_switch", "side_age"),
    "book": ("ref_touch", "quote_pair", "depth_pair", "pressure_side", "wap_step"),
    "release": ("publication", "near_touch", "far_tail", "indicative_pair"),
    "context": ("stock_style", "match_band", "rank_side", "breadth_flow", "flow_age"),
    "partition": ("cluster_6", "leaf_3"),
}
PRIMARY = tuple(name for group in GROUPS.values() for name in group)
ALTERNATIVES = (
    "share_small",
    "share_large",
    "side_age_long",
    "depth_pair_wide",
    "pressure_soft",
    "pressure_hard",
    "wap_small",
    "wap_large",
    "far_500",
    "far_2000",
    "match_wide",
    "rank_outer",
    "cluster_12",
    "leaf_4",
    "pressure_q5",
    "pressure_w5",
    "pressure_q10",
    "pressure_q3",
)
STATES = PRIMARY + ALTERNATIVES
C = pl.col


def signed(x: pl.Expr, threshold: float = 0) -> pl.Expr:
    """0 below -threshold, 1 in the closed central band, 2 above threshold."""
    return (x > threshold).cast(pl.Int16) - (x < -threshold).cast(pl.Int16) + 1


def pair(a: pl.Expr, b: pl.Expr, width: int = 3) -> pl.Expr:
    return width * a.cast(pl.Int16) + b.cast(pl.Int16)


def touch(price: str) -> pl.Expr:
    p, bid, ask = C(price), C("bid_price"), C("ask_price")
    return pl.when(pl.all_horizontal(p.is_not_null(), bid.is_not_null(), ask.is_not_null())).then(
        pl.sum_horizontal((p > bid), (p >= bid), (p >= ask), (p > ask))
    )


def sequences(frame: pl.DataFrame) -> pl.DataFrame:
    """Build trailing runs on complete stock-days, before sampling or dropping labels."""
    group = ["stock_id", "date_id"]
    frame = frame.sort(*group, TIME).with_columns(
        C(REV).sign().alias("flow_sign"),
        (C(TIME).diff().over(group) == 10).fill_null(False).alias("adjacent"),
    )
    for name, out in ((SIDE, "run"), ("flow_sign", "flow_run")):
        same = C("adjacent") & (C(name) == C(name).shift(1).over(group)).fill_null(False)
        # Materialize the shift first. Kaggle's Polars rejects nested windows.
        frame = frame.with_columns((~same).alias("_new_run")).with_columns(
            C("_new_run").cum_sum().over(group).alias("segment")
        )
        frame = frame.with_columns(C(name).cum_count().over(*group, "segment").alias(out))
    return frame.select(*KEYS, "run", "flow_run")


def history(path: Path, start: int) -> pl.DataFrame:
    raw = (
        pl.scan_parquet(path / "snapshots.parquet")
        .filter(C("date_id").is_between(start - TRAIN_DAYS, start + TEST_DAYS - 1))
        .select(*KEYS, SIDE, REV)
        .collect()
    )
    return sequences(raw)


def bin_edges(x: pl.Series, count: int, *, width: bool = False) -> list[float]:
    """Right-closed training bins with tied cuts merged and open tails."""
    if x.drop_nulls().is_empty():
        return []

    def quantile(p: float) -> float:
        cut = x.quantile(p, interpolation="linear")
        if cut is None:
            raise ValueError("Missing cut on nonempty training sample.")
        return float(cut)

    if width:
        low, high = quantile(0.01), quantile(0.99)
        return sorted({low + (high - low) * i / count for i in range(1, count)})
    return sorted({quantile(i / count) for i in range(1, count)})


def interval(value: pl.Expr, edges: list[float]) -> pl.Expr:
    if not edges:
        return pl.when(value.is_not_null()).then(0)
    return pl.when(value.is_not_null()).then(pl.sum_horizontal(value > edge for edge in edges))


def rules(train: pl.DataFrame) -> dict[str, pl.Expr]:
    return rule_expressions(thresholds(train))


def thresholds(train: pl.DataFrame):
    return {
        **{(name, 3): bin_edges(train[name], 3) for name in ("typical_depth", "typical_wap_noise")},
        **{("book_pressure", k): bin_edges(train["book_pressure"], k) for k in (3, 5, 10)},
        ("book_pressure", 0): bin_edges(train["book_pressure"], 5, width=True),
    }


def rule_expressions(cuts) -> dict[str, pl.Expr]:
    side = signed(C(SIDE))
    q = C("book_pressure")
    clock = C(TIME)
    share = C("unsigned_auction_share")
    far, near = C("far_price"), C("near_price")
    r = signed(C(REV))
    expressions = {
        "clock_side": pair(C("auction_phase"), side),
        "match_step": pair(signed(C("matched_log_change")), r),
        "side_switch": pair(signed(C(f"{SIDE}_lag_10s")), side),
        "ref_touch": touch("reference_price"),
        "quote_pair": pair(signed(C("bid_move")), signed(C("ask_move"))),
        "publication": pl.when(clock < 300)
        .then(0)
        .otherwise(1 + pair(near.is_not_null(), far.is_not_null(), 2)),
        "near_touch": touch("near_price"),
        "indicative_pair": pair(signed(near - C("wap")), signed(far - near)),
        "stock_style": pair(
            interval(C("typical_depth"), cuts["typical_depth", 3]),
            interval(C("typical_wap_noise"), cuts["typical_wap_noise", 3]),
        ),
        "breadth_flow": pair(signed(C("batch_breadth"), 0.1), r),
        "flow_age": pair(r, interval(C("flow_run"), [1, 3])),
    }
    for name, t in (("side_age", 3), ("side_age_long", 6)):
        expressions[name] = pair(side, interval(C("run"), [1, t]))
    for name, t in (("share_side", 0.2), ("share_small", 0.1), ("share_large", 0.4)):
        expressions[name] = pair(
            side, pl.when(share == 0).then(0).otherwise(1 + (share > t).cast(pl.Int16))
        )
    for name, t in (("pressure_side", 0.6), ("pressure_soft", 0.3), ("pressure_hard", 0.85)):
        expressions[name] = pair(signed(q, t), side)
    for name, t in (("wap_step", 1), ("wap_small", 0.5), ("wap_large", 2)):
        expressions[name] = signed(C("wap_return_10s"), t)
    for name, t in (("far_tail", 1000), ("far_500", 500), ("far_2000", 2000)):
        expressions[name] = signed(C("far_gap"), t)
    for name, t in (("rank_side", 0.8), ("rank_outer", 0.9)):
        expressions[name] = pair(signed(C("batch_rank"), t), side)
    for suffix, factor in (("", 2), ("_wide", 4)):
        expressions[f"depth_pair{suffix}"] = pair(
            signed(C("bid_relative"), np.log(factor)), signed(C("ask_relative"), np.log(factor))
        )
        expressions[f"match{'_wide' if suffix else '_band'}"] = signed(
            C("matched_relative"), np.log(factor)
        )
    for count in (3, 5, 10):
        expressions[f"pressure_q{count}"] = interval(q, cuts["book_pressure", count])
    expressions["pressure_w5"] = interval(q, cuts["book_pressure", 0])
    return expressions


def partitions(frame: pl.DataFrame, n: int) -> dict[str, pl.Series]:
    """Fit partitions on training rows only. Leaf IDs carry no target means."""
    x = frame.select(JOINT).to_numpy().astype(np.float64)
    low, med, high = np.nanquantile(x[:n], [0.01, 0.5, 0.99], axis=0)
    x = np.clip(np.where(np.isfinite(x), x, med), low, high)
    x = (x - x[:n].mean(axis=0)) / np.maximum(x[:n].std(axis=0), 1e-8)
    result = {}
    with threadpool_limits(limits=1):
        for k in (6, 12):
            model = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(x[:n])
            result[f"cluster_{k}"] = pl.Series(model.predict(x))
        for depth in (3, 4):
            tree = DecisionTreeRegressor(
                max_depth=depth, min_samples_leaf=5000, random_state=SEED
            ).fit(x[:n], np.sign(frame["target"][:n].to_numpy()))
            result[f"leaf_{depth}"] = pl.Series(tree.apply(x))
    return result


def make_states(frame: pl.DataFrame, runs: pl.DataFrame, n: int) -> pl.DataFrame:
    context = frame.join(runs, on=KEYS, how="left", maintain_order="left", validate="1:1")
    if context["run"].null_count():
        raise ValueError("A stock-day history is missing.")
    expressions = rules(context.head(n))
    values = context.select(**expressions).with_columns(**partitions(context, n))
    # Nonnegative codes work in both boosters. Reserve zero for undefined states.
    return values.select((C(name).cast(pl.Int16) + 1).fill_null(0) for name in STATES)
