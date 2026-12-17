"""A common causal feature panel for every stock, date and training size."""

import polars as pl

from analysis.optiver_catboost import STATIC

C = pl.col
TIME = "seconds_in_bucket"
SNAP = ["date_id", TIME]
ENTITY = ["date_id", "stock_id"]
SORT = [*SNAP, "stock_id"]
CONTEXT = [
    "signed_auction_share",
    "book_pressure",
    "wap_return_10s",
    "reference_gap",
    "spread_bps",
    "log_depth",
    "matched_growth",
]


def expand(snapshots: pl.DataFrame) -> pl.DataFrame:
    """Input is the sorted, unfiltered snapshot archive including unlabelled stocks."""
    q, u, gap, spread, depth, r = map(C, (CONTEXT[1], CONTEXT[0], *CONTEXT[3:6], CONTEXT[2]))
    bid, ask = C("bid_size"), C("ask_size")
    change = C("auction_share_revision_10s")
    mid = (C("bid_price") + C("ask_price")) * 0.5
    extras = {
        "book_value": (bid - ask) / (1 + C("matched_size")),
        "book_slope": q * spread,
        "ref_mid": 1e4 * (C("reference_price") - mid),
        "mid_wap": 1e4 * (mid - C("wap")),
        "near_mid": 1e4 * (C("near_price") - mid),
        "flow_spread": C("net_flow") * spread,
        "pressure_product": q * u,
        "relative_liquidity": (bid + ask) / (1 + C("matched_size")),
        "relative_unmatched": C("signed_imbalance") / (1 + bid + ask),
        "queue_change": (bid + ask).log1p().diff().over(ENTITY),
        "wap_accel": 6 * r - C("wap_return_60s"),
        "wap_session": 10000 * (C("wap") - 1),
        "share_velocity": change * spread,
    }
    for key in [
        "wap_return_10s",
        "wap_return_60s",
        "book_pressure",
        "signed_auction_share",
        "reference_gap",
        "spread_bps",
        "log_depth",
        "near_gap",
        "bid_queue_update",
        "ask_queue_update",
        "net_flow",
    ]:
        x = C(key)
        avg = x.mean().over(SNAP)
        extras["market_" + key] = avg
        extras["relative_" + key] = x - avg
    for name, x in [
        ("gap", gap),
        ("depth", depth),
        ("book", q),
        ("pressure", u),
        ("spread", spread),
        ("near", C("near_gap")),
        ("far", C("far_gap")),
    ]:
        for ticks in (1, 6):
            valid = (C(TIME) - C(TIME).shift(ticks)).over(ENTITY) == ticks * 10
            extras[f"delta_{name}_{ticks}"] = pl.when(valid).then(x.diff(ticks).over(ENTITY))
    for key, x in [
        ("book", q),
        ("gap", gap),
        ("pressure", u),
        ("noise", r.abs()),
        ("spread", spread),
    ]:
        extras["trailing_" + key] = x.rolling_mean(6, min_samples=1).over(ENTITY)
    return snapshots.select(
        *SORT,
        "target",
        *(k for k in STATIC if k not in SORT),
        *(e.cast(pl.Float32).alias(k) for k, e in extras.items()),
    )


def inputs(frame):
    return [k for k in frame.columns if k not in ("date_id", "target", "stock_id")]
