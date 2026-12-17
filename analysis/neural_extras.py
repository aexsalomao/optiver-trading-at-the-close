"""Recover the column sweeps and interaction inputs outside the wide feature archive."""

import argparse
from pathlib import Path

import polars as pl
from threadpoolctl import threadpool_limits

from analysis.auction_states import history, make_states
from analysis.feature_eda_deepdive import load_data
from analysis.feature_eda_discovery_ablations import augment_profiles, build_frame, definitions
from analysis.feature_eda_interactions import augment, configurations, snapshot_features
from analysis.feature_eda_transform_ablations import (
    AUCTION_FLOORS,
    BOOK_FLOORS,
    FAR_CAPS,
    GAP_BUCKETS,
    GAPS,
    LOG_SCALES,
    MINUTE_WIDTHS,
    PHASE_BOUNDARIES,
    REFERENCE_DAYS,
    WAP_LAGS,
    auction_share,
    book_pressure,
)
from analysis.feature_eda_transforms import (
    HISTORICAL_SIZE,
    add_wap_change,
    bucket,
    relative_sizes,
    training_size_reference,
)
from analysis.optiver_catboost import WIDE, fold_path, write_parquet
from analysis.synthetic_index import DATA, FOLDS, KEYS, OUT, TEST_DAYS, TIME, TRAIN_DAYS

ROOT = Path("artifacts/neural")
PUBLIC = Path("docs/wiki/assets/neural")
C = pl.col


def align(keys: pl.DataFrame, frame: pl.DataFrame) -> pl.DataFrame:
    joined = keys.join(
        frame.with_columns(pl.lit(True).alias("_found")),
        on=KEYS,
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    if joined["_found"].null_count():
        raise ValueError("Missing features in keyed join")
    return joined.drop("_found")


def first_pass(
    frame: pl.DataFrame, history: pl.DataFrame, raw: pl.DataFrame, start: int
) -> pl.DataFrame:
    items = basic_expressions()
    for gap in GAPS:
        for count in GAP_BUCKETS:
            items[f"bin_{gap}_{count}"] = bucket(gap, history, bucket_count=count)
    refs = {
        days: training_size_reference(history.filter(C("date_id") >= start - days))
        for days in REFERENCE_DAYS
    }
    return apply_first(frame, raw, items, refs)


def basic_expressions():
    items = {f"clock_{w}": C(TIME) // w for w in MINUTE_WIDTHS}
    for i, cuts in enumerate(PHASE_BOUNDARIES):
        items[f"phase_{i}"] = pl.sum_horizontal([C(TIME) >= c for c in cuts])
    for a in AUCTION_FLOORS:
        for signed in (True, False):
            items[f"share_{a}_{signed}"] = auction_share(a, signed=signed)
    for floor in BOOK_FLOORS:
        items[f"book_{floor}"] = book_pressure(floor)
    for cap in FAR_CAPS:
        if cap:
            items[f"cap_{cap}"] = C("far_gap").clip(-cap, cap)
    for scale in LOG_SCALES:
        items[f"notional_{scale}"] = (
            C("imbalance_buy_sell_flag") * (C("imbalance_size") / scale).log1p()
        )
    return items


def apply_first(frame, raw, items, refs):
    results = [frame.select(**items)]
    for days, ref in refs.items():
        basic = frame.select(*KEYS, *HISTORICAL_SIZE)
        results.append(
            relative_sizes(basic, *ref).select(
                C(k).alias(f"{k}_{days}") for k in HISTORICAL_SIZE.values()
            )
        )
    prior = raw.select(*KEYS, "wap")
    for h in WAP_LAGS:
        if h != 30:
            col = f"wap_change_{h}s"
            results.append(
                align(frame.select(KEYS), add_wap_change(prior, h).select(*KEYS, col)).select(col)
            )
    return pl.concat(results, how="horizontal")


def build(raw: pl.DataFrame, start: int, *, workspace: Path | None = None) -> None:
    frame = pl.read_parquet(fold_path(workspace or OUT, start))
    keys = frame.select(KEYS)
    n = int((frame["split"] == "train").sum())
    states = make_states(frame, history(DATA, start), n)
    print(start, "auction states", states.width, flush=True)
    archive = (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(C("date_id").is_between(start - TRAIN_DAYS, start - 1))
        .collect()
    )
    first = first_pass(frame, archive, raw, start)
    del archive
    sweeps, expressions, profiles = definitions()
    columns = sorted(
        {item.column for sweep in sweeps for item in sweep.settings} - set(WIDE) - {"baseline"}
    )
    complete = build_frame(raw, expressions)
    hist = complete.filter(C("date_id") < start)
    selected = align(keys, complete)
    tr, va = augment_profiles(hist, selected.head(n), selected.slice(n), profiles)
    if not pl.concat([tr.select(KEYS), va.select(KEYS)]).equals(keys):
        raise ValueError("Profile alignment")
    second = pl.concat([tr.select(columns), va.select(columns)])
    del complete, hist, selected, tr, va
    print(start, "column sweeps", first.width, second.width, flush=True)
    features = snapshot_features(raw)
    variants, _ = configurations()
    tr, va = augment(
        features.filter(C("date_id") < start), features, keys.head(n), keys.slice(n), start
    )
    context = pl.concat([tr, va])
    if not context.select(KEYS).equals(keys):
        raise ValueError("Context alignment")
    new = sorted(
        (set().union(*variants.values()) | set(features.columns))
        - set(WIDE)
        - set(second.columns)
        - set(first.columns)
        - set(KEYS)
        - {"target"}
    )
    local = align(keys, features.select(*KEYS, *[k for k in new if k in features.columns]))
    interaction = local.drop(KEYS).hstack(context.select([k for k in new if k in context.columns]))
    if set(new) != set(interaction.columns):
        raise ValueError(set(new) - set(interaction.columns))
    result = pl.concat([keys, states, first, second, interaction], how="horizontal")
    result = result.with_columns(pl.col(pl.Float64).cast(pl.Float32))
    write_parquet((workspace or ROOT) / f"extras_{start}.parquet", result)
    print(start, "supplemental columns", result.width - len(KEYS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    raw = load_data(Path("data/raw/train.csv"))
    with threadpool_limits(limits=1, user_api="blas"):
        for s in FOLDS:
            if args.resume and (ROOT / f"extras_{s}.parquet").exists():
                continue
            build(raw.filter(C("date_id").is_between(s - TRAIN_DAYS, s + TEST_DAYS - 1)), s)
