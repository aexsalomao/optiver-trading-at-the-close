"""Freeze the EDA reference tables and transform only the auction prefix at inference."""

import numpy as np
import polars as pl

from analysis import auction_states as states
from analysis import feature_eda_discovery_ablations as sweeps
from analysis import feature_eda_interactions as inter
from analysis import feature_eda_transforms as tr
from analysis import neural_extras as extra
from analysis import optiver_catboost as wide
from analysis import synthetic_index as idx
from analysis.feature_eda_deepdive import KEYS, TIME, load_data
from analysis.submission_targets import leaves, tree_arrays

C = pl.col


def summarize(history, start):
    models = inter.conditional_fit(history, start)
    linear = [
        (a[0].statistics_, a[1].mean_, a[1].scale_, a[2].coef_, a[2].intercept_) for a in models
    ]
    return dict(
        ref=inter.historical_fit(history), linear=linear, coefficients=inter.factor_fit(history)
    )


def apply(context, params):
    frame = inter.apply_historical(context, *params["ref"])
    x = frame.select(inter.CONDITIONAL_INPUTS).to_numpy()
    pred = [
        (np.where(np.isfinite(x), x, fill) - mean) / scale @ coef + intercept
        for fill, mean, scale, coef, intercept in params["linear"]
    ]
    return inter.apply_factors(inter.apply_conditional(frame, *pred), params["coefficients"])


def fit_eda(start):
    from sklearn.cluster import KMeans
    from sklearn.tree import DecisionTreeRegressor

    prior = C("date_id").is_between(start - 120, start - 1)
    history = pl.scan_parquet(idx.DATA / "snapshots.parquet").filter(prior).collect()
    p = {
        "wide": summarize(history.select(wide.STAGE_COLUMNS), start),
        "size": {
            d: tr.training_size_reference(history.filter(C("date_id") >= start - d))
            for d in extra.REFERENCE_DAYS
        },
        "stock": wide.stock_profiles(history),
        "cuts": {
            (gap, count): tr.cut_points(history[gap], gap in tr.SEPARATE_ZERO, bucket_count=count)
            for gap in extra.GAPS
            for count in extra.GAP_BUCKETS
        },
    }
    del history
    train = pl.read_parquet(wide.fold_path(idx.OUT, start), n_rows=250000)
    p["thresholds"] = states.thresholds(train)
    x = train.select(states.JOINT).to_numpy().astype(float)
    low, med, high = np.nanquantile(x, [0.01, 0.5, 0.99], axis=0)
    x = np.clip(np.where(np.isfinite(x), x, med), low, high)
    p["clip"] = (low, med, high, x.mean(0), np.maximum(x.std(0), 1e-8))
    x = (x - x.mean(0)) / np.maximum(x.std(0), 1e-8)
    for k in (6, 12):
        p[f"cluster_{k}"] = (
            KMeans(n_clusters=k, n_init=3, random_state=states.SEED).fit(x).cluster_centers_
        )
    for k in (3, 4):
        m = DecisionTreeRegressor(max_depth=k, min_samples_leaf=5000, random_state=states.SEED).fit(
            x, np.sign(train["target"].to_numpy())
        )
        p[f"leaf_{k}"] = tree_arrays(m)
    del train
    raw = load_data(idx.RAW).filter(prior)
    h = inter.snapshot_features(raw).select(wide.STAGE_COLUMNS)
    p["other"] = summarize(h, start)
    p["groups"] = inter.peer_assignments(h)
    del h
    _, expressions, profiles = sweeps.definitions()
    hist = sweeps.build_frame(raw, expressions)
    template = hist.filter(C("date_id") == start - 1)
    query, _ = sweeps.augment_profiles(hist, template, template, profiles)
    p["weights"] = pl.read_parquet(idx.OUT / f"weights_{start}.parquet").select(
        "stock_id", "index_weight"
    )
    p["profiles"] = query.select("stock_id", TIME, *[f.column for f in profiles])
    return p


class Eda:
    def __init__(self, p):
        self.p = p
        self.rules = states.rule_expressions(p["thresholds"])
        self.items = extra.basic_expressions()
        for (gap, n), cuts in p["cuts"].items():
            self.items[f"bin_{gap}_{n}"] = tr.bins(gap, cuts, separate_zero=gap in tr.SEPARATE_ZERO)
        self.expressions = sweeps.definitions()[1]

    def compute(self, raw):
        p = self.p
        sec = raw[TIME][-1]
        tick = C(TIME) == sec
        archive = wide.snapshot_archive(raw)
        current = archive.filter(tick).sort("stock_id")
        dynamic = apply(current.select(wide.STAGE_COLUMNS), p["wide"])
        f = wide.apply_profiles(current, p["size"][120], p["stock"])
        f = wide.finite_floats(f.hstack(dynamic.select(wide.FITTED)), wide.WIDE)
        runs = (
            states.sequences(archive.select(*KEYS, states.SIDE, states.REV))
            .filter(tick)
            .sort("stock_id")
        )
        context = f.hstack(runs.select("run", "flow_run"))
        coded = context.select(**self.rules)
        x = f.select(states.JOINT).to_numpy().astype(float)
        lo, med, hi, mu, scale = p["clip"]
        x = (np.clip(np.where(np.isfinite(x), x, med), lo, hi) - mu) / scale
        joint = {}
        for k in (6, 12):
            name = f"cluster_{k}"
            joint[name] = np.argmin(np.square(x[:, None, :] - p[name]).sum(2), axis=1)
        for k in (3, 4):
            name = f"leaf_{k}"
            joint[name] = leaves(p[name], x)
        coded = coded.hstack(pl.DataFrame(joint)).select(
            (C(k).cast(pl.Int16) + 1).fill_null(0) for k in states.STATES
        )
        out = {k: f[k].to_numpy() for k in wide.WIDE}

        def add(frame):
            for k in frame.columns:
                if k not in out:
                    out[k] = frame[k].to_numpy()

        first = extra.apply_first(f, raw, self.items, p["size"])
        add(first)
        add(coded)
        second = sweeps.build_frame(raw, self.expressions).filter(tick).sort("stock_id")
        second = second.join(
            p["profiles"], on=["stock_id", TIME], how="left", maintain_order="left"
        )
        add(second)
        other = inter.snapshot_features(raw).filter(tick).sort("stock_id")
        add(other)
        add(inter.apply_peers(apply(other.select(wide.STAGE_COLUMNS), p["other"]), p["groups"]))
        market = idx.market_features(f, p["weights"])
        add(market.drop(KEYS))
        return out
