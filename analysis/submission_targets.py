"""Historical target summaries, prior-day updates and frozen auxiliary learners."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]

from analysis.feature_eda_deepdive import TIME
from analysis.feature_eda_transforms import current_transforms
from analysis.index_grid import HISTORY, TICKS, divide, ret
from analysis.target_features import Panel, historical_cells, live
from analysis.target_supervision import network, normalize, propagate


def tree_arrays(model):
    t = model.tree_
    return t.children_left, t.children_right, t.feature, t.threshold


def leaves(tree, x):
    left, right, f, limit = tree
    nodes = np.zeros(len(x), dtype=int)
    x = x.astype(np.float32)
    while True:
        rows = np.flatnonzero(left[nodes] >= 0)
        if not rows.size:
            return nodes
        n = nodes[rows]
        nodes[rows] = np.where(x[rows, f[n]] <= limit[n], left[n], right[n])


def daily(y, p):
    err = y - p
    mask = np.isfinite(err)
    x = np.where(mask, p, 0.0)
    return np.array(
        [
            np.nansum(abs(y), axis=0),
            np.isfinite(y).sum(0),
            np.nansum(err, axis=0),
            mask.sum(0),
            np.nansum(x * err, axis=0),
            np.sum(x * x, axis=0),
        ]
    )


def day_profile(history, day, ref):
    keys = sorted(d for d in history if d < day)[-60:]
    z = np.array([history[d] for d in keys]) if keys else np.empty((0, 6, len(ref)))
    result = {}
    for v, k in (("main", 5), ("alt", 20)):
        a, b = z[-k:, :2].sum(axis=0)
        level = divide(a, b)
        result[f"f03_{v}_level"] = level
        result[f"f03_{v}_ratio"] = divide(level, ref)
    for v, k in (("main", 20), ("alt", 5), ("slow", 60)):
        a, b, c, d = z[-k:, 2:].sum(axis=0)
        result[f"f25_{v}_bias"] = a / (b + 500)
        result[f"f25_{v}_slope"] = np.clip(c / (d + 2000), -0.5, 0.5)
    return result


def fit_targets(start):
    from analysis.target_history import ROOT

    a = Panel(start)
    y = a.y[:HISTORY]
    e = y - a.p[:HISTORY]
    r = a.r[:HISTORY]
    # Only stock and clock summaries here. No live inputs or row labels.
    static = (
        pl.read_parquet(ROOT / f"features_{start}.parquet")
        .filter(pl.col("date_id") == start)
        .sort(TIME, "stock_id")
    )
    params: dict = dict(
        start=start,
        static={
            k: static[k].to_numpy().reshape(55, 200)
            for k in static.columns
            if k.startswith(("f01_", "f02_", "f04_", "f12_"))
        },
        level=np.nanmean(abs(y[-60 * 55 :]), axis=0),
        days={},
    )
    for i in range(60, 150):
        sl = slice(i * TICKS, (i + 1) * TICKS)
        params["days"][start - 120 + i] = daily(a.y[sl], a.p[sl])

    def table(c, label, maximum, minimum=100):
        # Request all possible codes against the original historical summaries.
        ids = np.arange(maximum)
        params[label] = historical_cells(
            np.vstack([c[:HISTORY], np.resize(ids, (int(np.ceil(maximum / 200)), 200))]),
            label_data[0],
            minimum=minimum,
        )
        params[label] = {k: v.ravel()[:maximum] for k, v in params[label].items()}

    label_data = [y]
    for b in (10, 5):
        for name, x in (("book", a.q), ("pressure", a.u), ("gap", a.g)):
            k = f"{name}_{b}"
            params[k] = np.nanquantile(x[:HISTORY], np.arange(1, b) / b)
            table(
                np.where(np.isfinite(x), 1 + np.searchsorted(params[k], x), 0), k + "_cells", b + 1
            )
    u = np.nan_to_num(np.sign(a.u), nan=-2) + 2
    q = np.nan_to_num(np.sign(a.q), nan=-2) + 2
    phase = a.stock * 4 + a.phase
    cell = phase * 4 + u
    table(a.phase * 4 + u, "parent", 16)
    table(cell, "child", 3200, 1)
    params["spread"] = np.nanmedian(a.spread[:HISTORY])
    joint = ((a.phase * 4 + q) * 4 + u) * 2 + (a.spread > params["spread"])
    for v, c, maximum in (("main", joint, 128), ("alt", cell * 4 + q, 12800)):
        label_data[0] = y
        table(c, "joint_" + v, maximum)
        label_data[0] = e
        table(c, "err_" + v, maximum)
    for v, k in (("main", 120), ("alt", 30)):
        b = np.zeros((200, 3))
        x = np.stack([a.u, a.q, a.g], axis=-1)
        for j in range(200):
            z = x[HISTORY - k * 55 : HISTORY, j]
            t = y[-k * 55 :, j]
            ok = np.isfinite(z).all(1) & np.isfinite(t)
            if ok.sum() > 100:
                z = z[ok] - z[ok].mean(0)
                b[j] = np.linalg.solve(z.T @ z + 100 * np.eye(3), z.T @ t[ok])
        params["b_" + v] = b
    for v, x in (("main", y), ("alt", abs(y)), ("residual", e), ("returns", r)):
        params["network_" + v] = network(x, 10)
    z = normalize(r)
    dest = np.nan_to_num(y - np.nanmean(y, axis=0))
    inv = np.linalg.inv(z.T @ z + 1000 * np.eye(200))
    b = inv @ z.T @ dest
    b -= inv * (np.diag(b) / np.diag(inv))[None, :]
    np.fill_diagonal(b, 0.0)
    params["rstats"] = np.nanmean(r, 0), np.nanstd(r, 0)
    for v, k in (("main", 10), ("alt", 30), ("small", 3)):
        order = np.argpartition(abs(b), -k, axis=0)[-k:]
        edges = np.zeros_like(b)
        np.put_along_axis(edges, order, np.take_along_axis(b, order, axis=0), axis=0)
        params["edges_" + v] = edges
    z = normalize(y)
    vec = np.linalg.eigh(z.T @ z)[1]
    for v, k in (("main", 3), ("alt", 8)):
        params["proj_" + v] = vec[:, -k:] @ vec[:, -k:].T
    fit_models(a, params)
    return params


def fit_models(a, params):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.tree import DecisionTreeRegressor

    y = a.y[:HISTORY].ravel()
    rng = np.random.default_rng(2026 + a.start)
    sample = rng.choice(np.flatnonzero(np.isfinite(y)), 80000, replace=False)
    y = y[sample]
    p = a.p[:HISTORY].ravel()[sample]
    fields = [a.q, a.u, a.g, a.r, a.p, a.spread, a.depth, a.flow, a.clock]
    x = np.column_stack([np.broadcast_to(f, a.y.shape)[:HISTORY].ravel()[sample] for f in fields])
    mu = np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    x = np.nan_to_num((x - mu) / scale).clip(-8, 8)
    params["mu"] = mu
    params["scale"] = scale
    params["aux"] = []

    def aux(label: np.ndarray, objective: str, alpha: float = 0.5) -> None:
        model = lgb.train(
            dict(
                objective=objective,
                alpha=alpha,
                num_leaves=15,
                min_data_in_leaf=400,
                num_threads=5,
                verbosity=-1,
                seed=2026,
                learning_rate=0.11,
                deterministic=True,
                force_col_wise=True,
            ),
            lgb.Dataset(x, label=label),
            num_boost_round=32,
        )
        params["aux"].append(model.model_to_string())

    aux(abs(y - p), "regression_l1")
    for label in (abs(y - p) > 15, y * p < 0, y > 0):
        aux(label, "binary")
    aux(abs(y), "regression_l1")
    aux(abs(y) > 20, "binary")
    aux(y, "regression_l1")
    for alpha in (0.1, 0.9, 0.25, 0.75):
        aux(y, "quantile", alpha)
    for v, k in (("main", 2), ("alt", 5)):
        pls = PLSRegression(n_components=k, scale=False).fit(x, y)
        params["pls_" + v] = x.mean(0), pls.x_rotations_
    for v, k in (("main", 3), ("alt", 6)):
        model = DecisionTreeRegressor(max_depth=k, min_samples_leaf=700, random_state=2026)
        model.fit(x, np.sign(y))
        train = model.apply(x)

        stats = np.zeros((model.tree_.node_count, 4))
        for code in np.unique(train):
            mask = train == code
            stats[code] = [
                np.median(y[mask]),
                np.mean(y[mask] > 0),
                np.mean(abs(y[mask])),
                np.median(y[mask] - p[mask]),
            ]
        params["tree_" + v] = tree_arrays(model), stats


def analogue_data(path: Path, params):
    # Reconstruct the reference set from Kaggle's own competition mount.
    start = params["start"]
    raw = (
        pl.scan_csv(path, schema_overrides={"near_price": pl.Float64, "far_price": pl.Float64})
        .filter(pl.col("date_id").is_between(start - 120, start - 1))
        .collect()
    )
    frame = current_transforms(raw).sort("date_id", TIME, "stock_id")
    loc = (
        (frame["date_id"].to_numpy() - start + 120) * 55 + frame[TIME].to_numpy() // 10
    ) * 200 + frame["stock_id"].to_numpy()
    data = np.full((HISTORY * 200, 5), np.nan)
    data[loc, :] = frame.select(
        "book_pressure", "signed_auction_share", "reference_gap", "wap", "target"
    ).to_numpy()
    data[:, :4] = data[:, :4].astype(np.float32)
    data[:, 3] = ret(data[:, 3].reshape(-1, 200)).ravel()
    sel = np.random.default_rng(2026 + start).choice(
        np.flatnonzero(np.isfinite(data[:, 4])), 80000, replace=False
    )
    x = np.nan_to_num((data[sel, :4] - params["mu"][:4]) / params["scale"][:4]).clip(-8, 8)
    return cKDTree(x), data[sel, 4]


class Targets:
    def __init__(self, params, path):
        self.params = params
        self.models = [lgb.Booster(model_str=s) for s in params["aux"]]
        self.analogues, self.labels = analogue_data(path, params)
        self.days = params["days"].copy()

    def begin(self, day):
        self.profile = day_profile(self.days, day, self.params["level"])

    def add(self, i, variant, **fields):
        for k, v in fields.items():
            a = np.asarray(v)
            if a.ndim == 2:
                a = np.broadcast_to(a, (55, 200))[self.tick]
            self.out[f"f{i:02}_{variant}_{k}"] = a

    def features(self, grid, arrays):
        p = self.params
        t = self.tick = grid.tick
        self.r, self.u, self.q = grid.r, grid.u, grid.q
        self.wap, self.w, self.equal = grid.wap, grid.w, grid.equal
        self.g, self.p = arrays["reference_gap"], arrays["baseline"]
        self.clock = grid.t / 10
        self.out = {k: v[t] for k, v in p["static"].items()}
        self.out.update(self.profile)
        error = live(self, begin=0)[t]
        pred = self.p[t]
        for v in ("main", "alt", "slow"):
            self.add(
                25,
                v,
                adjustment=self.profile[f"f25_{v}_bias"] + self.profile[f"f25_{v}_slope"] * pred,
            )
        u, q, g, r = self.u[t], self.q[t], self.g[t], self.r[t]
        for v, b in (("main", 10), ("alt", 5)):
            for name, x in (("book", q), ("pressure", u), ("gap", g)):
                k = f"{name}_{b}"
                code = np.where(np.isfinite(x), 1 + np.searchsorted(p[k], x), 0)
                for field in ("median", "size", "up", "tail"):
                    self.out[f"f05_{v}_{name}_{field}"] = p[k + "_cells"][field][code]
        side = (2 + np.nan_to_num(np.sign(u), nan=-2)).astype(int)
        queue = (2 + np.nan_to_num(np.sign(q), nan=-2)).astype(int)
        phase = int(np.searchsorted([24, 30, 49], t, side="right"))
        parent = phase * 4 + side
        child = np.arange(200) * 16 + parent
        for v, k in (("main", 500), ("alt", 50)):
            n = p["child"]["n"][child]
            values = {
                a: (np.nan_to_num(p["child"][a][child]) * n + k * p["parent"][a][parent]) / (n + k)
                for a in ("avg", "up", "size")
            }
            self.add(6, v, **values, count=n, contrast=values["avg"] - p["parent"]["avg"][parent])
        spread = arrays["spread_bps"][t]
        joint = ((phase * 4 + queue) * 4 + side) * 2 + (spread > p["spread"])
        for v, code in (("main", joint), ("alt", child * 4 + queue)):
            self.add(
                7, v, **{a: p["joint_" + v][a][code] for a in ("median", "up", "tail", "size")}
            )
            h = p["err_" + v]
            self.add(
                13,
                v,
                gradient=h["gradient"][code],
                under=h["up"][code],
                gradient_abs=abs(h["gradient"][code]),
            )
            a = np.column_stack((u, q, g)) * p["b_" + v]
            self.add(8, v, auction=a[:, 0], book=a[:, 1], gap=a[:, 2], impact=a.sum(1))
        for v in ("main", "alt", "returns", "residual"):
            w = p["network_" + v]
            self.add(16, v, ret=propagate(r, w), auction=propagate(u, w), queue=propagate(q, w))
        for v, key in (("main", "residual"), ("alt", "main"), ("returns", "returns")):
            w = p["network_" + key]
            peer = propagate(error, w)
            self.add(
                19,
                v,
                error=peer,
                dispersion=propagate(abs(error), abs(w)),
                agreement=peer * error,
                breadth=propagate(np.sign(error), w),
            )
        mu, sd = p["rstats"]
        now = np.nan_to_num(divide(r - mu, sd))
        for v in ("main", "alt", "small"):
            w = p["edges_" + v]
            self.add(
                17, v, move=now @ w, auction=propagate(u, w), centrality=np.sum(abs(w), axis=0)
            )
        for v in ("main", "alt"):
            w = p["proj_" + v]
            self.add(
                18,
                v,
                factor=now @ w,
                residual=now - now @ w,
                pressure=np.nan_to_num(u) @ w,
                leverage=np.diag(w),
            )
        x = np.column_stack(
            [
                q,
                u,
                g,
                r,
                pred,
                spread,
                arrays["log_depth"][t],
                arrays["auction_share_revision_10s"][t],
                np.full(200, t),
            ]
        )
        x = np.nan_to_num((x - p["mu"]) / p["scale"]).clip(-8, 8)
        aux = [np.asarray(m.predict(x, num_threads=1)) for m in self.models]
        risk, large, wrong, direction, size, tail, center = aux[:7]
        self.add(15, "main", risk=risk, scaled=divide(pred, risk))
        self.add(15, "alt", large=large, wrong=wrong)
        self.add(
            20,
            "main",
            direction=direction,
            magnitude=size,
            tail=tail,
            combined=(2 * direction - 1) * size,
        )
        self.add(20, "alt", direction=direction)
        self.add(20, "size", magnitude=size, tail=tail)
        distance, rows = self.analogues.query(x[:, :4], k=32)
        for i, (v, k) in enumerate((("main", 32), ("alt", 8))):
            lower, upper = aux[7 + 2 * i : 9 + 2 * i]
            self.add(
                21,
                v,
                median=center,
                width=upper - lower,
                skew=upper + lower - 2 * center,
                miss=center - pred,
            )
            mean, rotation = p["pls_" + v]
            scores = (x - mean) @ rotation
            self.add(22, v, **{f"component{j}": z for j, z in enumerate(scores.T)})
            tree, stats = p["tree_" + v]
            leaf = stats[leaves(tree, x)]
            self.add(23, v, median=leaf[:, 0], up=leaf[:, 1], size=leaf[:, 2], bias=leaf[:, 3])
            y = self.labels[rows[:, :k]]
            self.add(
                24,
                v,
                median=np.median(y, axis=1),
                direction=np.mean(np.sign(y), 1),
                magnitude=np.mean(abs(y), 1),
                distance=distance[:, k - 1],
            )
        return {key: v[grid.ids].astype(np.float32) for key, v in self.out.items()}
