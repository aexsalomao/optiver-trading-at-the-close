"""Freeze historical index transforms once, then replay one intraday prefix at a time."""

import numpy as np

from analysis import index_families as families
from analysis.index_grid import (
    HISTORY,
    TICKS,
    Grid,
    divide,
    grouped,
    lag,
    mean,
    pair,
    peers,
    positive,
    rank,
    ret,
    sd,
    sign,
    state,
)
from analysis.index_learned import beta, fit_proxy
from analysis.synthetic_index import TIME


def base_features(g):
    for fn in (
        families.foundations,
        families.prices,
        families.liquidity,
        families.agreement,
        families.dynamics,
    ):
        fn(g)


def cuts(x, p=0.2):
    v = x[:HISTORY]
    v = v[np.isfinite(v)]
    return np.quantile(v, [p, 1 - p]) if v.size else None


def regimes(g, w):
    return np.column_stack(
        [mean(positive(g.r), w), mean(g.spread, w), sd(g.r, w), mean(g.u, w), sd(g.q, w)]
    )


def freeze(start, panel):
    from sklearn.cluster import KMeans

    g = Grid(start)
    params: dict = dict(
        w=g.w,
        depth_median=g.depth_median,
        stress_cap=g.stress_cap,
        tail_limits=g.tail_limits,
        depth=np.nanmedian(g.depth[:HISTORY].reshape(-1, 55, 200), axis=0),
        cuts=[],
    )

    def capture(x, p=0.2):
        edge = cuts(x, p)
        params["cuts"].append((p, edge))
        return np.zeros_like(x) if edge is None else state(x, *edge)

    g.bins = capture
    g.flush = lambda number: None
    g.add = lambda *args, **kwargs: None
    base_features(g)
    for tag, w, k, heavy in lead_settings(g):
        factor = peers(g.r, w * (g.w >= 0.02) if heavy else w)
        data = np.stack([g.r, factor] + [lag(factor, j) for j in range(1, k)], axis=2)
        slopes = np.zeros((200, k + 1))
        for j in range(200):
            x, y = data[: HISTORY - 1, j, :], g.r[1:HISTORY, j]
            ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
            if ok.sum() >= 200:
                z = x[ok] - x[ok].mean(axis=0)
                slopes[j] = np.linalg.solve(
                    z.T @ z + 500 * np.eye(k + 1), z.T @ (y[ok] - y[ok].mean())
                )
        params["lead_" + tag] = slopes
    for tag, w, shrink in beta_settings(g):
        m = peers if tag == "peer" else mean
        params["beta_" + tag] = [shrink + (1 - shrink) * beta(x, m(x, w)) for x in (g.r, g.u)]
    r = g.r[:HISTORY]
    mu, scale = np.nanmean(r, axis=0), np.nanstd(r, axis=0)
    z = np.nan_to_num(divide(r - mu, scale))
    axes = np.linalg.eigh(z.T @ z)[1][:, ::-1][:, :8]
    params["pca"] = mu, scale, axes
    for k in (4, 8, 12):
        cluster = KMeans(n_clusters=k, random_state=2026, n_init=5).fit_predict(axes).astype(float)
        params["cluster" + str(k)] = cluster
        params["cut" + str(k)] = cuts(grouped(r, cluster, g.w)[1])
    params["equal_cut"] = cuts(grouped(r, params["cluster8"], g.equal)[1])
    secs = panel[TIME].to_numpy()[::200]
    x = panel["r"].to_numpy().reshape(-1, 200)
    y = panel["implied"].to_numpy().reshape(-1, 200).mean(axis=1)
    for name, keep in (("early", secs < 300), ("late", secs >= 300), ("pooled", secs >= 0)):
        coeff = fit_proxy(x[keep], y[keep])
        params[name] = coeff if coeff is not None else np.full(200, np.nan)
    for tag, w, k in regime_settings(g):
        if tag in ("inputs", "products"):
            continue
        x = regimes(g, w)[:HISTORY]
        mu, scale = np.nanmean(x, axis=0), np.nanstd(x, axis=0)
        centers = (
            KMeans(n_clusters=k, random_state=2026, n_init=5)
            .fit(np.nan_to_num((x - mu) / scale))
            .cluster_centers_
        )
        params["regime_" + tag] = mu, scale, centers
    params["spread"] = cuts(g.spread)
    return params


def lead_settings(g):
    return (
        ("main", g.w, 3, True),
        ("equal", g.equal, 3, True),
        ("one", g.w, 1, True),
        ("all", g.w, 3, False),
    )


def beta_settings(g):
    return (
        ("main", g.w, 0.5),
        ("equal", g.equal, 0.5),
        ("ols", g.w, 0.0),
        ("unit", g.w, 1.0),
        ("peer", g.w, 0.5),
    )


def regime_settings(g):
    return (
        ("main", g.w, 5),
        ("equal", g.equal, 5),
        ("three", g.w, 3),
        ("eight", g.w, 8),
        ("inputs", g.w, 5),
        ("products", g.w, 5),
    )


class Intraday:
    def __init__(self, params, values, present, tick, ids):
        self.params = params
        self.w = params["w"]
        self.equal = np.ones_like(self.w) / 200
        self.depth_median = params["depth_median"]
        self.stress_cap = params["stress_cap"]
        self.tail_limits = params["tail_limits"]
        self.thresholds = iter(params["cuts"])
        self.visible = present
        self.tick, self.ids = tick, ids
        self.t = np.arange(TICKS)[:, None] * 10.0
        self.wap, self.q, self.u = (
            values["wap"],
            values["book_pressure"],
            values["signed_auction_share"],
        )
        self.mid = (values["bid_price"] + values["ask_price"]) / 2
        self.spread = 10000 * divide(values["ask_price"] - values["bid_price"], self.mid)
        self.depth = values["bid_size"] + values["ask_size"]
        self.ref, self.near, self.far = (
            values["reference_price"],
            values["near_price"],
            values["far_price"],
        )
        self.h, self.i, self.side = (
            values["matched_size"],
            values["imbalance_size"],
            values["imbalance_buy_sell_flag"],
        )
        self.r, self.r60 = ret(self.wap), ret(self.wap, 6)
        self.gap = 10000 * (divide(self.ref, self.wap) - 1)
        self.depth_ratio = divide(self.depth, params["depth"])
        self.out = {}

    def add(self, number, recipe, numeric, categories):
        for kind, fields in (("N", numeric), ("C", categories)):
            for name, x in fields.items():
                key = f"{number:02}_{recipe}_{kind}_{name}"
                self.out[key] = np.broadcast_to(x, (55, 200))[self.tick, self.ids].astype(
                    np.float32
                )

    def bins(self, x, p=0.2):
        quantile, edge = next(self.thresholds)
        if quantile != p:
            raise ValueError("Category order changed")
        return np.zeros_like(x) if edge is None else state(x, *edge)

    def flush(self, number):
        pass

    def features(self, raw, direct):
        base_features(self)
        if next(self.thresholds, None) is not None:
            raise ValueError("Unused training threshold")
        learned(self, self.params, raw, direct)
        return self.out


def learned(g, params, raw, direct):
    for tag, w, k, heavy in lead_settings(g):
        factor = peers(g.r, w * (g.w >= 0.02) if heavy else w)
        data = np.stack([g.r, factor] + [lag(factor, j) for j in range(1, k)], axis=2)
        slopes = params["lead_" + tag]
        impulse = np.sum(data[:, :, 1:] * slopes[:, 1:], axis=2)
        horizon = 1.0 + np.argmax(np.abs(slopes[:, 1:]), axis=1)
        magnitude = np.max(np.abs(slopes[:, 1:]), axis=1)
        g.add(
            20,
            tag,
            dict(peer=factor, impulse=impulse, forecast=impulse + slopes[:, 0] * g.r),
            dict(
                direction=pair(sign(impulse), sign(g.r)),
                delay=horizon[None, :],
                strength=state(magnitude[None, :], *cuts(magnitude[None, :])),
            ),
        )
    g.add(20, "own", dict(own=g.r), dict(own=sign(g.r)))

    for tag, w, _shrink in beta_settings(g):
        m = peers if tag == "peer" else mean
        b, pressure = params["beta_" + tag]
        dev = g.r60 - b * m(g.r60, w)
        diff = g.u - pressure * m(g.u, w)
        g.add(
            21,
            tag,
            dict(beta=b, return_residual=dev, pressure_residual=diff),
            dict(beta=state(b, 0.8, 1.2), residual=pair(sign(dev), sign(diff))),
        )

    mu, scale, axes = params["pca"]
    z = np.nan_to_num(divide(g.r - mu, scale))
    for tag, w, k, n in (
        ("main", g.w, 8, 3),
        ("equal", g.equal, 8, 3),
        ("four", g.w, 4, 3),
        ("twelve", g.w, 12, 3),
        ("pc1", g.w, 8, 1),
        ("pc6", g.w, 8, 6),
    ):
        cluster = params["cluster" + str(k)]
        edges = params["equal_cut" if tag == "equal" else "cut" + str(k)]
        ctr, s, pct = grouped(g.r, cluster, w)
        score = z @ axes[:, :n]
        residual = g.r - mu - (score @ axes[:, :n].T) * scale
        g.add(
            22,
            tag,
            dict(peer=ctr, rank=pct, scale=s, pc1=score[:, 0:1], residual=residual),
            dict(
                cluster=1.0 + cluster[None, :],
                lead=pair(sign(g.r), sign(ctr)),
                regime=state(s, *edges),
                factor=sign(residual),
            ),
        )

    designs = {
        "main": np.where(g.t < 300, params["early"], params["late"]),
        "pooled": params["pooled"][None, :],
    }
    for tag, shrink in (("main", 0.0), ("pooled", 0.0), ("half", 0.5)):
        weights = designs["main" if tag == "half" else tag]
        proxy = (1 - shrink) * weights + shrink * g.w
        # Omit rows without an identifiable fit. All inputs are contemporaneous.
        valid = np.isfinite(weights[:, 0:1])
        tilt = np.where(valid, mean(g.r60, proxy) - mean(g.r60, g.w), np.nan)
        shift = np.where(valid, mean(g.q, proxy) - mean(g.q, g.w), np.nan)
        g.add(
            23,
            tag,
            dict(tilt=tilt, queue=shift, weight=proxy - g.w),
            dict(
                deviation=state(tilt, -0.001, 0.001),
                queue=sign(shift),
                change=state(proxy - g.w, -0.00001, 0.00001),
            ),
        )

    spread = state(g.spread, *params["spread"])
    for tag, w, k in regime_settings(g):
        breadth = mean(positive(g.r), w)
        stress = mean(g.spread, w)
        rel = g.r - mean(g.r, w)
        if tag not in ("inputs", "products"):
            mu, scale, centers = params["regime_" + tag]
            z = np.nan_to_num((regimes(g, w) - mu) / scale)
            distance = np.square(z[:, None, :] - centers).sum(axis=2)
            scores = np.exp(-0.5 * (distance - distance.min(axis=1, keepdims=True)))
            prob = scores / scores.sum(axis=1, keepdims=True)
            code = 1.0 + prob.argmax(axis=1, keepdims=True)
        event = pair(pair(1.0 + (g.w >= 0.02), sign(g.u)), spread)
        num = dict(pressure=g.w * g.u * g.spread, momentum=rel * breadth, stress=stress * g.t)
        cats = dict(event=event)
        if tag == "inputs":
            num = dict(
                weight=g.w,
                pressure=g.u,
                spread=g.spread,
                momentum=rel,
                breadth=breadth,
                stress=stress,
                time=g.t,
            )
            cats = dict(heavy=1.0 + (g.w >= 0.02), pressure=sign(g.u), spread=spread)
        elif tag != "products":
            num.update({f"prob{j}": prob[:, j : j + 1] for j in range(k)})
            cats.update(regime=code, transition=pair(lag(code), code))
        g.add(24, tag, num, cats)
    for tag, w, alpha in (
        ("main", g.w, 1.0),
        ("equal", g.equal, 1.0),
        ("half", g.w, 0.5),
        ("raw", g.w, 0.0),
        ("direct", g.w, 1.0),
    ):
        market = mean(raw, w)
        pred = direct if tag == "direct" else raw - alpha * market
        num = dict(forecast=pred)
        cats = dict(direction=sign(pred), quantile=state(rank(pred, w), 0.2, 0.8))
        if tag not in ("direct", "raw"):
            num.update(raw=raw, market=market, disagreement=pred - direct)
            cats["disagree"] = pair(sign(pred), sign(direct))
        g.add(25, tag, num, cats)
