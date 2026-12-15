"""Training-only cross-stock models, alternative basket fits and OOF auxiliaries."""

import json

import numpy as np
import polars as pl
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from analysis.index_grid import (
    HISTORY,
    SHAPE,
    TICKS,
    A,
    Grid,
    bins,
    divide,
    grouped,
    lag,
    mean,
    pair,
    peers,
    positions,
    positive,
    rank,
    sd,
    sign,
    state,
    total,
)
from analysis.index_screen import Evaluation, oof
from analysis.optiver_catboost import write_json
from analysis.synthetic_index import (
    FOLDS,
    SNAPSHOT,
    TEST_DAYS,
    TIME,
    TRAIN_DAYS,
    full_panel,
    observed_returns,
    read_raw,
)

C = pl.col


def lead(g: Grid) -> None:
    """Fit the next 10s change on own and peer lags from the training panel only."""
    for tag, w, k, heavy in (
        ("main", g.w, 3, True),
        ("equal", g.equal, 3, True),
        ("one", g.w, 1, True),
        ("all", g.w, 3, False),
    ):
        factor = peers(g.r, w * (g.w >= 0.02) if heavy else w)
        columns = [g.r, factor] + [lag(factor, j) for j in range(1, k)]
        data = np.stack(columns, axis=2)
        slopes = np.zeros((200, k + 1))
        for j in range(200):
            x = data[: HISTORY - 1, j, :]
            y = g.r[1:HISTORY, j]
            ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
            if ok.sum() < 200:
                continue
            z = x[ok] - x[ok].mean(axis=0)
            slopes[j] = np.linalg.solve(z.T @ z + 500 * np.eye(k + 1), z.T @ (y[ok] - y[ok].mean()))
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
                strength=bins(magnitude[None, :]),
            ),
        )
    g.add(20, "own", dict(own=g.r), dict(own=sign(g.r)))
    g.flush(20)


def beta(y: A, x: A) -> A:
    z = np.broadcast_to(x, y.shape)[:HISTORY]
    t = y[:HISTORY]
    ok = np.isfinite(z) & np.isfinite(t)
    count = ok.sum(axis=0)
    x0 = np.where(ok, z, 0.0)
    y0 = np.where(ok, t, 0.0)
    xx = x0 - x0.sum(axis=0) / np.maximum(count, 1)
    d = np.sum(np.where(ok, xx * xx, 0), axis=0)
    b = divide((xx * y0).sum(axis=0), d)
    return np.where((count >= 200) & np.isfinite(b), b, 1.0)[None, :]


def factors(g: Grid) -> None:
    for tag, w, shrink in (
        ("main", g.w, 0.5),
        ("equal", g.equal, 0.5),
        ("ols", g.w, 0.0),
        ("unit", g.w, 1.0),
        ("peer", g.w, 0.5),
    ):
        m = peers if tag == "peer" else mean
        b = shrink + (1 - shrink) * beta(g.r, m(g.r, w))
        pressure = shrink + (1 - shrink) * beta(g.u, m(g.u, w))
        dev = g.r60 - b * m(g.r60, w)
        diff = g.u - pressure * m(g.u, w)
        g.add(
            21,
            tag,
            dict(beta=b, return_residual=dev, pressure_residual=diff),
            dict(beta=state(b, 0.8, 1.2), residual=pair(sign(dev), sign(diff))),
        )
    g.flush(21)

    x = g.r[:HISTORY]
    mu = np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    z = np.nan_to_num(divide(g.r - mu, scale))
    _, axes = np.linalg.eigh(z[:HISTORY].T @ z[:HISTORY])
    axes = axes[:, ::-1]
    for tag, w, k, n in (
        ("main", g.w, 8, 3),
        ("equal", g.equal, 8, 3),
        ("four", g.w, 4, 3),
        ("twelve", g.w, 12, 3),
        ("pc1", g.w, 8, 1),
        ("pc6", g.w, 8, 6),
    ):
        model = KMeans(n_clusters=k, random_state=2026, n_init=5)
        cluster = model.fit_predict(axes[:, :8]).astype(float)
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
                regime=bins(s),
                factor=sign(residual),
            ),
        )
    g.flush(22)


def fit_proxy(x: A, y: A) -> A | None:
    if len(y) < 300:
        return None
    z = x - x.mean(axis=0)
    slope, _, rank_x, _ = np.linalg.lstsq(z, y - y.mean(), rcond=None)
    if rank_x != x.shape[1] or np.min(slope) < 0:
        return None
    return slope / slope.sum()


def dynamic(g: Grid, panel: pl.DataFrame) -> None:
    """Use whole historical days up to each inner cutoff and freeze at outer start."""
    times = panel.select(SNAPSHOT).gather_every(200)
    days = times["date_id"].to_numpy()
    seconds = times[TIME].to_numpy()
    x = panel["r"].to_numpy().reshape(-1, 200)
    y = panel["implied"].to_numpy().reshape(-1, 200).mean(axis=1)
    report = []
    designs = {name: np.full(SHAPE, np.nan) for name in ("main", "pooled")}
    for cut in range(g.start - TRAIN_DAYS, g.start + 1, 10):
        prior = (days >= g.start - TRAIN_DAYS) & (days < cut)
        begin = (cut - g.start + TRAIN_DAYS) * TICKS
        end = begin + (10 if cut < g.start else TEST_DAYS) * TICKS
        for name, early in (("main", True), ("main", False), ("pooled", None)):
            take = prior if early is None else prior & ((seconds < 300) == early)
            coeff = fit_proxy(x[take], y[take])
            if coeff is None:
                continue
            mask = np.arange(begin, end)
            if early is not None:
                mask = mask[((mask % TICKS) < 30) == early]
            designs[name][mask] = coeff
            if cut == g.start:
                test = (days >= cut) & (days < cut + TEST_DAYS)
                if early is not None:
                    test &= (seconds < 300) == early
                bases = x[test] @ g.w[0]
                pred = x[test] @ coeff
                report.append(
                    dict(
                        start=g.start,
                        fit=name,
                        phase=str(early),
                        train=int(take.sum()),
                        test=int(test.sum()),
                        max_change=float(np.max(np.abs(coeff - g.w))),
                        fixed=float(np.abs(y[test] - bases).mean()),
                        alternate=float(np.abs(y[test] - pred).mean()),
                        half=float(np.abs(y[test] - (pred + bases) / 2).mean()),
                    )
                )
    write_json(g.path / "proxy.json", report)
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
    g.flush(23)


def regimes(g: Grid) -> None:
    for tag, w, k in (
        ("main", g.w, 5),
        ("equal", g.equal, 5),
        ("three", g.w, 3),
        ("eight", g.w, 8),
        ("inputs", g.w, 5),
        ("products", g.w, 5),
    ):
        breadth = mean(positive(g.r), w)
        stress = mean(g.spread, w)
        rel = g.r - mean(g.r, w)
        features = np.column_stack([breadth, stress, sd(g.r, w), mean(g.u, w), sd(g.q, w)])
        train = features[:HISTORY]
        z = np.nan_to_num((features - np.nanmean(train, axis=0)) / np.nanstd(train, axis=0))
        model = KMeans(n_clusters=k, random_state=2026, n_init=5).fit(z[:HISTORY])
        distance = model.transform(z) ** 2
        scores = np.exp(-0.5 * (distance - distance.min(axis=1, keepdims=True)))
        prob = scores / scores.sum(axis=1, keepdims=True)
        code = 1.0 + prob.argmax(axis=1, keepdims=True)
        event = pair(pair(1.0 + (g.w >= 0.02), sign(g.u)), bins(g.spread))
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
            cats = dict(heavy=1.0 + (g.w >= 0.02), pressure=sign(g.u), spread=bins(g.spread))
        elif tag != "products":
            num.update({f"prob{j}": prob[:, j : j + 1] for j in range(k)})
            cats.update(regime=code, transition=pair(lag(code), code))
        g.add(24, tag, num, cats)
    g.flush(24)


def auxiliary(g: Grid) -> None:
    rows = oof(g.start)
    pos = positions(rows, g.start)

    def aligned(col: str) -> A:
        a = np.full(SHAPE, np.nan)
        a.flat[pos] = rows[col].to_numpy()
        return a

    raw, direct = aligned("raw"), aligned("direct")
    ev = Evaluation(g.start)
    scores = {}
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
        forecast = pred[HISTORY:].ravel()
        if not np.isfinite(forecast[ev.seconds <= 480]).all():
            raise ValueError("Missing paired forecast.")
        scores[tag] = ev.score(np.where(ev.seconds <= 480, forecast, ev.baseline))
    write_json(g.path / "aux.json", scores)
    g.flush(25)


def stress(g: Grid) -> None:
    r = g.r60[HISTORY:]
    r = r[np.isfinite(r).all(axis=1)]
    m = mean(r, g.w)
    result = []
    for group in (0.001, 0.02, 0.04):
        errors = []
        renorm = []
        for j in np.flatnonzero(g.w[0] == group):
            sub = g.w.copy()
            sub[0, j] = 0
            errors.append(np.abs(total(r * sub) - m))
            renorm.append(np.abs(mean(r, sub) - m))
        result.append(
            dict(
                start=g.start,
                weight=group,
                baskets=len(r),
                names=len(errors),
                fixed=float(np.mean(errors)),
                renormalized=float(np.mean(renorm)),
            )
        )
    write_json(g.path / "stress.json", result)


def main() -> None:
    with threadpool_limits(limits=1):
        panel = full_panel(observed_returns(read_raw()))
        for start in FOLDS:
            g = Grid(start)
            previous = json.loads((g.path / "recipes.json").read_text(encoding="utf8"))
            g.variants = {k: v for k, v in previous.items() if int(k[:2]) <= 19}
            stress(g)
            lead(g)
            factors(g)
            dynamic(g, panel)
            regimes(g)
            auxiliary(g)


if __name__ == "__main__":
    main()
