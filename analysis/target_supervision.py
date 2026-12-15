"""Target-derived networks and strictly historical supervised transforms."""

from typing import TYPE_CHECKING

import lightgbm as lgb
import numpy as np
from scipy.spatial import cKDTree  # ty: ignore[missing-module-member]
from sklearn.cross_decomposition import PLSRegression
from sklearn.tree import DecisionTreeRegressor

from analysis.index_grid import HISTORY, A, divide

if TYPE_CHECKING:
    from analysis.target_features import Panel


def normalize(x: A) -> A:
    return np.nan_to_num(divide(x - np.nanmean(x, axis=0), np.nanstd(x, axis=0)))


def network(x: A, k: int) -> A:
    z = normalize(x)
    corr = z.T @ z / len(z)
    np.fill_diagonal(corr, 0)
    selected = np.argpartition(abs(corr), -k, axis=0)[-k:]
    result = np.zeros_like(corr)
    np.put_along_axis(result, selected, np.take_along_axis(corr, selected, axis=0), axis=0)
    np.fill_diagonal(result, 0)
    return result


def propagate(x: A, w: A) -> A:
    return divide(np.nan_to_num(x) @ w, np.isfinite(x).astype(float) @ abs(w))


def networks(a: "Panel", error: A) -> None:
    y = a.y[:HISTORY]
    train = a.r[:HISTORY]
    r = a.r[HISTORY:]
    u = a.u[HISTORY:]
    past = y - a.p[:HISTORY]
    for variant, x in (("main", y), ("alt", abs(y)), ("residual", past), ("returns", train)):
        w = network(x, 10)
        a.add(
            16,
            variant,
            ret=propagate(r, w),
            auction=propagate(u, w),
            queue=propagate(a.q[HISTORY:], w),
        )
    for variant, x in (("main", past), ("alt", y), ("returns", train)):
        w = network(x, 10)
        peer = propagate(error, w)
        a.add(
            19,
            variant,
            error=peer,
            dispersion=propagate(abs(error), abs(w)),
            agreement=peer * error,
            breadth=propagate(np.sign(error), w),
        )
    # Multivariate ridge with a coefficient constrained to zero for each own return.
    z = normalize(train)
    dest = np.nan_to_num(y - np.nanmean(y, axis=0))
    inv = np.linalg.inv(z.T @ z + 1000 * np.eye(200))
    b = inv @ z.T @ dest
    b -= inv * (np.diag(b) / np.diag(inv))[None, :]
    np.fill_diagonal(b, 0.0)
    now = np.nan_to_num(divide(r - np.nanmean(train, axis=0), np.nanstd(train, axis=0)))
    for v, k in (("main", 10), ("alt", 30), ("small", 3)):
        order = np.argpartition(abs(b), -k, axis=0)[-k:]
        edges = np.zeros_like(b)
        np.put_along_axis(edges, order, np.take_along_axis(b, order, axis=0), axis=0)
        a.add(
            17,
            v,
            move=now @ edges,
            auction=propagate(u, edges),
            centrality=np.sum(abs(edges), axis=0)[None, :],
        )
    z = normalize(y)
    _, vec = np.linalg.eigh(z.T @ z)
    for v, k in (("main", 3), ("alt", 8)):
        axes = vec[:, -k:]
        proj = axes @ axes.T
        common = now @ proj
        a.add(
            18,
            v,
            factor=common,
            residual=now - common,
            pressure=np.nan_to_num(u) @ proj,
            leverage=np.diag(proj)[None, :],
        )


def analogues(train: A, test: A, y: A) -> dict[int, A]:
    tree = cKDTree(train)
    result: dict[int, A] = {k: np.empty((len(test), 4)) for k in (8, 32)}
    for i in range(0, len(test), 20000):
        distance, ids = tree.query(test[i : i + 20000], k=32, workers=4)
        for k, out in result.items():
            z = y[ids[:, :k]]
            out[i : i + len(z)] = np.column_stack(
                [
                    np.median(z, axis=1),
                    np.mean(np.sign(z), axis=1),
                    np.mean(abs(z), axis=1),
                    distance[:, k - 1],
                ]
            )
    return result


def learned(a: "Panel") -> None:
    # Every transformation is fit once per 30-day forecast block on prior days.
    y = a.y[:HISTORY].ravel()
    rng = np.random.default_rng(2026 + a.start)
    sample = rng.choice(np.flatnonzero(np.isfinite(y)), 80000, replace=False)
    y = y[sample]
    p = a.p[:HISTORY].ravel()[sample]
    fields = [a.q, a.u, a.g, a.r, a.p, a.spread, a.depth, a.flow, a.clock]
    x = np.column_stack([np.broadcast_to(f, a.y.shape)[:HISTORY].ravel()[sample] for f in fields])
    live = np.column_stack([np.broadcast_to(f, a.y.shape)[HISTORY:].ravel() for f in fields])
    mu = np.nanmean(x, axis=0)
    scale = np.nanstd(x, axis=0)
    x = np.nan_to_num((x - mu) / scale).clip(-8, 8)
    live = np.nan_to_num((live - mu) / scale).clip(-8, 8)
    shape = a.y[HISTORY:].shape

    def aux(label: np.ndarray, objective: str, alpha: float = 0.5) -> A:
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
        return np.asarray(model.predict(live, num_threads=5)).reshape(shape)

    risk = aux(abs(y - p), "regression_l1")
    a.add(15, "main", risk=risk, scaled=divide(a.p[HISTORY:], risk))
    a.add(15, "alt", large=aux(abs(y - p) > 15, "binary"), wrong=aux(y * p < 0, "binary"))
    direction = aux(y > 0, "binary")
    size = aux(abs(y), "regression_l1")
    tail = aux(abs(y) > 20, "binary")
    a.add(
        20,
        "main",
        direction=direction,
        magnitude=size,
        tail=tail,
        combined=(2 * direction - 1) * size,
    )
    a.add(20, "alt", direction=direction)
    a.add(20, "size", magnitude=size, tail=tail)
    center = aux(y, "regression_l1")
    for v, q in (("main", 0.1), ("alt", 0.25)):
        lower = aux(y, "quantile", q)
        upper = aux(y, "quantile", 1 - q)
        a.add(
            21,
            v,
            median=center,
            width=upper - lower,
            skew=upper + lower - 2 * center,
            miss=center - a.p[HISTORY:],
        )
    for v, k in (("main", 2), ("alt", 5)):
        pls = PLSRegression(n_components=k, scale=False).fit(x, y)
        scores = pls.transform(live)
        a.add(22, v, **{f"component{i}": scores[:, i].reshape(shape) for i in range(k)})
    for v, k in (("main", 3), ("alt", 6)):
        model = DecisionTreeRegressor(max_depth=k, min_samples_leaf=700, random_state=2026)
        model.fit(x, np.sign(y))
        train = model.apply(x)
        test = model.apply(live)
        stats = np.zeros((model.tree_.node_count, 4))
        for code in np.unique(train):
            mask = train == code
            stats[code] = [
                np.median(y[mask]),
                np.mean(y[mask] > 0),
                np.mean(abs(y[mask])),
                np.median(y[mask] - p[mask]),
            ]
        a.add(
            23,
            v,
            **{
                name: stats[test, j].reshape(shape)
                for j, name in enumerate(("median", "up", "size", "bias"))
            },
        )
    matches = analogues(x[:, :4], live[:, :4], y)
    for v, n in (("main", 32), ("alt", 8)):
        a.add(
            24,
            v,
            **{
                name: matches[n][:, j].reshape(shape)
                for j, name in enumerate(("median", "direction", "magnitude", "distance"))
            },
        )
