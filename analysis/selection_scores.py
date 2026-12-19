"""Individual association screens. All maps fit only on historical observations."""

import numpy as np
import polars as pl
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from analysis.selection_data import NAMES, NOM, ORIGINS, Data

B = 16


def bins(x: np.ndarray, n: int, nominal: bool) -> np.ndarray:
    """Numeric deciles with a missing bin, or the 15 most common levels and a fallback."""
    if nominal:
        v, c = np.unique(x[:n], return_counts=True)
        lookup = np.full(int(x.max()) + 1, B - 1, np.uint8)
        chosen = v[np.argsort(-c, kind="stable")[: B - 1]]
        lookup[chosen.astype(int)] = np.arange(len(chosen))
        return lookup[x.astype(int)]
    train = x[:n][np.isfinite(x[:n])]
    if not len(train):
        return np.full(len(x), B - 1, np.uint8)
    edges = np.unique(np.quantile(train, np.arange(1, 10) / 10))
    # Isolate atoms at the extremes, including caps and zeros.
    edges = edges[edges < train.max()]
    if not len(edges) and train.min() != train.max():
        edges = np.array([train.min()])
    return np.where(np.isfinite(x), np.searchsorted(edges, x), B - 1).astype(np.uint8)


def associations(code: np.ndarray, q: np.ndarray, nominal: bool) -> tuple[float, float, float]:
    """Empirical discrete MI, normalized delta-kernel HSIC and binned distance correlation."""
    p = np.bincount(5 * code.astype(int) + q, minlength=B * 5).reshape(B, 5) / len(q)
    a, b = p.sum(1), p.sum(0)
    expected = np.outer(a, b)
    good = p > 0
    mi = (p[good] * np.log(p[good] / expected[good])).sum()

    def norm(m: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
        return float((m * m).sum() / max(1e-15, np.linalg.norm(left) * np.linalg.norm(right)))

    hsic = norm(p - expected, np.diag(a) - np.outer(a, a), np.diag(b) - np.outer(b, b))

    def dist(prob: np.ndarray, unordered: bool) -> np.ndarray:
        v = np.arange(len(prob))
        d = abs(v[:, None] - v).astype(float)
        if unordered:
            d = (d != 0).astype(float)
        if len(prob) == B and not unordered:
            d[-1, :-1] = d[:-1, -1] = 10.0
        row = d @ prob
        return d - row[None, :] - row[:, None] + row @ prob

    u, v = dist(a, nominal), dist(b, False)
    top = np.sum((u @ p @ v) * p)
    divisor = np.sqrt((a @ (u * u) @ a) * (b @ (v * v) @ b))
    return float(mi), hsic, float(np.sqrt(max(0, top / max(1e-15, divisor))))


def medians(code: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Train-only empirical medians on a 0.1 bp grid with sparse-level shrinkage."""
    ix = code.astype(int) * 801 + 400 + np.rint(10 * y).clip(-400, 400).astype(int)
    hist = np.bincount(ix, minlength=B * 801).reshape(B, -1)
    n = hist.sum(1)
    cum = hist.cumsum(1)
    loc = np.argmax(cum * 2 >= n[:, None], axis=1)
    spread = np.argmax(cum * 10 >= 9 * n[:, None], axis=1) - np.argmax(
        cum * 10 >= n[:, None], axis=1
    )
    return ((loc - 400) * 0.1 * n / (n + 250)).astype(np.float32), float(spread @ n / len(y) * 0.1)


def unit(x: np.ndarray) -> np.ndarray:
    z = x - x.mean()
    return z / max(np.linalg.norm(z), 1e-8)


def screen(data: Data) -> None:
    if (data.out / "scores.csv").exists():
        return
    tr = data.tr
    n = len(tr)
    rows = np.r_[tr, data.va]
    y = data.y[tr]
    q = np.searchsorted(np.quantile(y, [0.2, 0.4, 0.6, 0.8]), y)
    ry = unit(rankdata(y))
    zy = unit(y)
    yv = data.yval
    good = np.isfinite(yv)
    yy = np.nan_to_num(yv)
    states = np.lib.format.open_memmap(
        data.out / "states.npy", mode="w+", dtype="uint8", shape=(len(NAMES), len(rows))
    )
    result = []
    # Limit working set by splitting columns.
    x = data.get(rows).T.copy()
    for j, v in enumerate(x):
        if j % 300 == 0:
            print(data.s, "screen", j, flush=True)
        code = bins(v, n, NOM[j])
        states[j] = code
        z = code[:n]
        count = np.bincount(z, minlength=B)
        freq = count[count > 0] / n
        mi, hsic, dc = associations(z, q, NOM[j])
        mapping, spread = medians(z, y)
        gain = (abs(yy) - abs(yy - mapping[code[n:]])) * good
        p = v[:n]
        num = np.where(np.isfinite(p), p, 0).astype(float)
        rho = float(unit(rankdata(num)) @ ry) if not NOM[j] else None
        corr = float(unit(num) @ zy) if not NOM[j] else None
        mark = count >= 250
        separation = float(np.ptp(mapping[mark])) if mark.any() else 0.0
        result.append(
            dict(
                id=j,
                start=data.s,
                missing=float(np.isnan(p).mean()),
                occupied=len(freq),
                dominance=freq.max(),
                entropy=-freq @ np.log2(freq),
                std=float(num.std()) if not NOM[j] else None,
                pearson=corr,
                spearman=rho,
                mi=mi,
                hsic=hsic,
                dcor=dc,
                spread=spread,
                separation=separation,
                gain=gain.sum() / good.sum(),
                days=int((gain.reshape(30, -1).sum(1) > 0).sum()),
                train=(abs(y) - abs(y - mapping[z])).mean(),
            )
        )
    states.flush()
    pl.DataFrame(result, infer_schema_length=None).write_csv(data.out / "scores.csv")
    print(data.s, "scores complete", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        for s in ORIGINS:
            screen(Data(s))
