"""Numerical projection controls, discrete mRMR and forward equivalence checks."""

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.selection_data import CLEAN, IDS, NAMES, NOM, NUM, ORIGINS, Data
from analysis.selection_paths import basis, weights


def mrmr(states: np.ndarray, train: int, ranks: pl.DataFrame, count: int = 99) -> list[int]:
    """Greedy relevance minus mean binned MI within a fixed relevance shortlist."""
    score = ranks["mi"].to_numpy()
    eligible = ranks["unique_train"].to_numpy() & CLEAN & (IDS > 1)
    items = IDS[eligible]
    candidates = items[np.argsort(-score[items], kind="stable")[:250]]
    index = np.random.default_rng(250).choice(train, min(8192, train), replace=False)
    b = states[np.ix_(candidates, index)].astype(np.int32)
    loc = np.arange(len(b))[:, None] * 256 + b * 16
    cumulative = np.zeros(len(b))
    merit = score[candidates].copy()
    selected = []
    for k in range(count):
        best = int(np.argmax(merit))
        selected.append(best)
        p = np.bincount((loc + b[best]).ravel(), minlength=256 * len(b)).reshape(-1, 16, 16) / len(
            index
        )
        independent = p.sum(1, keepdims=True) * p.sum(2, keepdims=True)
        redundancy = (p * np.log((p / independent.clip(1e-15)).clip(1e-15))).sum((1, 2))
        cumulative += redundancy
        merit = score[candidates] - cumulative / (k + 1)
        merit[selected] = -np.inf
    return [0, 1, *candidates[selected].tolist()]


def equivalents(data: Data, ranks: pl.DataFrame) -> None:
    out = []
    raw = data.get(data.va)
    first = data.get(np.array([0]))[0]
    for j, r in enumerate(ranks["representative"]):
        i = NAMES.index(r)
        if j == i:
            continue
        assert NOM[i] == NOM[j]
        if NOM[i]:
            different = raw[:, j] - first[j] != raw[:, i] - first[i]
        else:
            different = ~np.isclose(raw[:, j], raw[:, i], rtol=0, atol=0, equal_nan=True)
        out.append(
            dict(
                start=data.s,
                id=j,
                representative=i,
                nominal=bool(NOM[i]),
                changed=int(different.sum()),
            )
        )
    pl.DataFrame(out).write_csv(data.out / "equivalence.csv")


def pca(data: Data) -> None:
    a = np.nan_to_num(data.get(data.tr, NUM))
    mu = a.mean(0)
    scale = a.std(0).clip(1e-5)
    x = ((a - mu) / scale).clip(-6, 6)
    y = data.y[data.tr].clip(-12, 12)
    g = x.T @ x / len(y)
    h = x.T @ y / len(y)
    ev, u = np.linalg.eigh(g.astype(float))
    beta = []
    fields = (16, 32, 101, 250, 1032)
    for k in fields:
        v = u[:, -k:]
        beta.append(v @ ((v.T @ h) / (ev[-k:] + 0.5)))
    mat = np.stack(beta, axis=1).astype(np.float32)
    pred = np.empty((len(data.va), len(fields)))
    for start in range(0, len(data.va), 25000):
        sl = slice(start, start + 25000)
        z = np.nan_to_num(data.get(data.va[sl], NUM))
        pred[sl] = ((z - mu) / scale).clip(-6, 6) @ mat
    for k, p in zip(fields, pred.T, strict=True):
        data.save(f"path_numeric_pca{k}", p)


def extra(data: Data) -> None:
    ranks = pl.read_csv(data.out / "ranks.csv", infer_schema_length=None).sort("id")
    if not (data.out / "equivalence.csv").exists():
        equivalents(data, ranks)
    if not (data.out / "path_numeric_pca1032.npy").exists():
        pca(data)
    dest = data.out / "extension.csv"
    if dest.exists():
        return
    z = np.load(data.out / "states.npy", mmap_mode="r")
    priority = mrmr(z, len(data.tr), ranks)
    # Compare only the union of the selected columns. Each basis column is independent.
    rows = []
    for key, items in [("mrmr_mi", priority)]:
        y = data.y[data.tr]
        t, v = basis(z[items], y, (data.d[data.tr] - data.s + 120) // 30)
        coef = weights(t.T @ t / len(y), t.T @ y.clip(-12, 12) / len(y), list(range(len(items))))
        data.save("path_" + key, v @ coef)
        rows.append(
            dict(start=data.s, arm="path_" + key, k=len(items), ids=" ".join(map(str, items)))
        )
    pl.DataFrame(rows).write_csv(dest)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        for s in ORIGINS:
            extra(Data(s))
            print(s, "extensions complete", flush=True)
