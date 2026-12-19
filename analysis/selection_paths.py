"""Cheap additive readout for paired selection paths and economic family ablations."""

import json
import re
import time

import numpy as np
import polars as pl
from scipy.linalg import solve
from threadpoolctl import threadpool_limits

from analysis.selection_data import (
    CLEAN,
    FAMILY,
    IDS,
    KGRID,
    NAMES,
    NOM,
    ORIGINS,
    SOURCE,
    Data,
    fixed,
)
from analysis.selection_scores import B


def basis(states: np.ndarray, y: np.ndarray, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit within the training period only. No forward outcome enters the lookup."""
    n = len(y)
    z = np.empty(states.shape, np.float32)
    target = y.clip(-12, 12)
    for j, code in enumerate(states):
        key = code[:n] + days.astype(np.int32) * B
        sums = np.bincount(key, weights=target, minlength=B * 4).reshape(4, B)
        counts = np.bincount(key, minlength=B * 4).reshape(4, B)
        total = sums.sum(0)
        support = counts.sum(0)
        maps = (total - sums) / (support - counts + 500)
        z[j, :n] = maps.ravel()[key]
        z[j, n:] = (total / (support + 500))[code[n:]]
    train = z[:, :n]
    mean = train.mean(1)
    scale = train.std(1).clip(0.05)
    z -= mean[:, None]
    z /= scale[:, None]
    np.clip(z, -6, 6, out=z)
    return z[:, :n].T, z[:, n:].T


def weights(g: np.ndarray, h: np.ndarray, items: list[int], lam: float = 0.5) -> np.ndarray:
    out = np.zeros(len(h), np.float32)
    out[items] = solve(g[np.ix_(items, items)] + lam * np.eye(len(items)), h[items], assume_a="pos")
    return out


def layouts(r: pl.DataFrame, rho: np.ndarray) -> dict[str, list[int]]:
    masks = r["unique_train"].to_numpy()
    clean = IDS[masks & CLEAN]
    priority = IDS[np.argsort(-r["tree"].to_numpy(), kind="stable")]
    sets = {
        "full": IDS.tolist(),
        "wide": list(range(101)),
        "compact": list(range(35)),
        "raw": list(range(13)),
        "clean": IDS[CLEAN].tolist(),
        "unique": IDS[masks].tolist(),
        "unique_clean": clean.tolist(),
        "numeric": fixed(IDS[~NOM], 1384),
        "nominal": fixed(IDS[NOM], 1384),
        "no_history": IDS[SOURCE != "history"].tolist(),
    }
    for limit in (0.995, 0.95, 0.80):
        selected = [0, 1]
        for j in priority:
            if masks[j] and j >= 2 and rho[j, selected].max() < limit:
                selected.append(int(j))
        sets[f"rho{limit}"] = selected
    sets["active"] = fixed(IDS[masks & (r["dominance"].to_numpy() < 0.995)], 1384)
    sets["clusters"] = fixed(
        r.sort("tree", descending=True).unique("cluster", maintain_order=True)["id"].to_list(), 1384
    )
    for key in (
        "pearson",
        "spearman",
        "mi",
        "dcor",
        "hsic",
        "train",
        "separation",
        "tree",
        "loss_change",
        "shap",
        "neural",
        "gradient",
        "gate",
        "elastic",
        "strong",
        "stable",
        "mrmr",
        "residual",
        "robust",
        "uncapped",
        "frequency",
        "conditional_score",
    ):
        v = r[key].fill_null(0).to_numpy()
        if key in ("pearson", "spearman"):
            v = abs(v)
        rank = clean[np.argsort(-v[clean], kind="stable")]
        sets["top_" + key] = fixed(rank, 101)
    for key in ["tree", "shap", "mi", "stable"]:
        v = r[key].to_numpy()
        for k in KGRID:
            sets[f"size_{key}_{k}"] = fixed(IDS[np.argsort(-v, kind="stable")], k)
    for i in range(5):
        order = np.random.default_rng(2026 + i).permutation(IDS)
        for k in KGRID:
            sets[f"size_random{i}_{k}"] = fixed(order, k)
        sets[f"clean_random{i}"] = fixed(order[CLEAN[order] & masks[order]], 101)
    for group in np.unique(FAMILY):
        sets["expert_" + group] = fixed(IDS[group == FAMILY], 1384)
        sets["drop_" + group] = fixed(IDS[group != FAMILY], 1384)
    for source in np.unique(SOURCE):
        sets["without_" + source] = fixed(IDS[source != SOURCE], 1384)
    sets["derived"] = fixed(IDS[13:], 1384)
    sets["market_only"] = fixed(IDS[np.isin(FAMILY, ["relative", "market"])], 1384)
    for k, p in [
        ("short", r"(?:_10s|_20s|_30s|_t10_|_t20_|_t30_)"),
        ("long", r"(?:_60s|_120s|_180s|_t60_|_t120_|_t180_)"),
    ]:
        extra = [j for j, x in enumerate(NAMES) if re.search(p, x)]
        sets["lag_" + k] = fixed([*range(13), *extra], 1384)
    for tag, fams in {
        "order": ["liquidity", "book"],
        "imbalance": ["auction", "matching", "prices"],
        "temporal": ["dynamics", "momentum"],
        "risk": ["risk", "coverage"],
    }.items():
        sets["special_" + tag] = fixed(IDS[np.isin(FAMILY, fams)], 1384)
    return sets


def study(data: Data) -> None:
    if (data.out / "sets.json").exists():
        return
    while not (data.out / "ranks.csv").exists():
        time.sleep(6)
    tic = time.perf_counter()
    r = pl.read_csv(data.out / "ranks.csv", infer_schema_length=None).sort("id")
    states = np.load(data.out / "states.npy", mmap_mode="r")
    y = data.y[data.tr]
    age = data.d[data.tr] - data.s + 120
    assert int(age.min()) == 0 and int(age.max()) == 119
    z, valid = basis(states, y, age // 30)
    print(data.s, "basis", z.shape, flush=True)

    def moments(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (a.T @ a / len(a)).astype(float), a.T @ b.clip(-12, 12) / len(b)

    g, h = moments(z, y)
    precision = solve(g + 0.5 * np.eye(len(h)), np.eye(len(h)), assume_a="pos")
    joint = precision @ h
    conditional = joint**2 / precision.diagonal()
    r = r.with_columns(conditional_score=conditional)
    sets = layouts(r, np.load(data.out / "correlation.npy"))
    coeffs = {name: weights(g, h, ids) for name, ids in sets.items()}
    for duration in (30, 60):
        ix = age >= 120 - duration
        gg, hh = moments(z[ix], y[ix])
        for name in ("wide", "full", "clean", "raw", "unique"):
            coeffs[f"readout{duration}_" + name] = weights(gg, hh, sets[name])
    for reg in (0.05, 5.0):
        for k in ("wide", "full", "unique", "clean"):
            coeffs[f"lambda{reg}_" + k] = weights(g, h, sets[k], reg)
    ev, vec = np.linalg.eigh(g)
    for k in (16, 32, 101, 250):
        v = vec[:, -k:]
        coeffs[f"pca{k}"] = v @ ((v.T @ h) / (ev[-k:] + 0.5))
    q = []
    v = h.copy()
    for j in range(32):
        for w in q:
            v -= w * (w @ v)
        v = v / np.linalg.norm(v)
        q.append(v)
        if j in (0, 3, 7, 15, 31):
            a = np.stack(q, axis=1)
            coeffs[f"krylov{j + 1}"] = a @ np.linalg.solve(
                a.T @ g @ a + 0.5 * np.eye(j + 1), a.T @ h
            )
        v = g @ v
    np.save(data.out / "conditional.npy", conditional)
    # Grouped drop-one refits and pure specialists are trained independently.
    keys = list(coeffs)
    mat = np.stack(list(coeffs.values()), axis=1).astype(np.float32)
    print(data.s, "predicting", mat.shape, flush=True)
    for k in range(0, len(keys), 64):
        pred = valid @ mat[:, k : k + 64]
        for i, name in enumerate(keys[k : k + 64]):
            data.save("path_" + name, pred[:, i])
    (data.out / "sets.json").write_text(json.dumps(sets))
    print(data.s, "complete", round(time.perf_counter() - tic, 1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        for s in ORIGINS:
            study(Data(s))
