"""Strictly nested subset searches on the causal, unfitted wide snapshot variables."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.optiver_catboost import STATIC
from analysis.outlier_inventory import LOCAL
from analysis.selection_data import FAMILY, NAMES, ORIGINS, Data


def prepare(x: np.ndarray, n: int) -> np.ndarray:
    scale = np.nanstd(x[:n], axis=0, dtype=float)
    loc = np.nanmean(x[:n], axis=0, dtype=float)
    return np.nan_to_num(((x - loc) / scale.clip(1e-6)).clip(-6, 6)).astype(np.float32)


def sufficient(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return x.T @ x / len(x) + np.eye(x.shape[1]) * 0.1, x.T @ y.clip(-12, 12) / len(x)


def solve(gram: np.ndarray, xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    beta = np.zeros(len(xy), np.float32)
    beta[mask] = np.linalg.solve(gram[np.ix_(mask, mask)], xy[mask])
    return beta


def search(groups: list[str], score: Callable, rfe: Callable) -> dict[str, tuple]:
    """Every decision, including stopping and any exchange, uses the inner scores only."""

    def step(current: tuple, add: bool) -> tuple:
        choices = [tuple(sorted(set(current) ^ {k})) for k in groups if (k in current) != add]
        return min(choices, key=score)

    def path(start: tuple, add: bool) -> list[tuple]:
        out = [start]
        for _ in range(len(groups)):
            out.append(step(out[-1], add))
        return out

    forward = path((), True)
    backward = path(tuple(groups), False)
    recursive = [tuple(groups)]
    while recursive[-1]:
        v = recursive[-1]
        recursive.append(tuple(k for k in v if k != rfe(v)))
    # Floating forward search with conditional removals and a fixed proposal limit.
    floating = [()]
    for _ in range(2 * len(groups)):
        v = floating[-1]
        if len(v) == len(groups):
            break
        v = step(v, True)
        if v in floating:
            break
        floating.append(v)
        while len(v) > 1:
            smaller = step(v, False)
            if smaller in floating or score(smaller) >= score(v):
                break
            floating.append(smaller)
            v = smaller
    rng = np.random.default_rng(2041)
    proposals = [
        tuple(k for k, u in zip(groups, rng.random(len(groups)), strict=True) if u < 0.55)
        for _ in range(128)
    ]
    return {
        name: min(options, key=score)
        for name, options in [
            ("forward", forward),
            ("backward", backward),
            ("recursive", recursive),
            ("floating", floating),
            ("random_search", proposals),
        ]
    }


def run(data: Data) -> None:
    dest = data.out / "wrappers.csv"
    if dest.exists():
        return
    start = perf_counter()
    names = [k for k in STATIC if k != "stock_id"]
    family = FAMILY[[NAMES.index(k) for k in names]]
    groups = sorted(set(family.tolist()) - {"clock"})
    raw = (
        pl.read_parquet(LOCAL / str(data.s) / "wide.parquet", columns=names)
        .to_numpy()
        .astype(np.float32)
    )
    np.testing.assert_array_equal(raw[:, names.index("seconds_in_bucket")], data.t * 10)
    tr = data.tr
    age = data.d[tr] - data.s + 120
    inner = []
    for end in (60, 80, 100):
        n = int((age < end).sum())
        rows = tr[age < end + 20]
        z = prepare(raw[rows], n)
        g, h = sufficient(z[:n], data.y[rows[:n]])
        # Equal center for the inner score, no future index weights.
        v = z[n:]
        _, first = np.unique(data.ids[rows[n:]] // 200, return_index=True)
        counts = np.diff(np.r_[first, len(v)])
        v -= np.repeat(np.add.reduceat(v, first, axis=0) / counts[:, None], counts, axis=0)
        inner.append((g, h, np.ascontiguousarray(v), data.y[rows[n:]]))

    def mask(keys: tuple) -> np.ndarray:
        return np.isin(family, ["clock", *keys])

    cache = {}

    def score(keys: tuple) -> float:
        if keys not in cache:
            keep = mask(keys)
            cache[keys] = [np.mean(abs(v @ solve(g, h, keep) - y)) for g, h, v, y in inner]
        return float(np.mean(cache[keys]))

    def rfe(keys: tuple) -> str:
        betas = np.stack([solve(g, h, mask(keys)) for g, h, _, _ in inner])
        return min(keys, key=lambda k: np.linalg.norm(betas[:, family == k]))

    selections = search(groups, score, rfe)
    selections["static"] = tuple(groups)
    for k in groups:
        selections["without_" + k] = tuple(x for x in groups if x != k)
    z = prepare(raw, data.n)
    gram, xy = sufficient(z[: data.n], data.y[: data.n])
    rows = []
    for name, keys in selections.items():
        keep = mask(keys)
        beta = solve(gram, xy, keep)
        data.save("wrap_" + name, z[data.n :] @ beta)
        rows.append(
            dict(
                start=data.s,
                method=name,
                fields=int(keep.sum()),
                groups="|".join(keys),
                inner=score(keys),
                first=cache[keys][0],
                second=cache[keys][1],
                third=cache[keys][2],
            )
        )
    pl.DataFrame(rows).write_csv(dest)
    print(data.s, "nested", len(cache), round(perf_counter() - start, 1), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for s in ORIGINS:
            run(Data(s))
