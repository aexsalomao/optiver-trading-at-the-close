"""Prior-only stopping and configuration selection for the original five-model study."""

import gc
import json
from functools import cache, lru_cache

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.neural_models import MODELS
from analysis.optiver_catboost import write_json
from analysis.tune_models import PROFILES
from analysis.tune_panels import FOLDS, LATER, ROOT
from analysis.tune_train import SCORE, SEEDS, StudyPanel, checkpoints, setup, tag, train, wait_for

REFERENCE = ("A", 5)
CANDIDATES = [(code, e) for code, c in PROFILES.items() for e in checkpoints(c)]


@lru_cache(maxsize=5)
def labels(start):
    return (
        pl.read_parquet(ROOT / str(start) / "data.parquet", columns=["split", "target"])
        .filter(pl.col("split") == "validation")["target"]
        .to_numpy()
    )


def read(name):
    return json.loads((SCORE / f"{name}.json").read_text())


def prediction(start, kind, key, variant="full", seed=2026):
    code, epoch = key
    name = tag(start, variant, kind, code, seed)
    x = np.load(SCORE / f"{name}_{epoch}.npy")
    assert x.shape == (330000,) and np.isfinite(x).all()
    np.testing.assert_allclose(
        np.nanmean(abs(labels(start) - x)), read(name)["mae"][str(epoch)], atol=1e-7
    )
    return x


def blocks(y, p):
    """Keep all stocks and time points of five consecutive dates together."""
    return np.nansum(abs(y - p).reshape(6, -1), 1)


@cache
def loss(start, kind, key):
    return blocks(labels(start), prediction(start, kind, key))


def simplest(errors, counts, parameters):
    """Prefer a smaller model within one paired block standard error of the minimum."""
    if not errors:
        return REFERENCE
    means = {k: v.sum() / counts.sum() for k, v in errors.items()}
    best = min(means, key=lambda k: means[k])
    keep = []
    for k, v in errors.items():
        diff = (v - errors[best]) / counts
        se = diff.std(ddof=1) / np.sqrt(len(diff))
        if means[k] - means[best] <= se:
            keep.append(k)
    return min(keep, key=lambda k: (parameters[k], k[1], means[k], k[0]))


def choose(kind, prior, candidates=CANDIDATES):
    if not prior:
        return REFERENCE
    counts = np.concatenate([np.isfinite(labels(s)).reshape(6, -1).sum(1) for s in prior])
    params = {k: read(tag(prior[0], "full", kind, k[0], 2026))["parameters"] for k in candidates}
    errors = {k: np.concatenate([loss(s, kind, k) for s in prior]) for k in candidates}
    return simplest(errors, counts, params)


def lock():
    decisions = {
        kind: {
            str(start): choose(kind, tuple(s for s in FOLDS if s < start))
            for start in (*FOLDS, LATER)
        }
        for kind in MODELS
    }
    path = ROOT / "decisions.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(decisions))
    else:
        write_json(path, decisions)
    return decisions


def confirm(decisions):
    wait_for(LATER)
    for variant in ("full", "clean"):
        panel = StudyPanel(LATER, variant)
        for seed in SEEDS:
            for kind in MODELS:
                winner = tuple(decisions[kind][str(LATER)])
                for code, epoch in dict.fromkeys([REFERENCE, winner]):
                    # Reuse all reference checkpoints if an earlier A epoch also qualifies.
                    train(panel, kind, code, seed, None if code == "A" else epoch)
        del panel
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    setup()
    chosen = lock()
    print(chosen, flush=True)
    confirm(chosen)
