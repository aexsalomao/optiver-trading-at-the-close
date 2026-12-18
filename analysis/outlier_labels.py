"""Training-only label transformations, influence controls and weighting."""

import numpy as np

from analysis.outlier_common import lookup

LOSSES = ("huber", "pseudo", "logcosh", "student")


def interventions(z):
    rows = z.tr
    y = z.y[rows]
    a = abs(y)
    m, sd, cut = lookup(z.g[rows], y, slice(None))
    r = (y - m) / sd
    w = z.w
    for c in (20, 30, 50, 100):
        yield f"y_abs{c}", y.clip(-c, c), w
    for p in (0.99, 0.995, 0.999, 0.9999):
        c = np.quantile(a, p)
        yield f"y_q{p}", y.clip(-c, c), w
    yield "y_group", y.clip(-cut, cut), w
    for c in (3, 5, 8, 12):
        yield f"y_mad{c}", m + sd * r.clip(-c, c), w
    for c in (3, 6):
        for g in (1, 2):
            yield f"w_down{c}_{g}", y, w / (1 + (abs(r) / c) ** g)
    for k in (1.5, 2.0):
        yield f"w_up{k}", y, w * np.where(a >= cut, k, 1)
    yield "w_inverse", y, w / np.maximum(sd, 1)
    yield "w_flat", y, np.ones_like(w)
    tail = a > np.quantile(a, 0.99)
    yield "drop_y", y, w * (~tail)
    days = z.d[rows]
    dayscores = np.bincount(days, weights=tail) / np.bincount(days).clip(1)
    worst = np.argsort(dayscores)[-3:]
    yield "drop_days", y, w * ~np.isin(days, worst)
    ix = days * 200 + z.i[rows]
    bad = np.bincount(ix, weights=tail)[ix] >= 6
    yield "drop_cluster", y, w * ~bad
    rng = np.random.default_rng(370 + z.s)
    yield "random_rows", y, w * ~rng.permutation(tail)
    yield "random_days", y, w * ~np.isin(days, rng.choice(np.unique(days), 3, replace=False))
    yield "random_cluster", y, w * ~rng.permutation(bad)
