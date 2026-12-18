"""Calibrate a maximum over heterogeneous, sometimes zero-inflated deviations."""

import numpy as np
import polars as pl

from analysis.outlier_common import XCOLS

LEVELS = np.array([0, 0.5, 0.9, 0.99, 0.995, 0.999, 0.9995, 0.9999, 0.99999])


def calibrate(values, n):
    a = abs(values)
    b = a[:n]
    q = np.quantile(b[np.isfinite(b)], LEVELS)
    knots, idx = np.unique(q, return_index=True)
    # Conservative treatment of repeated quantiles. Missingness has its own model indicator.
    return np.interp(np.nan_to_num(a), knots, -np.log10(1 - LEVELS[idx])).astype(np.float32)


def balanced(sig, n):
    a = np.column_stack([sig[f"local_{j}"].to_numpy() for j in range(len(XCOLS))])
    b = np.column_stack([calibrate(x, n) for x in a.T])
    raw = np.nan_to_num(abs(a))
    summary = []
    for name, vals in (("raw", raw), ("balanced", b)):
        score = vals.max(1)
        flag = score[n:] > np.quantile(score[:n], 0.99)
        counts = np.bincount(vals[n:][flag].argmax(1), minlength=len(XCOLS))
        summary.extend(
            dict(rule=name, field=k, rows=count) for k, count in zip(XCOLS, counts, strict=True)
        )
    out = pl.DataFrame(dict(balanced=b.max(1), breadth=(b >= 2).sum(1), severity=b.sum(1)))
    return sig.hstack(out), pl.DataFrame(summary)
