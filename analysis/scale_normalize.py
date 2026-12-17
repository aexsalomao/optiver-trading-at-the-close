"""Numerical transforms shared by the GPU fits and online CPU replay."""

import numpy as np

SIZES = {"bid_size", "ask_size", "signed_imbalance", "matched_size", "imbalance_size"}


def stabilize(a, indices):
    x = np.array(a, dtype=np.float32, copy=True)
    b = x[:, indices]
    x[:, indices] = np.sign(b) * np.log1p(np.abs(b))
    return x


def normalized(x, mean, std):
    z = np.where(np.isfinite(x), (x - mean) / std, 0.0)
    return z.clip(-6, 6).astype(np.float16)


def encoded(x, norm):
    x = stabilize(x, norm["size"])
    data = normalized(x, norm["mean"], norm["std"])
    return np.column_stack([data, ~np.isfinite(x[:, norm["mask"]])])


def context(x, norm):
    return np.column_stack(
        [
            normalized(x, norm["mean"][norm["channel"]], norm["std"][norm["channel"]]),
            ~np.isfinite(x),
            np.ones(len(x), dtype=np.float16),
        ]
    )
