"""Training-only hashes, code-equivalence, and fold manifests."""

import hashlib

import numpy as np
import polars as pl

from analysis.selection_data import CAT, CLEAN, FAMILY, IDS, META, NAMES, NOM, NUM, ORIGINS, Data


def hashes(data: Data) -> list[bytes]:
    """Canonicalize signed zero, NaNs and per-field offsets, before hashing."""
    out = [b"stock"] * len(IDS)
    for arr, idx in [(data.x, NUM), (data.c, CAT)]:
        hs = [hashlib.sha256() for _ in idx]
        offset = arr[0].copy() if NOM[idx[0]] else None
        for a in range(0, data.n, 16384):
            block = arr[a : min(data.n, a + 16384)].T.copy()
            if offset is None:
                b = block.view("uint16")
                mag = b & 32767
                b[mag == 0] = 0
                b[mag > 31744] = 32256
            else:
                block -= offset[:, None]
            for h, v in zip(hs, block, strict=True):
                h.update(v)
        for j, h in zip(idx, hs, strict=True):
            out[j] = bytes([int(NOM[j])]) + h.digest()
    return out


def inventory(data: Data) -> None:
    fp = hashes(data)
    seen = {}
    reps = np.zeros(len(fp), int)
    for j in sorted(range(len(fp)), key=lambda j: (not CLEAN[j], j)):
        reps[j] = seen.setdefault(fp[j], j)
    unique = reps == IDS
    frame = META.with_columns(
        id=IDS,
        family=FAMILY,
        representative=pl.Series([NAMES[j] for j in reps]),
        unique_train=unique,
    )
    frame.write_csv(data.out / "inventory.csv")
    print(data.s, "numeric", unique[NUM].sum(), "nominal", unique[NOM].sum(), flush=True)


if __name__ == "__main__":
    for s in ORIGINS:
        inventory(Data(s))
