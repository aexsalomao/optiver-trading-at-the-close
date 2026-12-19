"""Exact Optiver clock grids, cached fold-specific covariates and separate labels."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from torch import Tensor  # ty: ignore[import-not-found]

from analysis.index_grid import positions
from analysis.neural_panels import SIZE, normalize
from analysis.optiver_catboost import WIDE
from analysis.outlier_common import KEY, RAW, read
from analysis.tune_panels import FOLDS, LATER, ROOT

OUT = Path("artifacts/jepa")
PUBLIC = Path("docs/wiki/assets/jepa")
TICKS, STOCKS, TRAIN = 55, 200, 120
DAYS = 150
CLOCK = TICKS * STOCKS
RAW_FIELDS = RAW[2:]
assert tuple(WIDE[:13]) == RAW


def scatter(values: np.ndarray, ids: np.ndarray, days: int = DAYS) -> np.ndarray:
    """Unavailable slots stay zero. Carry observation availability separately."""
    if (
        len(ids) != len(values)
        or not np.all(np.diff(ids) > 0)
        or ids[0] < 0
        or ids[-1] >= days * CLOCK
    ):
        raise ValueError("Input must have unique increasing positions on the day grid")
    shape = (days, TICKS, STOCKS, *values.shape[1:])
    result = np.zeros(shape, dtype=values.dtype)
    result.reshape(days * CLOCK, *values.shape[1:])[ids] = values
    return result


def inputs(
    start: int, size: int, meta: dict, ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if size == 13:
        # Raw grid includes unlabelled rows. Fit only on observations strictly before the origin.
        frame = read(start - TRAIN, start + 29)
        loc = positions(frame, start)
        train = int((loc < TRAIN * CLOCK).sum())
        raw = frame.select(RAW_FIELDS).to_numpy().astype(np.float32)
        for j, k in enumerate(RAW_FIELDS):
            if k in SIZE:
                raw[:, j] = np.log1p(raw[:, j])
        z, missing = normalize(raw, train)
        x = np.column_stack([z, missing.astype(np.float16)])
    else:
        info = meta["parts"][{101: 0, 1384: 2}[size]]
        # Clock and stock ID enter separately. Preserve archived categorical codes as nominal.
        values = np.load(ROOT / str(start) / "x.npy", mmap_mode="r")[:, 1 : info["values"]]
        masks = [
            j - 1
            for part in meta["parts"][: 1 if size == 101 else 3]
            for j in part["masks"]
            if j > 0
        ]
        x = np.empty((len(values), values.shape[1] + len(masks)), dtype=np.float16)
        for a in range(0, len(values), 50000):
            sl = slice(a, a + 50000)
            v = values[sl]
            x[sl, : values.shape[1]] = np.nan_to_num(v)
            x[sl, values.shape[1] :] = np.isnan(v[:, masks])
        loc = ids
    present = scatter(np.ones(len(loc), dtype=bool), loc)
    codes = np.empty((*present.shape, 0), dtype=np.int16)
    if size == 1384:
        codes = scatter(np.load(ROOT / str(start) / "c.npy", mmap_mode="r"), ids)
        assert codes.shape[-1] + meta["parts"][-1]["values"] + 1 == size
    return scatter(x, loc), codes, present


class Panel:
    def __init__(
        self, start: int, size: int, device: str = "cuda", *, allow_later: bool = False
    ) -> None:
        if start not in FOLDS and not (allow_later and start == LATER and size == 101):
            raise ValueError("Expected one of the four development windows")
        folder = ROOT / str(start)
        meta = json.loads((folder / "ready.json").read_text())
        ref = pl.read_parquet(folder / "data.parquet")
        ids = np.load(folder / "ids.npy")
        np.testing.assert_array_equal(ids, positions(ref, start))
        np.testing.assert_array_equal(ids[meta["n"] :], np.arange(TRAIN * CLOCK, DAYS * CLOCK))
        x, c, ok = inputs(start, size, meta, ids)
        self.device = device
        self.size = size
        self.start = start
        self.width = x.shape[-1] + c.shape[-1]
        self.levels = meta["parts"][-1]["levels"] if size == 1384 else 0
        # Use host memory for the widest grid. Only transfer one consecutive day at a time.
        store = "cpu" if size == 1384 else device
        self.x = torch.from_numpy(x).to(store)
        self.c = torch.from_numpy(c).to(store)
        self.ok = torch.from_numpy(ok).to(device)
        self.y = torch.from_numpy(scatter(ref["target"].to_numpy().astype(np.float32), ids)).to(
            device
        )
        self.weights = torch.from_numpy(
            scatter(ref["train_weight"].to_numpy().astype(np.float32), ids)
        ).to(device)
        self.yval = ref["target"].tail(30 * CLOCK).to_numpy()
        self.mass = ref["index_weight"].tail(30 * CLOCK).to_numpy().reshape(-1, STOCKS)
        self.n = meta["n"]
        assert self.ok[TRAIN:].all() and torch.isfinite(self.weights[:TRAIN]).all()
        assert int((self.weights[:TRAIN] > 0).sum()) == self.n
        np.testing.assert_allclose(self.mass.sum(1), 1, atol=1e-8)
        edges = np.load(folder / "edges.npy")
        strength = np.abs(np.load(folder / "weights.npy"))
        adjacency = np.zeros((STOCKS, STOCKS), dtype=np.float32)
        np.put_along_axis(adjacency, edges, strength, axis=1)
        np.fill_diagonal(adjacency, 0)
        self.graph = torch.from_numpy(adjacency).to(device)
        self.clock = torch.arange(TICKS, device=device)
        self.stocks = torch.arange(STOCKS, device=device)

    def day(self, d: int) -> tuple[Tensor, Tensor, Tensor]:
        return self.x[d].to(self.device).float(), self.c[d].to(self.device).long(), self.ok[d]

    def economic(self) -> np.ndarray:
        f = read(self.start - TRAIN, self.start + 29)
        v = f.select("signed_auction_share", "book_pressure", "spread_bps", "wap").to_numpy()
        ids = positions(f.select(KEY), self.start)
        z = scatter(v.astype(np.float32), ids)
        z[~scatter(np.ones(len(v), bool), ids)] = np.nan
        return z
