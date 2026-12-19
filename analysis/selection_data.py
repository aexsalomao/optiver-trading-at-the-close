"""Shared immutable input manifest and exact date/stock keys for feature selection."""

import json
import re
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path("artifacts/neural-tuning")
WORK = Path("artifacts/selection")
PUBLIC = Path("docs/wiki/assets/selection")
ORIGINS = (330, 360, 390, 420)
KGRID = (13, 25, 35, 50, 75, 101, 150, 200, 300, 500, 750, 1000, 1252, 1384)
META = pl.read_csv("docs/wiki/assets/neural/inputs.csv")
NAMES = META["name"].to_list()
NOM = (META["kind"] == "nominal").to_numpy()
CLEAN = ~META["excluded_from_clean"].to_numpy()
SOURCE = META["source"].to_numpy()
ORDER = sorted(range(len(NAMES)), key=lambda j: 0 if j < 101 else 1 if CLEAN[j] else 2)
NUM = np.array([j for j in ORDER if not NOM[j]])
CAT = np.array([j for j in ORDER if NOM[j] and j != 0])
assert len(NUM) == 1032 and len(CAT) == 351 and NUM[0] == 1 and NAMES[0] == "stock_id"
LOCATION = np.zeros(len(NAMES), int)
LOCATION[NUM] = np.arange(len(NUM))
LOCATION[CAT] = np.arange(len(CAT))
IDS = np.arange(len(NAMES))


def family(j: int) -> str:
    """Assign one primary economic role per recipe. Secondary signals can overlap."""
    name = NAMES[j].lower()
    if META["uses_catboost"][j]:
        return "predictions"
    if SOURCE[j] == "history":
        return "history"
    if SOURCE[j] == "catalogue":
        k = int(name[:2])
        return (
            "identity",
            "market",
            "relative",
            "relative",
            "market",
            "momentum",
            "prices",
            "auction",
            "matching",
            "book",
            "liquidity",
            "response",
            "market",
            "market",
            "risk",
            "dynamics",
            "clock",
            "risk",
            "coverage",
            "dynamics",
            "relative",
            "market",
            "market",
            "response",
            "predictions",
        )[k - 1]
    if SOURCE[j] == "benchmark":
        return "identity" if name == "index_weight" else "relative"
    if j == 0 or "stock" in name or "typical" in name:
        return "identity"
    for key, pattern in [
        ("clock", "clock|seconds|minute|phase|forecast|publication"),
        ("relative", "relative|residual|conditional|historical|_z$|centered"),
        ("market", "batch|breadth|market|cluster|dispersion|concentr|rank"),
        ("response", "absorp|agree|oppose|flow|leaf|pressure_side"),
        ("risk", "noise|volatil|tail"),
        ("momentum", "return|wap_change|wap_step|moment"),
        ("liquidity", "depth|spread|bid_size|ask_size"),
        ("book", "bid_|ask_|quote|book|queue"),
        ("matching", "match|unpaired"),
        ("prices", "near|far|ref|gap|wap|price|cap_"),
        ("dynamics", "age|revision|lag|switch|step|change|trailing|delta|move"),
        ("auction", "imbalance|side|auction|share|notional|pressure"),
    ]:
        if re.search(pattern, name):
            return key
    return "dynamics"


FAMILY = np.array([family(int(j)) for j in IDS])


def standard(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / x.std(0).clip(1e-5)


def centered(p: np.ndarray, mass: np.ndarray) -> np.ndarray:
    a = p.reshape(-1, 200).astype(float)
    return (a - (a * mass).sum(1, keepdims=True)).ravel()


def fixed(rows: list[int] | np.ndarray, k: int) -> list[int]:
    return list(dict.fromkeys([0, 1, *map(int, rows)]))[:k]


class Data:
    def __init__(self, s: int) -> None:
        if s not in ORIGINS:
            raise ValueError(s)
        self.s = s
        self.root = ROOT / str(s)
        self.out = WORK / str(s)
        self.out.mkdir(parents=True, exist_ok=True)
        self.meta = json.loads((self.root / "ready.json").read_text())
        self.n = self.meta["n"]
        self.x = np.load(self.root / "x.npy", mmap_mode="r")
        self.c = np.load(self.root / "c.npy", mmap_mode="r")
        self.ids = np.load(self.root / "ids.npy")
        self.frame = pl.read_parquet(self.root / "data.parquet")
        self.y = self.frame["target"].to_numpy().astype(float)
        self.d = self.frame["date_id"].to_numpy().astype(int)
        self.t = self.frame["seconds_in_bucket"].to_numpy().astype(int) // 10
        self.stock = self.frame["stock_id"].to_numpy().astype(int)
        self.mass = self.frame["index_weight"].tail(330000).to_numpy().reshape(-1, 200)
        np.testing.assert_array_equal(
            self.ids, ((self.d - s + 120) * 55 + self.t) * 200 + self.stock
        )
        np.testing.assert_array_equal(self.ids[self.n :], np.arange(120 * 11000, 150 * 11000))
        assert np.all(np.diff(self.ids) > 0) and np.isfinite(self.y[: self.n]).all()
        assert np.all(self.d[: self.n] < s) and len(self.y) == len(self.x) == len(self.c)
        np.testing.assert_allclose(self.mass.sum(1), 1, atol=1e-8)
        self.tr = self.sample(4)
        self.va = np.arange(self.n, len(self.y))
        self.yval = self.y[self.n :]

    def sample(self, count: int) -> np.ndarray:
        # Same tick choices for all arms, stratified across the clock, varying by day.
        rng = np.random.default_rng(7125)
        chosen = np.zeros((120, 55), bool)
        for span in np.array_split(np.arange(55), count):
            chosen[np.arange(120), rng.choice(span, 120)] = True
        return np.flatnonzero(chosen[self.d[: self.n] - self.s + 120, self.t[: self.n]])

    def get(self, rows: np.ndarray, cols: np.ndarray = IDS) -> np.ndarray:
        cols = np.asarray(cols)
        v = np.empty((len(rows), len(cols)), np.float32)
        for sl in np.array_split(np.arange(len(rows)), max(1, len(rows) // 18000)):
            for which, arr in [(~NOM[cols], self.x), (NOM[cols] & (cols != 0), self.c)]:
                if which.any():
                    v[np.ix_(sl, which)] = arr[np.ix_(rows[sl], LOCATION[cols[which]])]
            if (cols == 0).any():
                v[np.ix_(sl, cols == 0)] = self.stock[rows[sl], None]
        return v

    def save(self, arm: str, p: np.ndarray) -> None:
        pred = centered(p, self.mass).astype(np.float32)
        assert pred.shape == (330000,) and np.isfinite(pred).all()
        np.save(self.out / f"{arm}.npy", pred)
