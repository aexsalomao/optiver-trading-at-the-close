"""Recheck allocation and matched-seed comparisons on individual forward rows."""

import numpy as np
import polars as pl

from analysis.selection_data import ORIGINS, PUBLIC, Data
from analysis.selection_report import JEPA, SEEDS, anchor, simultaneous, totals


def window(s: int, saved: pl.DataFrame) -> list[pl.DataFrame]:
    days = []
    data = Data(s)
    y = data.yval
    old = anchor(s)

    def get(panel: str, seed: int) -> np.ndarray:
        if panel == "wide" and seed == 2026:
            return np.load(JEPA / str(s) / "2026/101_tcn_long.npy").astype(float)
        return np.load(data.out / f"s8_{panel}_{seed}.npy").astype(float)

    base = get("wide", 2026)
    reference = abs(y - (0.9 * old + 0.1 * base))

    def add(label: str, trial: np.ndarray, control: np.ndarray) -> None:
        days.append(
            pl.DataFrame(
                dict(
                    arm=[label] * 30,
                    date=np.arange(s, s + 30),
                    n=totals(np.isfinite(y)).astype(int),
                    reference=totals(control),
                    blend=totals(trial),
                )
            )
        )

    for panel in ("wide", "tree", "plus"):
        for seed in (*SEEDS, 0):
            a = get(panel, seed) if seed else np.mean([get(panel, k) for k in SEEDS], axis=0)
            b = get("wide", seed) if seed else np.mean([get("wide", k) for k in SEEDS], axis=0)
            key = f"s8_{panel}_{seed or 'mean'}"
            if panel != "wide":
                add(key + "_matched", abs(a - y), abs(b - y))
            for w in (0.05, 0.10, 0.20):
                # Cross-check the saved mixture using the anchor plus an increment.
                error = abs(y - (old + w * (a - old)))
                row = saved.filter(pl.col("arm") == key, pl.col("start") == s, pl.col("share") == w)
                if row.height:
                    np.testing.assert_allclose(
                        np.nansum(error), row["loss"].item(), atol=1e-7, rtol=1e-12
                    )
                add(f"{key}_share{int(100 * w)}", error, reference)
    return days


def evaluate() -> None:
    saved = pl.read_csv(PUBLIC / "allocation.csv")
    days = [row for s in ORIGINS for row in window(s, saved)]
    t = pl.concat(days)
    stats = t.group_by("arm").agg(
        (pl.col("blend").sum() / pl.col("n").sum()).alias("mae"),
        (pl.col("reference").sum() / pl.col("n").sum()).alias("control"),
        (pl.col("reference") - pl.col("blend") > 1e-8).sum().alias("days"),
    )
    simultaneous(t).join(stats, on="arm").sort("arm", "block").write_csv(PUBLIC / "matched.csv")


if __name__ == "__main__":
    evaluate()
