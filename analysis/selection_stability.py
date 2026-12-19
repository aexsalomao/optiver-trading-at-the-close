"""Reproducible subset turnover diagnostics from published, fold-specific evidence."""

from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from analysis.selection_data import ORIGINS


def jaccard(x: set[int], y: set[int]) -> float:
    return len(x & y) / max(len(x | y), 1)


def turnover(folder: Path) -> None:
    ranks = pl.read_csv(folder / "ranks.csv", infer_schema_length=None)
    selections = pl.read_csv(folder / "subsets.csv")
    days = pl.read_csv(folder / "daily.csv")
    out = []
    for name in selections["arm"].unique().sort():
        if not (name.startswith("path_top_") or name == "path_mrmr_mi"):
            continue
        sets = []
        values = []
        families = []
        for s in ORIGINS:
            ids = set(
                map(
                    int,
                    selections.filter(pl.col("start") == s, pl.col("arm") == name)["ids"]
                    .item()
                    .split(),
                )
            ) - {0, 1}
            sets.append(ids)
            tab = ranks.filter(pl.col("start") == s).sort("id")
            families.append(tab.filter(pl.col("id").is_in(list(ids)))["family"].n_unique())
            if name != "path_mrmr_mi":
                v = tab[name.removeprefix("path_top_")].fill_null(0).to_numpy()
                values.append(abs(v) if name.endswith(("spearman", "pearson")) else v)
        daily = days.filter(pl.col("arm") == name).sort("date")
        base = days.filter(pl.col("arm") == "path_wide").sort("date")
        d = ((base["loss"] - daily["loss"]) / daily["n"]).to_numpy()
        out.append(
            dict(
                arm=name,
                common=len(set.intersection(*sets)),
                union=len(set.union(*sets)),
                jaccard=np.mean([jaccard(a, b) for a, b in combinations(sets, 2)]),
                adjacent=np.mean([jaccard(a, b) for a, b in pairwise(sets)]),
                first_last=jaccard(sets[0], sets[-1]),
                families=np.mean(families),
                rho=np.mean([spearmanr(a, b).statistic for a, b in combinations(values, 2)])
                if values
                else None,
                worst_day=min(d),
                median_day=np.median(d),
                best_day=max(d),
            )
        )
    pl.DataFrame(out).write_csv(folder / "stability.csv")
    rows = []
    for s in ORIGINS:
        t = ranks.filter(pl.col("start") == s).sort("id")
        a = np.stack([t[f"month{i + 1}"].to_numpy() for i in range(4)])
        sets = [set(np.argsort(-abs(v), kind="stable")[:100].tolist()) for v in a]
        overlap = set.intersection(*sets)
        top = set(np.argsort(-abs(a.mean(0)), kind="stable")[:100].tolist())
        signs = np.sign(a[:, sorted(top)])
        rows.append(
            dict(
                start=s,
                common=len(overlap),
                consistent=int(np.all(signs == signs[0], axis=0).sum()),
                jaccard=np.mean([jaccard(x, y) for x, y in combinations(sets, 2)]),
                first_last=jaccard(sets[0], sets[-1]),
                rho=np.mean([spearmanr(abs(x), abs(y)).statistic for x, y in combinations(a, 2)]),
            )
        )
    pl.DataFrame(rows).write_csv(folder / "months.csv")
