"""Challenge pooled deletion results on the prior-free panel and test consensus selectors."""

import numpy as np
import polars as pl
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from analysis.selection_data import CLEAN, FAMILY, IDS, NOM, ORIGINS, SOURCE, Data, fixed
from analysis.selection_paths import basis, weights


def alternatives(r: pl.DataFrame, shadow: np.ndarray) -> dict[str, list[int]]:
    active = CLEAN & r["unique_train"].to_numpy()
    options = IDS[active]

    def rank(key: str) -> np.ndarray:
        return rankdata(r[key].to_numpy()[options]) / len(options)

    methods = ["mi", "stable", "tree", "shap", "neural", "strong", "train"]
    score = np.stack([rank(k) for k in methods])

    def top(v: np.ndarray) -> np.ndarray:
        return options[np.argsort(-v, kind="stable")]

    priority = top(score.mean(0))
    sets = {
        "consensus": fixed(priority, 101),
        "median_rank": fixed(top(np.median(score, axis=0)), 101),
        "vote": fixed(top((score >= 0.90).sum(0) + 0.01 * score.mean(0)), 101),
        "consensus_plus": fixed([*range(101), *priority], 150),
        "consensus_numeric": fixed(priority[~NOM[priority]], 101),
        "consensus_balanced": fixed(
            [*[j for j in priority if NOM[j]][:25], *priority[~NOM[priority]]], 101
        ),
    }
    for key in ["bh", "adjusted", "p"]:
        sets["pass_" + key] = fixed(IDS[active & (r[key].to_numpy() <= 0.05)], 1384)
    for key, mask in [
        ("shadow", shadow >= 0.95),
        ("freq", r["frequency"].to_numpy() >= 0.8),
        ("complete", r["missing"].to_numpy() == 0),
        ("missing50", r["missing"].to_numpy() < 0.5),
        ("active", r["dominance"].to_numpy() < 0.995),
    ]:
        sets["pass_" + key] = fixed(IDS[active & mask], 1384)
    for key in np.unique(FAMILY[CLEAN]):
        sets["clean_drop_" + key] = fixed(IDS[CLEAN & (key != FAMILY)], 1384)
    for source in np.unique(SOURCE):
        sets["clean_no_" + source] = fixed(IDS[CLEAN & (source != SOURCE)], 1384)
    return sets


def check(data: Data) -> None:
    dest = data.out / "sensitivity.csv"
    if dest.exists():
        return
    r = pl.read_csv(data.out / "ranks.csv", infer_schema_length=None).sort("id")
    shadow = pl.read_csv(data.out / "shadow.csv").sort("id")["win"].to_numpy()
    sets = alternatives(r, shadow)
    y = data.y[data.tr]
    z, valid = basis(
        np.load(data.out / "states.npy", mmap_mode="r"), y, (data.d[data.tr] - data.s + 120) // 30
    )
    g = (z.T @ z / len(y)).astype(float)
    h = z.T @ y.clip(-12, 12) / len(y)
    w = np.stack([weights(g, h, ids) for ids in sets.values()], axis=1)
    pred = valid @ w
    rows = []
    for i, (key, ids) in enumerate(sets.items()):
        data.save("path_" + key, pred[:, i])
        rows.append(dict(start=data.s, arm="path_" + key, k=len(ids), ids=" ".join(map(str, ids))))
    pl.DataFrame(rows).write_csv(dest)
    print(data.s, len(rows), "sensitivity cases", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for s in ORIGINS:
            check(Data(s))
