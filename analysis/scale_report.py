"""Check all row counts and saved forecasts before publishing aggregate scaling metrics."""

import argparse
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

from analysis.optiver_catboost import write_json
from analysis.scale_data import FINAL, FOLDS, ROOT, basket, positions
from analysis.scale_train import FAST_STEPS, MODELS, TREE_STEPS, Panel
from analysis.submission_package import SCALE_FILES

REMOTE = ROOT / "remote"
PUBLIC = Path("docs/wiki/assets/scaling")
EPOCHS = (1, 2, 3, 5, 8, 12, 16)
SEEDS = (2026, 2027, 2028)
CURVES = {"tree7": TREE_STEPS, "fast7": FAST_STEPS, "tcn": EPOCHS}
ARMS_IN_ORDER = ("control", "250k", "500k", "1m", "2m", "60d", "120d", "240d", "all")


def unpack(path):
    REMOTE.mkdir(exist_ok=True)
    with ZipFile(path) as z:
        for key in z.namelist():
            p = Path(key)
            if p.parent not in (Path("."), Path("bundle")) or p.suffix not in (
                ".json",
                ".pt",
                ".npy",
                ".npz",
                ".cbm",
            ):
                raise ValueError("Unexpected run archive member")
            z.extract(key, REMOTE)
    assert (REMOTE / "columns.json").read_text() == (ROOT / "columns.json").read_text()


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_text())


def previous(panel, start):
    path = Path("artifacts/neural")
    files = [path / f"tree_{start}.parquet"] + [
        path / str(start) / f"tcn_clean_{s}.parquet" for s in SEEDS
    ]
    preds = []
    for file in files:
        df = pl.read_parquet(file)
        ids = panel.ids[(panel.day >= start) & (panel.day < start + 30)]
        np.testing.assert_array_equal(positions(df), ids)
        preds.append(df["prediction"].to_numpy().astype(float))
    raw = (0.75 * preds[0] + 0.25 * np.mean(preds[1:], axis=0)).reshape(-1, 200)
    return (raw - (raw @ basket(start))[:, None]).ravel()


def combined(label, start, arm, step, actual, n, one=False):
    folder = ROOT if label == "fast7" else REMOTE
    models = [label] if label != "tcn" else [f"tcn{s}" for s in (SEEDS[:1] if one else SEEDS)]
    vectors = []
    for model in models:
        name = f"{model}_{start}_{arm}"
        meta = read(folder, name)
        assert meta["n"] == n
        pred = np.load(folder / f"{name}_{step}.npy")
        assert pred.shape == actual.shape and np.isfinite(pred).all()
        np.testing.assert_allclose(
            np.nanmean(abs(actual - pred)), meta["loss"][str(step)], rtol=1e-6
        )
        vectors.append(pred)
    return np.mean(vectors, axis=0, dtype=np.float64)


def select(scores, keys, until=4):
    return min(keys, key=lambda k: float(scores[k][:until].sum()))


def daily_loss(y, pred):
    return np.nansum(np.abs(y - pred).reshape(30, 11000), axis=1)


def comparison(ref, test, count):
    # Resample five-day blocks within each 30-day evaluation period.
    draw = np.random.default_rng(2026).integers(0, 30, (4000, 4, 6))
    idx = ((draw[:, :, :, None] + np.arange(5)) % 30).reshape(4000, 4, 30)
    f = np.arange(4)[None, :, None]
    gain = ref - test
    samples = gain[f, idx].sum((1, 2)) / count[f, idx].sum((1, 2))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(
        gain=float(gain.sum() / count.sum()),
        lower=float(lo),
        upper=float(hi),
        days=int((gain > 0).sum()),
        windows=int((gain.sum(1) > 0).sum()),
    )


def assemble():
    p = Panel()
    y = np.array([p.y[(p.day >= s) & (p.day < s + 30)] for s in FOLDS])
    counts = np.isfinite(y).reshape(4, 30, 11000).sum(2)
    assert counts.sum() == 1319944
    scores = {}
    sizes = {}

    def add(key, i, vec):
        scores.setdefault(key, np.zeros((4, 30)))[i] = daily_loss(y[i], vec)

    for i, start in enumerate(FOLDS):
        add("original", i, previous(p, start))
        for arm in ARMS_IN_ORDER:
            n = len(p.split(start, arm)[0])
            sizes.setdefault(arm, []).append(n)
            tree = combined("tree7", start, arm, 2400, y[i], n)
            net = combined("tcn", start, arm, 5, y[i], n, one=True)
            for label, pr in [("tree", tree), ("tcn", net), ("blend", 0.75 * tree + 0.25 * net)]:
                add(f"size/{arm}/{label}", i, pr)
        for label, steps in CURVES.items():
            for step in steps:
                add(
                    f"{label}/{step}", i, combined(label, start, "all", step, y[i], sizes["all"][i])
                )
    trees = [f"{name}/{k}" for name in ("tree7", "fast7") for k in CURVES[name]]
    nets = [f"tcn/{k}" for k in EPOCHS]
    tree, net = select(scores, trees), select(scores, nets)
    earlier = []
    for i, start in enumerate(FOLDS):
        n = sizes["all"][i]

        def get(key, n=n, start=start, i=i):
            label, k = key.split("/")
            return combined(label, start, "all", int(k), y[i], n)

        a, b = get(tree), get(net)
        for pct in (0, 10, 25, 40, 50, 60, 75, 90, 100):
            add(f"share/{pct}", i, a + (b - a) * (pct / 100))
        t = select(scores, trees, i) if i else "tree7/2400"
        v = select(scores, nets, i) if i else "tcn/5"
        earlier.append([t, v])
        add("past", i, 0.75 * get(t) + 0.25 * get(v))

    def row(name, loss):
        return dict(
            configuration=name,
            **{f"d{s}": float(loss[i].sum() / counts[i].sum()) for i, s in enumerate(FOLDS)},
            pooled=float(loss.sum() / counts.sum()),
        )

    table = pl.DataFrame([row(k, loss) for k, loss in scores.items()])
    assert round(scores["original"].sum() / counts.sum(), 6) == 6.110462
    tests = {}
    for a, b in [
        ("original", "share/25"),
        ("size/control/blend", "size/120d/blend"),
        ("size/250k/blend", "size/all/blend"),
        ("share/0", "share/25"),
        ("original", "past"),
        ("size/all/blend", "share/25"),
    ]:
        tests[f"{a} vs {b}"] = comparison(scores[a], scores[b], counts)
    summary = dict(
        tree=tree,
        network=net,
        sizes=sizes,
        labels=counts.sum(1).tolist(),
        earlier=earlier,
        tests=tests,
    )
    # Confirm that the selected models were actually refitted on every finite label.
    for label in (tree, net):
        model, k = label.split("/")
        folder = ROOT if model == "fast7" else REMOTE
        assert read(folder, f"choice_{model}")["best"] == int(k)
        names = [model] if model != "tcn" else [f"tcn{s}" for s in SEEDS]
        for name in names:
            fit = read(folder, f"{name}_{FINAL}_all")
            assert fit["steps"] == int(k) and fit["n"] == 5237892
    MODELS.mkdir(exist_ok=True)
    for name in SCALE_FILES:
        path = REMOTE / "bundle" / name
        if name == "scaled.cbm" and tree.startswith("fast"):
            path = ROOT / "fast7.cbm"
        shutil.copyfile(path, MODELS / name)
    PUBLIC.mkdir(exist_ok=True, parents=True)
    table.write_csv(PUBLIC / "scores.csv", float_precision=9)
    write_json(PUBLIC / "study.json", summary)
    print("selected", tree, net, earlier)
    print(table.filter(pl.col("configuration").is_in(["share/25", "original", "past"])).to_dicts())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.archive:
        unpack(args.archive)
    assemble()
