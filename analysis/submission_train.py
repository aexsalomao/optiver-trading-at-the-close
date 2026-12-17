"""Fit production models and preserve a separate 30-day replay beyond the research folds."""

import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis import index_families as base
from analysis import index_learned as learned
from analysis import neural_extras, neural_panels, target_features
from analysis import synthetic_index as idx
from analysis.feature_eda_deepdive import load_data
from analysis.index_grid import Grid
from analysis.index_history import STORE
from analysis.index_screen import sample
from analysis.neural_data import category, matrix
from analysis.neural_extras import ROOT
from analysis.optiver_catboost import (
    WIDE,
    build_model,
    cat_pool,
    fold_path,
    prepare_fold,
    write_parquet,
)
from analysis.target_history import ROOT as TARGET

START = 450
BUNDLE = Path("artifacts/submission/bundle")
C = pl.col


def booster(name, train, valid, cols, iterations):
    file = BUNDLE / (name + ".cbm")
    cats = tuple(c for c in cols if category(c))
    reg = build_model("GPU", 6, iterations, 7, verbose=600)
    if not file.exists():
        reg.fit(cat_pool(train, cols, 6, training=True, categories=cats), use_best_model=False)
        reg.save_model(str(file))
    else:
        reg.load_model(str(file))
    pred = reg.predict(cat_pool(valid, cols, 6, training=False, categories=cats), thread_count=6)
    return pl.Series(name, pred)


def historical(start):
    end = start + 29
    raw = load_data(idx.RAW).filter(C("date_id").is_between(start - 120, end))
    returns = idx.observed_returns(raw.select(*idx.KEYS, "wap", "target"))
    panel = idx.full_panel(returns)
    fit = idx.fit_index(panel, start)
    write_parquet(idx.OUT / f"weights_{start}.parquet", fit.weights)
    archive = idx.DATA / "snapshots.parquet"
    file = fold_path(idx.OUT, start)
    if not file.exists():
        frame, _ = prepare_fold(archive, start, all_validation=True)
        visible = (
            pl.scan_parquet(archive)
            .filter(C("date_id").is_between(start - 120, end))
            .select(*idx.KEYS, "wap_return_60s", *idx.SIGNALS[1:])
            .collect()
        )
        features = idx.market_features(visible, fit.weights)
        write_parquet(
            file,
            frame.join(features, on=idx.KEYS, how="left", validate="1:1", maintain_order="left"),
        )
    oof = STORE / f"oof_{start}.parquet"
    if not oof.exists() or not all(
        (BUNDLE / f"{name}.cbm").exists() for name in ("baseline", "direct", "raw")
    ):
        frame = pl.read_parquet(file)
        tr, va = frame.filter(C("split") == "train"), frame.filter(C("split") == "validation")
        eligible = tr.join(returns, on=idx.KEYS, how="inner", validate="1:1", maintain_order="left")
        here = va.filter(C(idx.TIME) <= 480)
        wide = booster("baseline", tr, va, WIDE, 2400)
        direct = booster("direct", eligible, here, WIDE, 900)
        absolute = booster("raw", eligible.with_columns(C("r").alias("target")), here, WIDE, 900)
        write_parquet(
            oof,
            va.select(*idx.KEYS, "target")
            .with_columns(wide)
            .join(
                here.select(idx.KEYS).with_columns(absolute, direct),
                on=idx.KEYS,
                how="left",
                validate="1:1",
                maintain_order="left",
            ),
        )
    if not (TARGET / f"features_{start}.parquet").exists():
        target_features.build(start)
    if not (STORE / str(start) / "block_25.parquet").exists():
        g = Grid(start)
        if (g.path / "block_24.parquet").exists() and (g.path / "recipes.json").exists():
            g.variants = json.loads((g.path / "recipes.json").read_text())
        else:
            for fn in (
                base.foundations,
                base.prices,
                base.liquidity,
                base.agreement,
                base.dynamics,
                learned.lead,
                learned.factors,
            ):
                fn(g)
            learned.dynamic(g, panel)
            learned.regimes(g)
        learned.auxiliary(g)
        del g
    if not (ROOT / f"extras_{start}.parquet").exists():
        neural_extras.build(raw, start)


def main():
    BUNDLE.mkdir(parents=True, exist_ok=True)
    s = START
    historical(s)
    directory = ROOT / str(s)
    if not (directory / "ready.json").exists():
        neural_panels.prepare(s)
    if not (ROOT / f"tree_{s}.parquet").exists() or not (BUNDLE / "full.cbm").exists():
        x = matrix(s)
        data = sample(s)
        frame = x.hstack(data.select("target", "train_weight"))
        pred = booster("full", frame.head(250000), frame.slice(250000), tuple(x.columns), 2400)
        write_parquet(
            ROOT / f"tree_{s}.parquet",
            data.slice(250000).select(idx.KEYS).with_columns(pred.alias("prediction")),
        )
        del frame, x
    import torch  # ty: ignore[import-not-found]

    from analysis.neural_train import SEEDS, Panel, fit

    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(0.78)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    train = Panel(s)
    for seed in SEEDS:
        out = BUNDLE / f"tcn_{seed}.pt"
        if not out.exists() or not all(
            (directory / f"tcn_clean_{seed}.{ext}").exists() for ext in ("json", "parquet")
        ):
            fit(train, "tcn", "clean", seed, export=out)
    data = sample(s).slice(250000)

    def read(path):
        p = pl.read_parquet(path)
        assert p.select(idx.KEYS).equals(data.select(idx.KEYS))
        return p["prediction"].to_numpy().astype(float)

    neural = np.mean([read(directory / f"tcn_clean_{seed}.parquet") for seed in SEEDS], axis=0)
    tree = read(ROOT / f"tree_{s}.parquet")
    w = data["index_weight"].to_numpy().reshape(-1, 200)
    result = {}
    for k, p in dict(
        wide=data["baseline"].to_numpy(), tree=tree, tcn=neural, blend=0.75 * tree + 0.25 * neural
    ).items():
        z = p.reshape(-1, 200)
        result[k] = float(
            np.nanmean(abs(data["target"].to_numpy() - (z - (z * w).sum(1, keepdims=True)).ravel()))
        )
    print(result)
    (BUNDLE.parent / "forward.json").write_text(json.dumps(result))


if __name__ == "__main__":
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.filterwarnings("ignore", "All-NaN slice encountered")
        warnings.filterwarnings("ignore", "Mean of empty slice")
        main()
