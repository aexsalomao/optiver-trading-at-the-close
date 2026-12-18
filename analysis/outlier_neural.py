"""Matched changes to the original five neural models and the independent TCN."""

import argparse
import gc
from time import sleep

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.index_grid import HISTORY, SHAPE, positions
from analysis.neural_models import MODELS
from analysis.neural_panels import CHANNELS
from analysis.outlier_inventory import LOCAL, STARTS, raw_z
from analysis.outlier_model import loss
from analysis.synthetic_index import DATA, KEYS
from analysis.tune_panels import FOLDS
from analysis.tune_train import SEEDS, StudyPanel, setup, tag, train

OUT = LOCAL / "neural"
CAPS = ("3", "4", "6", "8", "12", "open")


def restore(panel):
    d = LOCAL / str(panel.start)
    audit = pl.read_csv(d / "fields.csv")
    if audit["mismatch"].sum() != 0:
        raise ValueError("Rebuilt columns do not match cached panel")
    tail = pl.read_parquet(d / "extremes.parquet").filter(pl.col("col") < panel.nvalue)
    row, col, v = (tail[k].to_numpy() for k in ("row", "col", "value"))
    assert np.max(abs(v)) < 65504
    fit = row < panel.n
    panel.x[panel.tensor(row[fit].astype(np.int64)), panel.tensor(col[fit].astype(np.int64))] = (
        panel.tensor(v[fit].astype(np.float16))
    )
    panel.raw[row[~fit], col[~fit]] = v[~fit]
    frame = (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(panel.start - 120, panel.start + 29))
        .select(*KEYS, *CHANNELS)
        .collect()
    )
    raw = np.full((*SHAPE, len(CHANNELS)), np.nan, dtype=np.float32)
    raw.reshape(-1, len(CHANNELS))[positions(frame, panel.start)] = frame.select(
        CHANNELS
    ).to_numpy()
    z = raw_z(raw.reshape(-1, len(CHANNELS)), HISTORY * 200).reshape(raw.shape)
    ctx = panel.tensor(z.astype(np.float16)).float()
    torch.testing.assert_close(
        ctx.clamp(-6, 6), panel.state.ctx[:, :, : len(CHANNELS)], atol=1e-5, rtol=1e-5
    )
    panel.state.ctx[:, :, : len(CHANNELS)] = ctx


def change(panel, setting):
    if setting == "huber6":
        return
    if setting == "y20":
        panel.target.clamp_(-20, 20)
        return
    if setting in ("open", "asinh3") or int(setting) > 6:
        restore(panel)
    if setting == "asinh3":
        for chunk in panel.x.split(16384):
            chunk.copy_(3 * torch.asinh(chunk.float() / 3))
        a = panel.raw[panel.n :]
        for block in np.array_split(a, 24):
            block[:] = 3 * np.arcsinh(block.astype(np.float32) / 3)
        ctx = panel.state.ctx[:, :, : len(CHANNELS)]
        ctx.copy_(3 * torch.asinh(ctx / 3))
        return
    if setting != "open":
        cap = int(setting)
        panel.x.clamp_(-cap, cap)
        a = panel.raw[panel.n :]
        np.clip(a, -cap, cap, out=a)
        panel.state.ctx[:, :, : len(CHANNELS)].clamp_(-cap, cap)


def run(s, panel_name, setting, kinds, seeds):
    path = OUT / setting
    path.mkdir(exist_ok=True, parents=True)
    todo = [
        (m, k)
        for m in kinds
        for k in seeds
        if not (path / f"{tag(s, panel_name, m, 'A', k)}.json").exists()
    ]
    if not todo:
        return
    panel = StudyPanel(s, panel_name)
    change(panel, setting)
    print(s, panel_name, setting, todo, flush=True)
    for m, k in todo:
        objective = huber6 if setting == "huber6" else None
        train(panel, m, "A", k, 5, output=path, objective=objective)
    del panel
    gc.collect()
    torch.cuda.empty_cache()


def huber6(residual):
    return loss(residual, "huber", 6.0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["initial", "expand", "confirm"], default="initial")
    parser.add_argument("--settings", nargs="+")
    args = parser.parse_args()
    setup()
    if args.mode == "initial":
        for s in FOLDS:
            run(s, "full", "3", MODELS, SEEDS[:1])
            for a in ("3", "4", "y20"):
                run(s, "clean", a, ["tcn"], SEEDS[:1])
    elif args.mode == "expand":
        for s in FOLDS:
            while not (LOCAL / str(s) / "fields.csv").exists():
                sleep(10)
            for a in ("8", "12", "open", "asinh3", "huber6"):
                run(s, "clean", a, ["tcn"], SEEDS[:1])
    else:
        for s in STARTS:
            for a in args.settings or ["3"]:
                run(s, "clean", a, ["tcn"], SEEDS)
