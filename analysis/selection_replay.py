"""Recover the original train-only normalization and state partitions for one extra day."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_screen import sample
from analysis.neural_data import matrix
from analysis.neural_panels import SIZE
from analysis.selection_data import CAT, CLEAN, NAMES, NUM, WORK
from analysis.submission_export import stats
from analysis.tune_panels import LATER, ROOT, build_blocks

FOLDER = WORK / "forward"
ARCHIVE = ROOT / str(LATER)
NUMERIC = [NAMES[i] for i in NUM if CLEAN[i]]
CATEGORIES = [NAMES[i] for i in CAT if CLEAN[i]]
SCALE = FOLDER / "history.npz"


def values(frame: pl.DataFrame, names: list[str]) -> np.ndarray:
    x = frame.select(names).to_numpy().astype(np.float32)
    for j, name in enumerate(names):
        if name in SIZE:
            x[:, j] = np.sign(x[:, j]) * np.log1p(abs(x[:, j]))
    return x


def prepare() -> None:
    FOLDER.mkdir(exist_ok=True, parents=True)
    if SCALE.exists():
        return
    n = json.loads((ARCHIVE / "ready.json").read_text())["n"]
    with tempfile.TemporaryDirectory(dir=FOLDER) as tmp:
        work = Path(tmp)
        build_blocks(LATER, work)
        assert sample(LATER, folder=work).equals(pl.read_parquet(ARCHIVE / "data.parquet"))
        frame = matrix(LATER, workspace=work).head(n)
        print("Training rows", frame.height, flush=True)
        levels = {}
        offset = 1
        for k in CATEGORIES:
            codes = np.unique(frame[k].fill_null(-1).to_numpy())
            levels[k] = codes
            offset += len(codes)
        assert offset == json.loads((ARCHIVE / "ready.json").read_text())["parts"][1]["levels"]
        mu, scale = [], []
        for keys in [NUMERIC[:100], NUMERIC[100:]]:
            for i in range(0, len(keys), 16):
                mean, sd, _ = stats(values(frame, keys[i : i + 16]))
                mu.extend(mean)
                scale.extend(sd)
        np.savez(SCALE, allow_pickle=False, mean=mu, scale=scale, **levels)
        print("Fitted historical transforms", len(mu), len(levels), flush=True)


def stream() -> None:
    """Replay 479 and 480 with only earlier dates' released labels."""
    from analysis.submission_predict import NAMES as RAW_INPUTS
    from analysis.submission_predict import Predictor
    from analysis.submission_train import BUNDLE
    from analysis.synthetic_index import RAW

    FOLDER.mkdir(parents=True, exist_ok=True)
    raw = (
        pl.scan_csv(RAW, schema_overrides={"near_price": pl.Float64, "far_price": pl.Float64})
        .filter(pl.col("date_id").is_between(479, 480))
        .select(RAW_INPUTS)
        .sort("date_id", "seconds_in_bucket", "stock_id")
        .collect()
    )
    assert raw.height == 22000 and "target" not in raw.columns
    model = Predictor(BUNDLE, RAW)
    assert model.targets.params["start"] == LATER
    assert max(model.targets.days) == 479
    # The export includes released history through 479. Only expose a day after it ends.
    released = model.targets.days.pop(479)
    ticks = []
    for t, batch in enumerate(raw.iter_slices(200)):
        if t == 55:
            model.targets.days[479] = released
        day = batch["date_id"][0]
        assert max(model.targets.days) < day
        np.testing.assert_array_equal(batch["stock_id"].to_numpy(), np.arange(200))
        model(batch.to_dict(as_series=False), {})
        fields = pl.DataFrame({k: np.asarray(model.fields[k]) for k in NAMES})
        ticks.append(
            fields.with_columns(date_id=pl.lit(day, dtype=pl.Int64), tree=pl.Series(model.tree))
        )
        if t % 11 == 0:
            print(day, "tick", t, flush=True)
    df = pl.concat(ticks, how="vertical_relaxed")
    ref = pl.read_parquet(ARCHIVE.parent.parent / "neural/tree_450.parquet").tail(11000)
    np.testing.assert_allclose(df["tree"][:11000], ref["prediction"], rtol=1e-8, atol=1e-8)
    df.write_parquet(FOLDER / "ticks.parquet")
    print("Replay reproduced the archived tree on 479", flush=True)


def auction_codes(ticks: pl.DataFrame, n: int) -> pl.DataFrame:
    """Use full-history thresholds and partitions for the neural features only."""
    from analysis import auction_states as states
    from analysis.optiver_catboost import WIDE
    from analysis.outlier_inventory import LOCAL
    from analysis.synthetic_index import DATA, KEYS

    train = pl.read_parquet(LOCAL / str(LATER) / "wide.parquet", n_rows=n)
    rows = pl.read_parquet(ARCHIVE / "data.parquet", columns=["date_id", "target"], n_rows=n)
    assert (rows["date_id"] < LATER).all()
    history = train.hstack(rows)
    today = (
        ticks.select(*WIDE, "date_id")
        .with_columns(pl.col(pl.Float32, pl.Float64).fill_nan(None))
        .cast({k: v for k, v in history.schema.items() if k != "target"})
    )
    today = today.with_columns(target=pl.lit(None, dtype=pl.Float64))
    grid = (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(330, 449) | (pl.col("date_id") >= 479))
        .select(*KEYS, states.SIDE, states.REV)
        .collect()
    )
    states_frame = states.make_states(
        pl.concat([history, today.select(history.columns)]), states.sequences(grid), n
    )
    return ticks.with_columns(states_frame.tail(len(ticks)).get_columns())


def encode() -> None:
    from analysis.neural_panels import CHANNELS
    from analysis.synthetic_index import DATA

    n = json.loads((ARCHIVE / "ready.json").read_text())["n"]
    ticks = pl.read_parquet(FOLDER / "ticks.parquet")
    assert ticks.height == 22000
    np.testing.assert_array_equal(ticks["date_id"], np.repeat([479, 480], 11000))
    np.testing.assert_array_equal(
        ticks["seconds_in_bucket"], np.tile(np.repeat(np.arange(55) * 10, 200), 2)
    )
    ticks = auction_codes(ticks, n)
    with np.load(SCALE) as meta:
        x = values(ticks, NUMERIC)
        z = ((x - meta["mean"]) / meta["scale"]).clip(-6, 6).astype(np.float16)
        c = np.empty((len(x), len(CATEGORIES)), np.int16)
        offset = 1
        for j, k in enumerate(CATEGORIES):
            levels = meta[k]
            val = np.nan_to_num(ticks[k].fill_null(-1).to_numpy(), nan=-1)
            code = np.searchsorted(levels, val)
            known = levels[code.clip(max=len(levels) - 1)] == val
            c[:, j] = np.where(known, code + offset, 0)
            offset += len(levels)
    grid = (
        pl.scan_parquet(DATA / "snapshots.parquet")
        .filter(pl.col("date_id").is_between(330, 449))
        .select(CHANNELS)
        .collect()
    )
    mu, sd, _ = stats(grid.to_numpy().astype(np.float32))
    raw = ticks.select(CHANNELS).to_numpy().astype(np.float32)
    ctx = (
        np.column_stack(
            [np.nan_to_num((raw - mu) / sd).clip(-6, 6), ~np.isfinite(raw), np.ones(len(raw))]
        )
        .astype(np.float16)
        .reshape(110, 200, -1)
    )
    for name, u, names in [("x", z, NUMERIC), ("c", c, CATEGORIES), ("context", ctx, CHANNELS)]:
        ref = np.load(ARCHIVE / (name + ".npy"), mmap_mode="r")
        a = u[: len(u) // 2]
        b = ref[-len(a) :, ..., : a.shape[-1]]
        diff = ~np.isclose(a, b, rtol=0, atol=0, equal_nan=True)
        counts = diff.reshape(-1, a.shape[-1]).sum(0)
        print(
            name,
            "mismatch",
            diff.sum(),
            "max",
            np.nanmax(abs(a - b)),
            [
                (names[i % len(names)], int(counts[i]))
                for i in np.argsort(-counts)[:12]
                if counts[i]
            ],
            flush=True,
        )
        np.testing.assert_array_equal(a, b)
    np.savez(
        FOLDER / "extra.npz",
        x=z,
        c=c,
        context=ctx,
        tree=ticks["tree"].to_numpy(),
        weights=ticks["index_weight"].to_numpy().reshape(-1, 200),
    )


def predict() -> None:
    """Score 479 and 480 on identical frozen networks. Check 479 against the archived runs."""
    import torch  # ty: ignore[import-not-found]
    from torch import nn  # ty: ignore[import-not-found]

    from analysis.jepa_data import OUT
    from analysis.jepa_models import Encoder, Forecast
    from analysis.outlier_neural import OUT as HUBER
    from analysis.outlier_neural import huber6
    from analysis.selection_data import centered
    from analysis.tune_train import SEEDS, StudyPanel, setup, tag, train

    setup()
    data = np.load(FOLDER / "extra.npz")
    x = data["x"]
    parts = json.loads((ARCHIVE / "ready.json").read_text())["parts"]
    base = x[:, 1 : parts[0]["values"]]
    m = [j - 1 for j in parts[0]["masks"] if j > 0]
    v = np.column_stack([np.nan_to_num(base), np.isnan(base[:, m])]).astype(np.float32)
    v = torch.from_numpy(np.ascontiguousarray(v).reshape(2, 55, 200, -1)).cuda()
    ok = torch.ones((55, 200), dtype=torch.bool, device="cuda")
    empty = torch.empty((55, 200, 0), dtype=torch.long, device="cuda")
    weights = data["weights"]
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-8)
    results = {"tree": centered(data["tree"], weights)}
    for seed in SEEDS:
        net = Encoder("tcn", v.shape[-1]).cuda()
        head = Forecast().cuda()
        module = nn.ModuleList([net, head])
        path = OUT / str(LATER) / str(seed) / "101_tcn_long.forecast.pt"
        module.load_state_dict(torch.load(path, weights_only=True))
        module.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            forecasts = [head(net(day, empty, ok, empty)[0]) for day in v]
        results[f"s8_{seed}"] = centered(torch.cat(forecasts).cpu().numpy(), weights).astype(
            np.float32
        )

    class Replay(StudyPanel):
        def predict(self, model: nn.Module) -> np.ndarray:
            # Keep the original tensor shapes, slot ordering and day-local clock.
            # The replacement input is confined to a copy of the evaluation panel.
            from copy import copy
            from types import SimpleNamespace

            original = super().predict(model)
            query = copy(self)
            query.raw = self.raw[self.n :].copy()
            query.codes = self.codes[self.n :].copy()
            query.slots = self.slots[self.n :]
            query.state = SimpleNamespace(ctx=self.state.ctx.clone())
            query.weights = self.weights.copy()
            query.n = 0
            # End each replay on the same short last minibatch as the 479 control.
            output = []
            for day in (0, 1):
                rows = slice(11000 * day, 11000 * (day + 1))
                ticks = slice(55 * day, 55 * (day + 1))
                query.raw[-11000:] = x[rows]
                query.codes[-11000:] = data["c"][rows]
                query.state.ctx[-55:] = self.tensor(data["context"][ticks]).float()
                query.weights[-55:] = weights[ticks]
                output.append(StudyPanel.predict(query, model)[-11000:])
            self.extra = np.concatenate(output)
            return original

    panel = Replay(LATER, "clean")
    folder = FOLDER / "refit"
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        label = tag(LATER, "clean", "tcn", "A", seed)
        file = folder / f"last_{seed}.npy"
        if not file.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                train(panel, "tcn", "A", seed, 5, output=Path(tmp), objective=huber6)
                original = np.load(HUBER / "huber6" / f"{label}_5.npy")
                refit = np.load(Path(tmp) / f"{label}_5.npy")
                print(
                    "A5 refit",
                    seed,
                    float(np.mean(abs(refit - original))),
                    float(np.max(abs(refit - original))),
                    flush=True,
                )
                np.testing.assert_allclose(original, refit, atol=1e-5, rtol=0)
                np.save(file, panel.extra)
        results[f"a5_{seed}"] = np.load(file)
    for pred in results.values():
        assert len(pred) == 22000 and np.isfinite(pred).all()
    np.savez(FOLDER / "predictions.npz", allow_pickle=False, **results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "stream", "encode", "predict"])
    args = p.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "prepare":
            prepare()
        if args.stage == "stream":
            stream()
        if args.stage == "encode":
            encode()
        if args.stage == "predict":
            predict()
