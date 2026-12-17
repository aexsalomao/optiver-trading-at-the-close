"""Stateful 75/25 inference. The upstream CatBoost models are frozen before replay."""

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from catboost import CatBoostRegressor

from analysis.neural_models import AuctionNet
from analysis.neural_panels import CHANNELS, SIZE
from analysis.optiver_catboost import WIDE
from analysis.submission_eda import Eda
from analysis.submission_index import Intraday
from analysis.submission_targets import Targets, daily
from optiver.features import RAW_FEATURES

TIME = "seconds_in_bucket"
GRID_NAMES = tuple(
    dict.fromkeys(
        (
            *CHANNELS,
            "wap",
            "bid_price",
            "ask_price",
            "bid_size",
            "ask_size",
            "reference_price",
            "near_price",
            "far_price",
            "matched_size",
            "imbalance_size",
            "imbalance_buy_sell_flag",
            "auction_share_revision_10s",
            "baseline",
            "raw",
            "direct",
        )
    )
)
KEYS = ("stock_id", "date_id", TIME)
NAMES = ("date_id", *RAW_FEATURES)


class Parameters(pickle.Unpickler):
    """Read trusted arrays exported with NumPy 2 on the original NumPy 1 image."""

    def find_class(self, module, name):
        if np.__version__.startswith("1."):
            module = module.replace("numpy._core.", "numpy.core.")
        return super().find_class(module, name)


def features(frame, names, cats):
    # CatBoost requires int values for categories even in mixed arrays.
    x = np.column_stack([frame[k] for k in names]).astype(np.float32).astype(object)
    for col in cats:
        i = names.index(col)
        x[:, i] = frame[col].astype(np.int64)
    return x


def standardized(x, mean, scale):
    z = np.where(np.isfinite(x), x - mean, 0.0) / scale
    return z.clip(-6, 6).astype(np.float16).astype(np.float32)


def numeric(frame, norm):
    blocks = []
    for names, mean, scale, flags in norm["chunks"]:
        x = np.column_stack([frame[c] for c in names]).astype(np.float32)
        for j, c in enumerate(names):
            if c in SIZE:
                x[:, j] = np.sign(x[:, j]) * np.log1p(abs(x[:, j]))
        blocks.append(standardized(x, mean, scale))
        if flags.any():
            blocks.append((~np.isfinite(x[:, flags])).astype(np.float32))
    return np.column_stack(blocks)


def categorical(frame, norm):
    codes = []
    for k, (base, levels) in norm["levels"].items():
        x = np.nan_to_num(frame[k], nan=-1)
        idx = np.searchsorted(levels, x)
        known = levels[idx.clip(max=len(levels) - 1)] == x
        codes.append(np.where(known, idx + base, 0))
    return np.column_stack(codes).astype(np.int32)


def raw_frame(test):
    d = pl.DataFrame(
        {k: test[k] for k in NAMES},
        schema_overrides={
            k: pl.Int64 if k in (*KEYS, "imbalance_buy_sell_flag") else pl.Float64 for k in NAMES
        },
        strict=False,
    )
    return d.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("target"), pl.col(pl.Float64).fill_nan(None)
    )


class Predictor:
    def __init__(self, bundle: Path, training: Path):
        torch.set_num_threads(1)

        # Load only trusted, hash-checked assets built by submission_export.
        def read(name):
            with (bundle / (name + ".bin")).open("rb") as file:
                return Parameters(file).load()

        self.norm = read("norm")
        self.index = read("index")
        self.eda = Eda(read("eda"))
        self.targets = Targets(read("targets"), training)
        self.trees = {
            k: CatBoostRegressor().load_model(str(bundle / (k + ".cbm")))
            for k in ("full", "baseline", "direct", "raw")
        }
        for name, model in self.trees.items():
            expected = self.norm["names"] if name == "full" else list(WIDE)
            if model.feature_names_ != expected:
                raise ValueError(f"{name} schema changed")
        meta = self.norm["config"]
        n = meta["wide"]["numeric"]
        self.nets = []
        for seed in (2026, 2027, 2028):
            net = AuctionNet(
                "tcn",
                n,
                n + meta["independent"]["numeric"],
                meta["independent"]["categorical"],
                meta["levels"][2],
            )
            net.load_state_dict(
                torch.load(bundle / f"tcn_{seed}.pt", map_location="cpu", weights_only=True)
            )
            self.nets.append(net.eval())
        self.day = None

    def reset(self, day, revealed):
        if self.day is not None and day <= self.day:
            raise ValueError("Non-chronological dates")
        if (
            self.day is not None
            and revealed
            and all(
                k in revealed for k in ("revealed_date_id", "stock_id", TIME, "revealed_target")
            )
        ):
            y = np.full((55, 200), np.nan)
            for date, stock, tick, value in zip(
                *(revealed[k] for k in ("revealed_date_id", "stock_id", TIME, "revealed_target")),
                strict=True,
            ):
                if (
                    date == self.day
                    and stock is not None
                    and 0 <= stock < 200
                    and value is not None
                    and tick is not None
                    and 0 <= tick <= 540
                    and tick % 10 == 0
                ):
                    y[int(tick) // 10, int(stock)] = value
            if np.isfinite(y).any():
                self.targets.days[self.day] = daily(y, self.arrays["baseline"])
        self.day = day
        self.targets.begin(day)
        self.frames = []
        self.arrays = {k: np.full((55, 200), np.nan) for k in GRID_NAMES}
        self.present = np.zeros((55, 200), bool)
        self.context = np.zeros((55, 200, 15), np.float32)
        self.last = -1

    def __call__(self, test, revealed):
        df = raw_frame(test)
        if (
            df["date_id"].n_unique() != 1
            or df[TIME].n_unique() != 1
            or df["stock_id"].n_unique() != df.height
        ):
            raise ValueError("Expected one row per stock in one snapshot")
        day, sec = df["date_id"][0], df[TIME][0]
        if day != self.day:
            self.reset(day, revealed)
        if sec % 10 or sec <= self.last or not 0 <= sec <= 540:
            raise ValueError("Unexpected auction timestamp")
        self.last = sec
        idx = np.flatnonzero(df["stock_id"].is_between(0, 199).fill_null(False).to_numpy())
        result = np.zeros(df.height)
        if not idx.size:
            return result.tolist()
        order = idx[np.argsort(df["stock_id"].to_numpy()[idx])]
        frame = df[order]
        ids = frame["stock_id"].to_numpy()
        self.frames.append(frame)
        n = len(ids)
        tick = sec // 10
        # Raw EDA has a 120-second maximum lag. Runs saturate at seven ticks.
        # All grid and recurrent transforms retain their complete intraday state.
        raw = pl.concat(self.frames[-15:])
        out = self.eda.compute(raw)
        if not np.array_equal(ids, out["stock_id"]):
            raise ValueError("Order changed")
        aux = features(out, WIDE, ["stock_id"])
        for key in ("baseline", "raw", "direct"):
            out[key] = (
                self.trees[key].predict(aux, thread_count=1)
                if sec <= 480 or key == "baseline"
                else np.full(n, np.nan)
            )
        array = self.arrays
        for key in GRID_NAMES:
            array[key][tick, ids] = out[key]
        self.present[tick, ids] = True
        grid = Intraday(self.index, array, self.present, tick, ids)
        self.grid = grid
        out.update(grid.features(array["raw"], array["direct"]))
        out.update(self.targets.features(grid, array))
        self.fields = out
        x = features(out, self.norm["names"], self.norm["cats"])
        self.tree = self.trees["full"].predict(x, thread_count=1)
        values = np.column_stack([out[c] for c in CHANNELS]).astype(np.float32)
        self.context[tick, ids] = np.column_stack(
            [standardized(values, *self.norm["ctx"]), ~np.isfinite(values), np.ones(n)]
        )
        numeric_x = numeric(out, self.norm)
        cats = categorical(out, self.norm)
        batch = SimpleNamespace(
            x=torch.from_numpy(numeric_x),
            c=torch.from_numpy(cats),
            ctx=torch.from_numpy(self.context),
            ids=torch.from_numpy(tick * 200 + ids),
        )
        batch.numeric = numeric_x.shape[1]
        batch.categories = cats.shape[1]
        self.batch = batch
        with torch.inference_mode():
            rows = torch.arange(n)
            self.neural = np.mean(
                [net(batch, rows, None, None).numpy().astype(float) for net in self.nets], axis=0
            )
        pred = 0.75 * self.tree + 0.25 * self.neural
        weights = grid.w[0, ids]
        pred -= np.average(pred, weights=weights)
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite predictions")
        result[order] = pred
        return result.tolist()
