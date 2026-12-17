"""All-history CatBoost and TCN serving on the original Optiver time-series API."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import torch  # ty: ignore[import-not-found]
from catboost import CatBoostRegressor

from analysis.neural_models import AuctionNet
from analysis.optiver_catboost import snapshot_archive
from analysis.scale_features import SORT, TIME, expand, inputs
from analysis.scale_normalize import context, encoded
from optiver.features import RAW_FEATURES


def raw_frame(test):
    names = ("date_id", *RAW_FEATURES)
    return pl.DataFrame(
        {k: test[k] for k in names},
        schema_overrides={
            k: pl.Int64 if k in (*SORT, "imbalance_buy_sell_flag") else pl.Float64 for k in names
        },
        strict=False,
    ).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("target"), pl.col(pl.Float64).fill_nan(None)
    )


class Prefix:
    def __init__(self):
        self.day = None

    def append(self, test):
        df = raw_frame(test)
        if (
            df["date_id"].n_unique() != 1
            or df[TIME].n_unique() != 1
            or df["stock_id"].n_unique() != df.height
        ):
            raise ValueError("Expected one auction update")
        day, sec = df["date_id"][0], df[TIME][0]
        if self.day != day:
            if self.day is not None and self.day >= day:
                raise ValueError("Dates must increase")
            self.day = day
            self.last = -1
            self.frames = []
            self.ctx = np.zeros((55, 200, 15), dtype=np.float32)
        if sec <= self.last or sec % 10 or not 0 <= sec <= 540:
            raise ValueError("Invalid time")
        self.last = sec
        known = df["stock_id"].is_between(0, 199).fill_null(False).to_numpy()
        idx = np.flatnonzero(known)
        order = idx[np.argsort(df["stock_id"].to_numpy()[idx])]
        if len(order) == 0:
            return order, None
        self.frames.append(df[order])
        archive = snapshot_archive(pl.concat(self.frames))
        f = expand(archive).filter(pl.col(TIME) == sec)
        if f["stock_id"].to_list() != df[order]["stock_id"].to_list():
            raise ValueError("Stock order changed")
        return order, f


class Predictor:
    def __init__(self, folder):
        torch.set_num_threads(1)
        self.prefix = Prefix()
        with np.load(folder / "norm.npz", allow_pickle=False) as packed:
            self.norm = dict(packed)
        self.cols = self.norm["cols"].tolist()
        self.tree = CatBoostRegressor().load_model(str(folder / "scaled.cbm"))
        if self.tree.feature_names_ != [*self.cols, "stock_id"]:
            raise ValueError("Feature schema differs from the fitted tree")
        self.nets = []
        n = len(self.cols) + len(self.norm["mask"])
        for seed in (2026, 2027, 2028):
            net = AuctionNet("tcn", n, n, 0, 1)
            net.load_state_dict(
                torch.load(folder / f"tcn_{seed}.pt", map_location="cpu", weights_only=True)
            )
            self.nets.append(net.eval())

    def __call__(self, test, revealed=None):
        order, f = self.prefix.append(test)
        out = np.zeros(len(test["stock_id"]))
        if f is None:
            return out.tolist()
        if self.cols != inputs(f):
            raise ValueError("Unexpected inputs")
        stock = f["stock_id"].to_numpy()
        x = f.select(pl.col(self.cols).cast(pl.Float32)).to_numpy(order="c")
        x = np.where(np.isfinite(x), x, np.nan)
        tab = pd.DataFrame(x, columns=self.cols)
        tab["stock_id"] = stock
        tree = self.tree.predict(tab, thread_count=1)
        tick = self.prefix.last // 10
        self.prefix.ctx[tick, stock] = context(x[:, self.norm["channel"]], self.norm)
        z = encoded(x, self.norm).astype(np.float32)
        batch = SimpleNamespace(
            ids=torch.from_numpy(tick * 200 + stock),
            ctx=torch.from_numpy(self.prefix.ctx),
            numeric=z.shape[1],
            x=torch.from_numpy(z),
        )
        with torch.inference_mode():
            rows = torch.arange(len(stock))
            tcn = np.mean(
                [net(batch, rows, None, None).numpy().astype(float) for net in self.nets], axis=0
            )
        pred = 0.75 * tree + 0.25 * tcn
        out[order] = pred - np.average(pred, weights=self.norm["basket"][stock])
        if not np.isfinite(out).all():
            raise ValueError("Invalid prediction")
        return out.tolist()
