"""Paired forward MAE of residual learners on frozen, chronological CatBoost forecasts."""

import argparse
import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_history import STORE
from analysis.optiver_catboost import fold_path, write_json
from analysis.synthetic_index import FOLDS, KEYS, OUT, TEST_DAYS, TIME, TRAIN_DAYS

C = pl.col
PARAMS = dict(
    objective="regression_l1",
    learning_rate=0.05,
    num_leaves=7,
    max_depth=3,
    min_data_in_leaf=2000,
    max_bin=63,
    deterministic=True,
    force_col_wise=True,
    seed=2026,
    verbosity=-1,
    num_threads=6,
    boost_from_average=False,
)


def oof(start: int) -> pl.DataFrame:
    return pl.concat(
        [
            pl.read_parquet(STORE / f"oof_{day}.parquet")
            for day in range(start - TRAIN_DAYS, start + TEST_DAYS, TEST_DAYS)
        ]
    )


def sample(start: int, *, folder=OUT) -> pl.DataFrame:
    saved = pl.read_parquet(
        fold_path(folder, start), columns=[*KEYS, "train_weight", "target", "split", "index_weight"]
    )
    data = saved.join(
        oof(start).select(*KEYS, "baseline", "target"),
        on=KEYS,
        how="left",
        maintain_order="left",
        validate="1:1",
    )
    if (
        not data["target"].equals(data["target_right"])
        or data["baseline"].null_count()
        or not data["baseline"].is_finite().all()
    ):
        raise ValueError("Missing forecast or misaligned rows.")
    return data.drop("target_right")


def center(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    z = p.reshape(-1, 200)
    return (z - (z * w.reshape(z.shape)).sum(axis=1, keepdims=True)).ravel()


class Evaluation:
    def __init__(self, start: int):
        self.start = start
        data = sample(start)
        self.n = int((data["split"] == "train").sum())
        n = self.n
        self.residual = (data["target"] - data["baseline"])[:n].to_numpy()
        self.weights = data["train_weight"][:n].to_numpy()
        valid = data.slice(n)
        ids = valid["stock_id"].to_numpy().reshape(-1, 200)
        if not np.all(ids == np.arange(200)) or not valid.equals(
            valid.sort("date_id", TIME, "stock_id")
        ):
            raise ValueError("Require full ordered validation batches.")
        self.w = valid["index_weight"].to_numpy()
        self.y = valid["target"].to_numpy()
        self.baseline = valid["baseline"].to_numpy()
        self.base_error = np.abs(self.y - self.baseline)
        self.center_error = np.abs(self.y - center(self.baseline, self.w))
        self.day = valid["date_id"].to_numpy() - start
        self.stock = valid["stock_id"].to_numpy()
        self.seconds = valid[TIME].to_numpy()
        self.tail = np.quantile(np.abs(data["target"][:n].to_numpy()), 0.95)
        self.ok = np.isfinite(self.y)
        self.groups = dict(
            heavy=self.w >= 0.02,
            others=self.w < 0.02,
            early=self.seconds < 300,
            late=self.seconds >= 300,
            last=self.seconds > 480,
            common=self.seconds <= 480,
            tail=np.abs(self.y) > self.tail,
        )
        self.rows = np.bincount(self.day[self.ok]).tolist()

    def score(self, p: np.ndarray) -> dict:
        if p.shape != self.y.shape or not np.isfinite(p).all():
            raise ValueError("Invalid forecast")
        gain = self.base_error - np.abs(self.y - p)
        other = self.center_error - np.abs(self.y - center(p, self.w))
        return dict(
            gains=np.bincount(self.day[self.ok], weights=gain[self.ok]).tolist(),
            centered=float(np.nansum(other)),
            **{key: float(np.nansum(gain[mask])) for key, mask in self.groups.items()},
        )

    def baseline_stats(self) -> dict:
        return dict(
            rows=self.rows,
            loss=float(np.nansum(self.base_error)),
            center_loss=float(np.nansum(self.center_error)),
            tail_cut=float(self.tail),
            **{key: int((self.ok & mask).sum()) for key, mask in self.groups.items()},
        )

    def fit(self, features: pl.DataFrame, cats: list[str], fallback: bool) -> dict:
        x = features.to_numpy().astype(np.float32, copy=False)
        n = self.n
        learn = np.isfinite(self.residual)
        if fallback:
            learn &= (
                np.isfinite(x[:, 0][:n]) if not cats else (features[cats[0]][:n].to_numpy() > 0)
            )
        ds = lgb.Dataset(
            x[:n][learn],
            label=self.residual[learn],
            weight=self.weights[learn],
            feature_name=features.columns,
            categorical_feature=cats,
        )
        model = lgb.train(PARAMS, ds, num_boost_round=12)
        now = perf_counter()
        delta = np.asarray(model.predict(x[n:], num_threads=6), dtype=float)
        elapsed = perf_counter() - now
        if fallback:
            delta[self.seconds > 480] = 0.0
        out = self.score(self.baseline + delta)
        out["half"] = float(
            np.nansum(self.base_error - np.abs(self.y - self.baseline - 0.5 * delta))
        )
        out["ms_per_batch"] = elapsed * 1000 / (delta.size / 200)
        out["used"] = int((model.feature_importance() > 0).sum())
        out["width"] = features.width
        out["training"] = int(learn.sum())
        return out


def run(start: int, first: int, last: int, resume: bool) -> None:
    root = STORE / str(start)
    ev = Evaluation(start)
    write_json(root / "control.json", ev.baseline_stats())
    for number in range(first, last + 1):
        filename = root / f"loss_{number:02}.json"
        if resume and filename.exists():
            continue
        catalog = json.loads((root / "recipes.json").read_text(encoding="utf8"))
        features = pl.read_parquet(root / f"block_{number:02}.parquet")
        results = {}
        for tag, blocks in catalog.items():
            if not tag.startswith(f"{number:02}_"):
                continue
            for mode in ("N", "C", "NC") if tag.endswith("_main") else ("N", "C"):
                names = [v for k in mode for v in blocks[k]]
                cats = blocks["C"] if "C" in mode else []
                results[f"{tag}_{mode}"] = ev.fit(features.select(names), cats, number == 25)
        if not results:
            raise ValueError(f"Missing design for {number}.")
        write_json(filename, results)
        print(f"{start} catalogue {number:02} {len(results)} refits", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=25)
    parser.add_argument("--starts", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        for s in args.starts:
            run(s, args.first, args.last, args.resume)
