"""Fixed out-of-window comparison of S8 at 10% and 20%. No tuning on the replay."""

import argparse
import json

import numpy as np
import polars as pl

from analysis.selection_data import PUBLIC, WORK

FOLDER = WORK / "forward"
S8 = "101_tcn_long"
DAY = 11000


def fit() -> None:
    import torch  # ty: ignore[import-not-found]

    from analysis.jepa_data import Panel
    from analysis.jepa_train import Trial, run
    from analysis.outlier_report import SEEDS
    from analysis.tune_panels import LATER

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    panel = Panel(LATER, 101, allow_later=True)
    for seed in SEEDS:
        run(panel, Trial("tcn", "long", 101), seed, save_forecaster=True)


def components() -> tuple[np.ndarray, dict[str, np.ndarray], pl.DataFrame]:
    """Verify labels, centering and the overlap before appending any extra forecasts."""
    from analysis.jepa_data import OUT
    from analysis.outlier_neural import OUT as HUBER
    from analysis.outlier_report import SEEDS, neural, tree
    from analysis.synthetic_index import RAW
    from analysis.tune_panels import LATER, ROOT

    keys = ["date_id", "seconds_in_bucket", "stock_id"]
    folder = ROOT / str(LATER)
    frame = pl.read_parquet(folder / "data.parquet")
    n = json.loads((folder / "ready.json").read_text())["n"]
    raw = (
        pl.scan_csv(RAW, schema_overrides={"target": pl.Float64})
        .filter(pl.col("date_id").is_between(330, 480))
        .select(*keys, "target")
        .sort(keys)
        .collect()
    )
    train = raw.filter(pl.col("date_id") < LATER, pl.col("target").is_finite())
    assert train.height == n == 1319944 and train.equals(frame.head(n).select(*keys, "target"))
    valid = raw.filter(pl.col("date_id") >= LATER)
    assert valid.height == 31 * DAY and valid["target"].is_finite().all()
    np.testing.assert_array_equal(valid["date_id"], np.repeat(np.arange(LATER, 481), DAY))
    np.testing.assert_array_equal(
        valid["seconds_in_bucket"], np.tile(np.repeat(np.arange(55) * 10, 200), 31)
    )
    np.testing.assert_array_equal(valid["stock_id"], np.tile(np.arange(200), 31 * 55))
    assert valid.head(30 * DAY).equals(frame.tail(30 * DAY).select(*keys, "target"))
    ticks = pl.read_parquet(FOLDER / "ticks.parquet", columns=[*keys, "index_weight"])
    assert valid.tail(2 * DAY).select(keys).equals(ticks.select(keys))
    assert valid.unique(keys).height == valid.height
    y = valid["target"].to_numpy()
    weights = frame.tail(30 * DAY)["index_weight"].to_numpy().reshape(-1, 200)
    replay_weights = ticks["index_weight"].to_numpy().reshape(-1, 200)
    np.testing.assert_allclose(replay_weights[:55], weights[-55:], rtol=0, atol=1e-8)
    np.testing.assert_allclose(replay_weights.sum(1), 1, atol=1e-8)
    original = {"tree": tree(LATER)}
    for seed in SEEDS:
        a = HUBER / "huber6" / f"450_clean_tcn_A_{seed}"
        s = OUT / str(LATER) / str(seed) / S8
        info = json.loads(s.with_suffix(".json").read_text())
        assert (info["epochs"], info["size"], info["train"], info["seed"]) == (8, 101, n, seed)
        a_info = json.loads(a.with_suffix(".json").read_text())
        assert a_info["n"] == n
        for key, p, score in [
            ("s8", s.with_suffix(".npy"), info["mae"]),
            ("a5", a.parent / f"{a.name}_5.npy", a_info["mae"]["5"]),
        ]:
            pred = np.load(p).astype(float)
            assert pred.shape == (30 * DAY,) and np.isfinite(pred).all()
            assert abs(np.mean(abs(pred - y[:-DAY])) - score) < 1e-6
            original[f"{key}_{seed}"] = pred
    mean = np.mean([original[f"a5_{seed}"] for seed in SEEDS], axis=0)
    np.testing.assert_allclose(mean, neural(450, "huber6", "clean", "tcn", SEEDS))
    assert abs(np.mean(abs(0.5 * (original["tree"] + mean) - y[:-DAY])) - 5.82540244246) < 1e-8
    checks = []
    combined = {}
    with np.load(FOLDER / "predictions.npz") as extra:
        for label, forecast in original.items():
            trial = extra[label].astype(float)
            assert trial.shape == (2 * DAY,) and np.isfinite(trial).all()
            err = abs(forecast[-DAY:] - trial[:DAY])
            print(label, "479 overlap", err.mean(), err.max(), flush=True)
            np.testing.assert_allclose(trial[:DAY], forecast[-DAY:], atol=1e-5, rtol=0)
            combined[label] = np.r_[forecast, trial[DAY:]]
            center = np.max(
                abs(
                    (
                        combined[label].reshape(-1, 200) * np.vstack([weights, replay_weights[55:]])
                    ).sum(1)
                )
            )
            assert center < 1e-5
            checks.append(
                dict(
                    model=label,
                    overlap=DAY,
                    max_difference=err.max(),
                    mean_difference=err.mean(),
                    max_center=center,
                )
            )
    return y, combined, pl.DataFrame(checks)


def compare(
    y: np.ndarray, cat: np.ndarray, a5: np.ndarray, s8: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if not (
        y.shape == cat.shape == a5.shape == s8.shape
        and y.ndim == 1
        and all(np.isfinite(x).all() for x in (y, cat, a5, s8))
    ):
        raise ValueError("All forecasts and labels must be finite aligned vectors")
    anchor = (cat + a5) * 0.5
    return abs(y - (0.9 * anchor + 0.1 * s8)), abs(y - (0.8 * anchor + 0.2 * s8))


def report() -> None:
    from analysis.outlier_report import SEEDS, intervals
    from analysis.tune_panels import LATER

    y, forecasts, checks = components()
    daily = []
    summaries = []
    slices = []
    a5 = np.mean([forecasts[f"a5_{k}"] for k in SEEDS], axis=0)
    s8 = {str(k): forecasts[f"s8_{k}"] for k in SEEDS}
    s8["mean"] = np.mean(list(s8.values()), axis=0)
    for label, x in s8.items():
        a, b = compare(y, forecasts["tree"], a5, x)
        by_day = np.stack([v.reshape(-1, DAY).mean(1) for v in (a, b)])
        for i, (old, new) in enumerate(by_day.T):
            daily.append(dict(date=LATER + i, seed=label, n=DAY, old=old, new=new, gain=old - new))
        d = by_day[0, :30] - by_day[1, :30]
        for size in (1, 5, 10):
            lo, hi = intervals(d, np.ones(len(d)), days=size)
            summaries.append(
                dict(
                    seed=label,
                    block=size,
                    n=30 * DAY,
                    old=a[:-DAY].mean(),
                    new=b[:-DAY].mean(),
                    gain=d.mean(),
                    lo=lo,
                    hi=hi,
                    wins=int((d > 0).sum()),
                    median=np.median(d),
                    worst=d.min(),
                    best=d.max(),
                )
            )
        for period, subset in [("450-479", slice(0, 30)), ("480", slice(30, 31))]:
            for first, last in [(0, 23), (24, 29), (30, 48), (49, 54)]:
                old_phase, new_phase = [
                    v.reshape(-1, 55, 200)[subset, first : last + 1] for v in (a, b)
                ]
                slices.append(
                    dict(
                        period=period,
                        seed=label,
                        first=10 * first,
                        last=10 * last,
                        n=old_phase.size,
                        old=old_phase.mean(),
                        new=new_phase.mean(),
                        gain=(old_phase - new_phase).mean(),
                    )
                )
    PUBLIC.mkdir(exist_ok=True, parents=True)
    for key, table in [
        ("days", pl.DataFrame(daily)),
        ("summary", pl.DataFrame(summaries)),
        ("clock", pl.DataFrame(slices)),
        ("checks", checks),
    ]:
        table.write_csv(PUBLIC / f"forward_{key}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true")
    if parser.parse_args().fit:
        fit()
    else:
        report()
