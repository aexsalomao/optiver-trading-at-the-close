"""Reconcile outlier study forecasts with original row keys, labels and published scores."""

import json

import numpy as np
import polars as pl

from analysis.outlier_common import KEY
from analysis.outlier_inventory import LOCAL, PUBLIC, STARTS
from analysis.outlier_report import SEEDS, finalists
from analysis.synthetic_index import RAW
from analysis.tune_panels import ROOT


def verify(s, raw, selected):
    path = LOCAL / str(s)
    data = pl.read_parquet(ROOT / str(s) / "data.parquet")
    history = raw.filter(pl.col("date_id").is_between(s - 120, s - 1), pl.col("target").is_finite())
    valid = raw.filter(pl.col("date_id").is_between(s, s + 29))
    expected = pl.concat([history, valid])
    assert len(valid) == 330000 and data.select(KEY).equals(expected.select(KEY))
    assert data["split"].head(len(history)).eq("train").all()
    assert data["split"].tail(len(valid)).eq("validation").all()
    np.testing.assert_array_equal(data["target"].to_numpy(), expected["target"].to_numpy())
    y = valid["target"].to_numpy()
    w = data["index_weight"].tail(len(y)).to_numpy().reshape(-1, 200)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-10, rtol=0)
    neural = sorted((LOCAL / "neural").glob(f"*/{s}_*.json"))
    errors = []
    files = []
    for item in neural:
        meta = json.loads(item.read_text())
        assert meta["n"] == len(history) and meta["valid"] == np.isfinite(y).sum()
        files.append(item.with_name(item.stem + "_5.npy"))
        errors.append(abs(np.nanmean(abs(np.load(files[-1]) - y)) - meta["mae"]["5"]))
    screen = sorted(path.glob("screen_*/*.npy"))
    mixes = sum(p.stem.startswith(("hard", "soft")) for p in screen)
    for k in SEEDS:
        names = {p.stem for p in (path / f"screen_{k}").glob("*.npy")}
        if s == 450 or k != 2026:
            assert names == set(selected["keep"]) | {"base"}
        else:
            assert len(names) == 108
    tree = sorted(path.glob("tree_*.npy"))
    assert len(tree) == 5
    peak = 0
    for file in [*files, *screen, *tree]:
        pred = np.load(file)
        assert pred.shape == y.shape and np.isfinite(pred).all()
        peak = max(peak, float(abs(np.sum(pred.reshape(-1, 200) * w, axis=1)).max()))
    assert peak < 1e-5 and max(errors) < 1e-9
    return dict(
        start=s,
        train=len(history),
        scored=np.isfinite(y).sum(),
        screen_fits=len(screen) - mixes,
        expert_mixes=mixes,
        neural_fits=len(files),
        trees=len(tree),
        max_abs_basket_mean=peak,
        max_neural_score_difference=max(errors),
        visible_no_wap=valid["wap"].null_count(),
        scored_no_wap=valid.filter(pl.col("wap").is_null(), pl.col("target").is_finite()).height,
    )


def verify_tables():
    for results, dates in [
        ("ablations", "daily"),
        ("allocation", "allocation_days"),
        ("transfer", "transfer_days"),
        ("contrasts", "contrast_days"),
    ]:
        rows = pl.read_csv(PUBLIC / f"{results}.csv", infer_schema_length=None)
        days = pl.read_csv(PUBLIC / f"{dates}.csv", infer_schema_length=None)
        key = ["model", "arm", "period", "seeds"]
        pairs = days.group_by(key).agg(
            pl.col("n", "ref", "loss", "gain").sum(), pl.col("date").n_unique().alias("dates")
        )
        assert len(rows) == len(pairs)
        df = rows.join(pairs, on=key, validate="1:1")
        assert len(df) == len(rows)
        np.testing.assert_array_equal(df["dates"], np.where(df["period"] == "four", 120, 30))
        np.testing.assert_array_equal(df["n"], df["n_right"])
        for total, metric in [("ref", "control"), ("loss", "mae"), ("gain", "delta")]:
            np.testing.assert_allclose(df[total] / df["n"], df[metric], rtol=0, atol=1e-11)
        np.testing.assert_allclose(df["control"] - df["mae"], df["delta"], rtol=0, atol=1e-11)


if __name__ == "__main__":
    raw = (
        pl.scan_csv(RAW, schema_overrides={"target": pl.Float64})
        .select(*KEY, pl.col("target", "wap").fill_nan(None))
        .filter(pl.col("date_id").is_between(210, 479))
        .sort(KEY)
        .collect()
    )
    assert not raw.select(KEY).is_duplicated().any()
    scores = pl.read_csv(PUBLIC / "ablations.csv", infer_schema_length=None)
    selection = finalists(scores.filter((pl.col("period") == "four") & (pl.col("seeds") == 1)))
    assert selection == json.loads((LOCAL / "selection.json").read_text())
    verify_tables()
    evidence = pl.DataFrame([verify(s, raw, selection) for s in STARTS])
    evidence.write_csv(PUBLIC / "verification.csv")
    print(evidence.write_csv())
