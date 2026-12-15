"""Daily paired gains and matched comparisons for all index designs."""

import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_history import PUBLIC, STORE
from analysis.synthetic_index import FOLDS, KEYS, OUT, SNAPSHOT, TEST_DAYS

C = pl.col
GROUPS = ("heavy", "others", "early", "late", "last", "common", "tail")
REFITS = ("joint_N", "joint_C", "joint_NC", "lead_N")


def load(start: int, name: str):
    return json.loads((STORE / str(start) / f"{name}.json").read_text(encoding="utf8"))


def losses(start: int) -> dict[str, dict]:
    result = {}
    for i in range(1, 26):
        result.update(load(start, f"loss_{i:02}"))
    for mode in REFITS:
        result[mode] = load(start, mode)
    for tag, score in load(start, "aux").items():
        result[f"aux_{tag}"] = score
    return result


def resampling() -> np.ndarray:
    rng = np.random.default_rng(2026)
    starts = rng.integers(0, TEST_DAYS, (1999, len(FOLDS), 6, 1))
    draws = (starts + np.arange(5)) % TEST_DAYS
    positions = (draws + np.arange(len(FOLDS))[None, :, None, None] * TEST_DAYS).reshape(1999, -1)
    weights = np.zeros((1999, 120))
    np.add.at(weights, (np.arange(1999)[:, None], positions), 1.0)
    return weights


def verify_refits(rows: np.ndarray, draws: np.ndarray, base: float) -> None:
    """Recompute daily gains directly from keyed forecasts, including centered intervals."""
    report = []
    for mode in REFITS:
        windows = []
        for start in FOLDS:
            baseline = pl.read_parquet(OUT / f"predictions_{start}.parquet")
            fit = pl.read_parquet(STORE / str(start) / f"{mode}.parquet")
            if not baseline.select(KEYS).equals(fit.select(KEYS)):
                raise ValueError("Forecast rows changed.")
            w, b, p = C("index_weight"), C("baseline"), C("prediction")
            data = baseline.with_columns(fit["prediction"]).with_columns(
                base_center=b - (b * w).sum().over(SNAPSHOT),
                fit_center=p - (p * w).sum().over(SNAPSHOT),
            )
            y = C("target")
            daily = (
                data.filter(y.is_finite())
                .group_by("date_id")
                .agg(
                    raw=((y - b).abs() - (y - p).abs()).sum(),
                    centered=((y - C("base_center")).abs() - (y - C("fit_center")).abs()).sum(),
                )
                .sort("date_id")
            )
            observed = load(start, mode)
            np.testing.assert_allclose(daily["raw"], observed["gains"], atol=1e-8)
            np.testing.assert_allclose(
                daily["centered"].to_numpy().sum(), observed["centered"], atol=1e-8
            )
            windows.append(daily["centered"].to_numpy())
        gains = np.stack(windows)
        lo, hi = np.quantile((draws @ gains.ravel()) / (draws @ rows.ravel()), [0.025, 0.975])
        pooled = gains.sum() / rows.sum()
        by_window = gains.sum(axis=1) / rows.sum(axis=1)
        report.append(
            dict(
                model=mode,
                mae=base - pooled,
                gain=pooled,
                lo=lo,
                hi=hi,
                **{f"gain_{s}": v for s, v in zip(FOLDS, by_window, strict=True)},
            )
        )
    pl.DataFrame(report).write_csv(PUBLIC / "centered-refits.csv", float_precision=10)


def statistics() -> None:
    controls = [load(s, "control") for s in FOLDS]
    rows = np.array([f["rows"] for f in controls])
    total = rows.sum()
    base = sum(x["loss"] for x in controls) / total
    center = sum(x["center_loss"] for x in controls) / total
    records = [load(s, "recipes") for s in FOLDS]
    if any(r != records[0] for r in records[1:]):
        raise ValueError("Designs differ across windows.")
    folds = [losses(s) for s in FOLDS]
    names = list(folds[0])
    if any(set(f) != set(names) for f in folds) or len(names) != len(records[0]) * 2 + 25 + 9:
        raise ValueError("Missing evaluation.")
    daily = np.array([[f[k]["gains"] for f in folds] for k in names])
    if not np.isfinite(daily).all() or total != 1319944:
        raise ValueError("Check labels or losses.")
    gains = daily.sum(axis=(1, 2)) / total
    per_window = daily.sum(axis=2) / rows.sum(axis=1)
    draws = resampling()
    verify_refits(rows, draws, center)
    boot = (daily.reshape(len(names), -1) @ draws.T) / (draws @ rows.ravel())
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=1)
    primary = np.array([k.endswith(("_main_N", "_main_C")) for k in names])
    assert primary.sum() == 50
    se = boot.std(axis=1)
    z = (boot - gains[:, None]) / np.maximum(se[:, None], 1e-12)
    critical = np.quantile(np.max(np.abs(z[primary]), axis=0), 0.95)
    output = []
    pairs = []
    for i, name in enumerate(names):
        parts = [f[name] for f in folds]
        sums = np.array([sum(p["gains"]) for p in parts])
        for g, h in (("early", "late"), ("heavy", "others"), ("common", "last")):
            np.testing.assert_allclose(sums, [p[g] + p[h] for p in parts], atol=1e-7)
        row = dict(
            model=name,
            mae=base - gains[i],
            gain=gains[i],
            lo=lower[i],
            hi=upper[i],
            simultaneous_lo=gains[i] - critical * se[i] if primary[i] else None,
            simultaneous_hi=gains[i] + critical * se[i] if primary[i] else None,
            wins=int((per_window[i] > 0).sum()),
            **{f"gain_{start}": v for start, v in zip(FOLDS, per_window[i], strict=True)},
            centered_gain=sum(p["centered"] for p in parts) / total,
            **{k: sum(p[k] for p in parts) / sum(c[k] for c in controls) for k in GROUPS},
            width=parts[0].get("width"),
            half=None,
            mean_used=None,
            median_ms_batch=None,
        )
        if "half" in parts[0]:
            row.update(
                half=sum(p["half"] for p in parts) / total,
                mean_used=float(np.mean([p["used"] for p in parts])),
                median_ms_batch=float(np.median([p["ms_per_batch"] for p in parts])),
            )
        output.append(row)
        comparators = []
        if primary[i]:
            comparators = [
                key
                for key in names
                if key.startswith(name[:3]) and key.endswith(name[-2:]) and key != name
            ]
        if name.endswith("_main_NC"):
            comparators = [name[:-2] + "N", name[:-2] + "C"]
        if name.endswith("_main_N"):
            comparators.append(name[:-1] + "C")
        if name == "aux_main":
            comparators = [k for k in names if k.startswith("aux_") and k != name]
        if name == "joint_NC":
            comparators = ["joint_N", "joint_C"]
        if name == "joint_N":
            comparators = ["joint_C"]
        if name == "lead_N":
            comparators = ["20_main_N", "joint_N"]
        for ref in comparators:
            j = names.index(ref)
            lo, hi = np.quantile(boot[i] - boot[j], [0.025, 0.975])
            pairs.append(
                dict(
                    model=name,
                    reference=ref,
                    gain=gains[i] - gains[j],
                    wins=int((per_window[i] > per_window[j]).sum()),
                    lo=lo,
                    hi=hi,
                )
            )
    pl.DataFrame(output, infer_schema_length=None).write_csv(
        PUBLIC / "scores.csv", float_precision=10
    )
    pl.DataFrame(pairs).write_csv(PUBLIC / "contrasts.csv", float_precision=10)
    pl.DataFrame(
        [
            dict(
                start=s,
                n=sum(c["rows"]),
                control=c["loss"] / sum(c["rows"]),
                centered=c["center_loss"] / sum(c["rows"]),
                tail_cut=c["tail_cut"],
                **{k: c[k] for k in GROUPS},
            )
            for s, c in zip(FOLDS, controls, strict=True)
        ]
    ).write_csv(PUBLIC / "windows.csv", float_precision=10)
    pl.DataFrame([r for s in FOLDS for r in load(s, "stress")]).write_csv(
        PUBLIC / "stress.csv", float_precision=10
    )
    pl.DataFrame([r for s in FOLDS for r in load(s, "proxy")]).write_csv(
        PUBLIC / "proxy.csv", float_precision=12
    )
    print(
        f"{len(records[0])} designs, {len(names) - 9} corrections, {total} labels, "
        f"base {base:.8f}, centered {center:.8f}, joint critical value {critical:.4f}."
    )


if __name__ == "__main__":
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        statistics()
