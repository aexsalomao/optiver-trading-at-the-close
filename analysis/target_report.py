"""Paired, blocked comparisons and alignment diagnostics for the target catalogue."""

import json

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from analysis.index_metrics import GROUPS, resampling
from analysis.index_screen import Evaluation, sample
from analysis.synthetic_index import FOLDS, KEYS, TIME
from analysis.target_history import PUBLIC, ROOT, forecasts
from analysis.target_screen import score

PRIMARY = [f"{i:02}_main" for i in range(1, 26)]


def proxy_check(start: int) -> dict:
    """Match the proxy observed now to the label that began exactly one minute ago."""
    part = pl.read_parquet(
        ROOT / f"features_{start}.parquet", columns=[*KEYS, "f09_main_last", "f09_equal_last"]
    )
    past = forecasts(start).with_columns(pl.col(TIME) + 60)
    rows = part.join(past, on=KEYS, how="inner", validate="1:1")
    if (
        rows.height != 30 * 49 * 200
        or part.filter(pl.col(TIME) < 60)["f09_main_last"].is_finite().any()
    ):
        raise ValueError("Incorrect lag support")
    result = {"start": start, "aligned": rows.height}
    for variant in ["main", "equal"]:
        d = (rows[f"f09_{variant}_last"] - rows["target"]).abs()
        d = d.filter(d.is_finite())
        result[variant + "_n"] = len(d)
        result[variant + "_mae"] = d.mean()
        result[variant + "_p99"] = d.quantile(0.99)
    return result


def intervals(
    z: np.ndarray, counts: np.ndarray, draws: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    point = z.sum(axis=(1, 2)) / counts.sum()
    boot = (z.reshape(len(z), -1) @ draws.T) / (draws @ counts.ravel())
    return point, boot


def bands(point: np.ndarray, boot: np.ndarray) -> np.ndarray:
    se = np.std(boot, axis=1, ddof=1)
    scale = np.maximum(se, 1e-14)
    m = np.max(abs(boot - point[:, None]) / scale[:, None], axis=0)
    return np.quantile(m, 0.95) * se


def load(start: int) -> dict:
    d = json.loads((ROOT / f"loss_{start}.json").read_text(encoding="utf8"))
    follow = json.loads((ROOT / f"follow_{start}.json").read_text(encoding="utf8"))
    if follow["baseline"] != d["baseline"]:
        raise ValueError("Changed baseline in follow-up screen")
    d["scores"].update(follow["scores"])
    ev = Evaluation(start)
    keys = sample(start).slice(ev.n).select(KEYS)
    for tag in ("refit", "compact"):
        saved = pl.read_parquet(ROOT / f"{tag}_{start}.parquet")
        if not keys.equals(saved.select(KEYS)):
            raise ValueError("CatBoost forecast alignment changed")
        refit = json.loads((ROOT / f"{tag}_{start}.json").read_text(encoding="utf8"))
        checked = score(ev, saved["prediction"].to_numpy())
        for k, v in checked.items():
            np.testing.assert_allclose(v, refit[k])
        d["scores"][tag] = refit
    return d


def tabulate() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    data = [load(s) for s in FOLDS]
    pl.DataFrame([proxy_check(s) for s in FOLDS]).write_csv(PUBLIC / "proxy.csv")
    names = list(data[0]["scores"])
    if not all(set(f["scores"]) == set(names) for f in data):
        raise ValueError("Missing predictions")
    records = [[f["scores"][k] for f in data] for k in names]
    counts = np.array([f["baseline"]["rows"] for f in data])
    n = counts.sum()
    raw = sum(f["baseline"]["loss"] for f in data) / n
    base = sum(f["baseline"]["center_loss"] for f in data) / n
    draws = resampling()
    daily = np.array([[v["daily"] for v in vs] for vs in records])
    np.testing.assert_allclose(daily.sum(axis=2), [[v["centered"] for v in vs] for vs in records])
    gains = np.array([[v["gains"] for v in vs] for vs in records])
    delta = daily - daily[names.index("control")]
    point, boot = intervals(delta, counts, draws)
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=1)
    vs_wide, wide_boot = intervals(daily, counts, draws)
    wl, wh = np.quantile(wide_boot, [0.025, 0.975], axis=1)
    main = [names.index(k) for k in PRIMARY]
    width = dict(zip(PRIMARY, bands(point[main], boot[main]), strict=True))
    out = []
    by_window = []
    segments = []
    for i, k in enumerate(names):
        vals = records[i]
        g = gains[i].sum() / n
        item = dict(
            design=k,
            rows=int(n),
            added=vals[0].get("added"),
            new_splits=sum(v["splits"] for v in vals) if "splits" in vals[0] else None,
            raw_mae=raw - g,
            raw_gain_vs_wide=g,
            centered_mae=base - vs_wide[i],
            vs_wide=vs_wide[i],
            wide_low=wl[i],
            wide_high=wh[i],
            vs_control=point[i],
            low=lo[i],
            high=hi[i],
            simultaneous_low=point[i] - width[k] if k in width else None,
            simultaneous_high=point[i] + width[k] if k in width else None,
            wins=int((delta[i].sum(axis=1) > 1e-10).sum()),
        )
        for j, s in enumerate(FOLDS):
            m = counts[j].sum()
            tail_n = data[j]["baseline"]["tail"]
            tail_gain = vals[j]["center_tail"]
            segments.append(
                dict(
                    design=k,
                    start=s,
                    tail_rows=tail_n,
                    other_rows=int(m - tail_n),
                    tail_gain=tail_gain / tail_n,
                    other_gain=(daily[i, j].sum() - tail_gain) / (m - tail_n),
                )
            )
            item[f"d{s}"] = delta[i, j].sum() / m
            by_window.append(
                dict(
                    design=k,
                    start=s,
                    rows=int(m),
                    wide_mae=data[j]["baseline"]["center_loss"] / m,
                    vs_wide=daily[i, j].sum() / m,
                    vs_control=item[f"d{s}"],
                    raw_vs_wide=gains[i, j].sum() / m,
                    tail_cut=data[j]["baseline"]["tail_cut"],
                )
            )
        for key in GROUPS:
            denom = sum(f["baseline"][key] for f in data)
            saved = sum(v["center_" + key] for v in vals)
            ctrl = sum(f["scores"]["control"]["center_" + key] for f in data)
            item[f"{key}_vs_control"] = (saved - ctrl) / denom
            item[f"{key}_vs_wide"] = saved / denom
        out.append(item)
    pl.DataFrame(out, infer_schema_length=None).sort("design").write_csv(PUBLIC / "scores.csv")
    pl.DataFrame(by_window).sort("design", "start").write_csv(PUBLIC / "windows.csv")
    pl.DataFrame(segments).sort("design", "start").write_csv(PUBLIC / "tails.csv")

    pairs = [(k, k[:2] + "_alt") for k in PRIMARY] + [
        ("03_main", "03_frozen"),
        ("09_pair", "09_equal"),
        ("11_main", "11_prior"),
        ("11_main", "11_long"),
        ("14_main", "14_proxy"),
        ("14_error", "14_return"),
        ("14_main", "14_error"),
        ("16_main", "16_returns"),
        ("16_main", "16_residual"),
        ("17_main", "17_small"),
        ("19_main", "19_returns"),
        ("20_main", "20_size"),
        ("25_main", "25_slow"),
        ("25_main", "25_frozen"),
        ("25_half", "25_direct"),
        ("21_main", "21_median"),
        ("21_main", "21_shape"),
        ("21_direction", "21_median"),
        ("paired", "21_main"),
        ("paired", "20_main"),
        ("compact", "refit"),
    ]
    contrasts = []
    for a, b in pairs:
        diff = daily[names.index(a)] - daily[names.index(b)]
        value, samples = intervals(diff[None], counts, draws)
        q = np.quantile(samples[0], [0.025, 0.975])
        contrasts.append(
            dict(
                candidate=a,
                reference=b,
                gain=value[0],
                low=q[0],
                high=q[1],
                wins=int((diff.sum(axis=1) > 1e-10).sum()),
                **{f"d{s}": diff[j].sum() / counts[j].sum() for j, s in enumerate(FOLDS)},
            )
        )
    pl.DataFrame(contrasts).write_csv(PUBLIC / "contrasts.csv")
    print(f"{n} scores per model, {len(names)} models, wide {raw:.9f}, centered {base:.9f}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        tabulate()
