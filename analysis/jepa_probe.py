"""Frozen, label-independent probes and the matured-surprise experiment for the raw grid."""

import argparse
import time
from copy import deepcopy

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from analysis.jepa_data import DAYS, FOLDS, OUT, TICKS, TRAIN, Panel
from analysis.jepa_models import D, Encoder, Predictor
from analysis.jepa_train import SEED, Trial

FIELDS = ("auction_delta", "book_delta", "logspread_delta", "wap_return")
TASKS = (
    "scratch",
    "future",
    "shuffle",
    "raw",
    "mid",
    "fast",
    "multi",
    "release",
    "placebo",
    "views",
    "masked",
    "relative",
)


def effective_rank(x: np.ndarray) -> tuple[float, float, float]:
    """Entropy effective rank of the covariance, top component share and RMS centered norm."""
    flat = x.reshape(-1, x.shape[-1])
    mu = flat.mean(0, dtype=np.float64)
    centered = (flat - mu).astype(np.float32)
    cov = centered.T @ centered / len(flat)
    ev = np.maximum(np.linalg.eigvalsh(cov.astype(float)), 0)
    if ev.sum() < 1e-12:
        return 0.0, 0.0, 0.0
    p = ev / ev.sum()
    return float(np.exp(-p @ np.log(p.clip(1e-15)))), float(p[-1]), float(np.sqrt(ev.sum()))


def moments(y: np.ndarray, support: np.ndarray, n: int) -> np.ndarray:
    """Stock by exact tick means from training only. Use pooled means for unseen cells."""
    a = y[:n]
    good = support[:n]
    count = good.sum(axis=0)[..., None]
    total = np.where(good[..., None], a, 0).sum(axis=0, dtype=np.float64)
    return np.where(count > 0, total / count.clip(1), total.sum((0, 1)) / count.sum()).astype(
        np.float32
    )


def ridge(x: np.ndarray, y: np.ndarray, xtest: np.ndarray, penalty: float = 0.01) -> np.ndarray:
    """Fit after removing stock-by-clock fixed effects. No held-out moments enter."""
    rms = np.sqrt((x * x).mean(axis=0, dtype=np.float64)).clip(1e-5).astype(np.float32)
    x = x / rms
    gram = x.T @ x
    beta = np.linalg.solve(gram.astype(float) + np.eye(x.shape[1]) * len(x) * penalty, x.T @ y)
    return (xtest / rms) @ beta.astype(np.float32)


def probe(a: np.ndarray, z: np.ndarray, econ: np.ndarray, ok: np.ndarray) -> list[dict]:
    current = econ[:, :-6]
    later = econ[:, 6:]
    changes = later - current
    changes[:, :, :, 2] = np.log1p(later[..., 2]) - np.log1p(current[..., 2])
    changes[..., 3] = 10000 * (later[..., 3] / current[..., 3] - 1)
    use = ok[:, :-6] & ok[:, 6:] & np.isfinite(changes).all(-1)
    y = changes - moments(changes, use, TRAIN)
    x = a[:, :-6] - moments(a[:, :-6], use, TRAIN)
    h = z[:, :-6] - moments(z[:, :-6], use, TRAIN)
    n = use[:TRAIN].sum()
    target = y[use]
    raw = x[use]
    both = np.concatenate([raw, h[use]], axis=1)
    p0 = ridge(raw[:n], target[:n], raw[n:])
    p1 = ridge(both[:n], target[:n], both[n:])
    ticks = np.where(use[TRAIN:])[1]
    rows = []
    for name, selected in (("all", ticks >= 0), ("release", (ticks >= 24) & (ticks < 30))):
        truth = target[n:][selected]
        base = np.sum((truth - p0[selected]) ** 2, axis=0, dtype=np.float64)
        aug = np.sum((truth - p1[selected]) ** 2, axis=0, dtype=np.float64)
        total = np.sum(truth**2, axis=0, dtype=np.float64)
        rows.extend(
            dict(
                slice=name,
                field=k,
                n=len(truth),
                null_sse=total[j],
                base_sse=base[j],
                state_sse=aug[j],
                increment=1 - aug[j] / base[j],
            )
            for j, k in enumerate(FIELDS)
        )
    return rows


def surprise(
    panel: Panel, forecast: np.ndarray, token: np.ndarray, econ: np.ndarray
) -> tuple[list[dict], list[dict]]:
    """Compare a prediction made 60 seconds ago with the observation that is now available."""
    valid = panel.ok.cpu().numpy()
    y = panel.yval.reshape(-1, TICKS, 200)[:, 6:]
    with np.errstate(invalid="ignore", divide="ignore"):
        price = np.abs(econ[:, 6:, :, 3] / econ[:, 5:-1, :, 3] - 1)
    actual = token[:, 6:]
    scores = {
        "latent_error": np.square(actual - forecast[:, :-6]).mean(-1),
        "latent_move": np.square(actual - token[:, :-6]).mean(-1),
        "last_move": price,
    }
    use = valid[:, 6:] & valid[:, :-6] & np.isfinite(price)
    out = []
    clock = []
    good = use[TRAIN:] & np.isfinite(y)
    large = np.abs(y) > 20
    axes = (0, 2)
    for key, score in scores.items():
        adjusted = np.log(score.clip(1e-10))
        adjusted = adjusted - moments(adjusted[..., None], use, TRAIN)[..., 0]
        for rule, v in [("level", score), ("relative", adjusted)]:
            cutoff = np.quantile(v[:TRAIN][use[:TRAIN]], 0.99)
            triggered = (v[TRAIN:] > cutoff) & good
            counts = np.column_stack(
                [
                    good.sum(axes),
                    (good & large).sum(axes),
                    triggered.sum(axes),
                    (triggered & large).sum(axes),
                ]
            )
            for k, (n, events, flagged, hits) in enumerate(counts, 6):
                clock.append(
                    dict(
                        start=panel.start,
                        second=k * 10,
                        signal=key,
                        transform=rule,
                        n=n,
                        events=events,
                        flagged=flagged,
                        hits=hits,
                    )
                )
            for phase, active in [
                ("all", np.arange(6, 55) >= 6),
                ("release", np.arange(6, 55) == 30),
                ("late", np.arange(6, 55) >= 49),
            ]:
                keep = good & active[None, :, None]
                risk = v[TRAIN:][keep]
                event = np.abs(y[keep]) > 20
                alert = risk > cutoff
                out.append(
                    dict(
                        start=panel.start,
                        signal=key,
                        transform=rule,
                        phase=phase,
                        n=len(risk),
                        rate=event.mean(),
                        auc=roc_auc_score(event, risk),
                        ap=average_precision_score(event, risk),
                        flagged=alert.sum(),
                        hits=event[alert].sum(),
                        cutoff=cutoff,
                    )
                )
    return out, clock


def history_features(econ: np.ndarray) -> np.ndarray:
    """Current economic state plus sparse lags spanning the TCN's 15 ticks, reset daily."""
    v = econ.copy()
    v[..., 2] = np.log1p(v[..., 2])
    v[:, 0, :, 3] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        v[:, 1:, :, 3] = 10000 * (econ[:, 1:, :, 3] / econ[:, :-1, :, 3] - 1)
    blocks = []
    for lag in (0, 1, 3, 6, 13):
        a = np.full_like(v, np.nan)
        a[:, lag:] = v[:, : v.shape[1] - lag]
        missing = ~np.isfinite(a)
        blocks.extend([np.where(missing, 0, a), missing])
    return np.concatenate(blocks, axis=-1)


def frozen(
    panel: Panel, econ: np.ndarray, task: str, history: np.ndarray | None = None
) -> tuple[list[dict], dict]:
    torch.manual_seed(SEED)
    encoder = Encoder("tcn", panel.width)
    teacher = deepcopy(encoder.stem)
    pred = Predictor()
    folder = OUT / str(panel.start) / str(SEED)
    name = Trial("tcn", task).name
    if task != "scratch":
        state = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        encoder.load_state_dict(state["encoder"])
        teacher.load_state_dict(state["teacher"])
        pred.load_state_dict(state["predictor"])
    encoder.eval()
    z = np.empty((DAYS, TICKS, 200, D), dtype=np.float32)
    check = history is None and task in ("future", "shuffle", "multi")
    if check:
        token = np.empty_like(z)
        forecasts = np.empty_like(z)
        horizon = torch.full((TICKS,), 6)
    with torch.inference_mode():
        for day in range(DAYS):
            x, c, ok = panel.day(day)
            h, _ = encoder(x, c, ok, panel.graph)
            z[day] = h.numpy()
            if check:
                token[day] = teacher(x, c).numpy()
                forecasts[day] = pred(h, horizon).numpy()
    valid = panel.ok.numpy()
    a = panel.x.numpy().astype(np.float32)
    if history is not None:
        rows = probe(np.concatenate([a, history], axis=-1), z, econ, valid)
        return [dict(start=panel.start, task=task, **r) for r in rows], {}
    held = z[TRAIN:]
    mu = moments(z, valid, TRAIN)
    rank, top, scale = effective_rank(held)
    residual_rank, _, within = effective_rank(held - mu)
    training_rank, _, _ = effective_rank(z[:TRAIN][valid[:TRAIN]])
    stats = dict(
        start=panel.start,
        task=task,
        rank=rank,
        top_share=top,
        rms=scale,
        train_rank=training_rank,
        residual_rank=residual_rank,
        within_rms=within,
    )
    if check:
        m = valid[TRAIN:, 6:] & valid[TRAIN:, :-6]
        future = token[TRAIN:, 6:][m]
        mse = np.square(future - forecasts[TRAIN:, :-6][m]).mean()
        persistence = np.square(future - token[TRAIN:, :-6][m]).mean()
        stats.update(
            teacher_mse=float(mse),
            persistence=float(persistence),
            skill=float(1 - mse / persistence),
        )
        if task == "future":
            scores, clock = surprise(panel, forecasts, token, econ)
            pl.DataFrame(scores).write_csv(folder / "surprise.csv")
            pl.DataFrame(clock).write_csv(folder / "clock.csv")
    rows = probe(a, z, econ, valid)
    return [dict(start=panel.start, task=task, **r) for r in rows], stats


def study(start: int, wait: bool, history: bool = False) -> None:
    folder = OUT / str(start) / str(SEED)
    if (folder / ("history.csv" if history else "geometry.csv")).exists():
        return
    while wait and not (folder / "13_tcn_relative.json").exists():
        time.sleep(12)
    panel = Panel(start, 13, "cpu")
    rows = []
    metrics = []
    econ = panel.economic()
    if history:
        inputs = history_features(econ)
        for task in ("scratch", "future", "raw", "shuffle", "multi", "views"):
            tab, _ = frozen(panel, econ, task, inputs)
            rows.extend(tab)
            print(start, task, "history", flush=True)
        pl.DataFrame(rows).write_csv(folder / "history.csv")
        return
    for task in TASKS:
        tab, summary = frozen(panel, econ, task)
        rows.extend(tab)
        metrics.append(summary)
        print(start, task, round(summary["rank"], 2), flush=True)
    pl.DataFrame(rows).write_csv(folder / "probes.csv")
    pl.DataFrame(metrics, infer_schema_length=None).write_csv(folder / "geometry.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--history", action="store_true")
    parser.add_argument("--starts", nargs="+", type=int, default=FOLDS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        for s in args.starts:
            study(s, args.wait, args.history)
