"""Training-only rankings with explicitly scoped linear, MLP and tree measurements."""

import time

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from catboost import CatBoostRegressor, Pool
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from torch import nn  # ty: ignore[import-not-found]

from analysis.selection_data import FAMILY, IDS, NOM, ORIGINS, Data, standard


def order(values: np.ndarray) -> np.ndarray:
    return rankdata(values) / len(values)


def linear_view(data: Data, rows: np.ndarray) -> np.ndarray:
    x = data.get(rows)
    # Avoid treating arbitrary category numbers as distances. Frequency aliases remain possible.
    for j in IDS[NOM]:
        c = x[:, j].astype(int)
        x[:, j] = np.log1p(np.bincount(c)[c])
    return standard(np.nan_to_num(x)).clip(-6, 6)


def elastic(gram: np.ndarray, xy: np.ndarray, penalty: float) -> np.ndarray:
    """Proximal gradient with Nesterov acceleration for a standardized elastic net."""
    beta = np.zeros(len(xy))
    v = beta.copy()
    step = 1 / (abs(gram).sum(0).max() + 0.1)
    for i in range(300):
        z = v - step * (gram @ v - xy + 0.1 * v)
        nxt = np.sign(z) * np.maximum(abs(z) - step * penalty, 0)
        v = nxt + i / (i + 3) * (nxt - beta)
        beta = nxt
    return beta


def mlp(x: np.ndarray, y: np.ndarray) -> dict:
    torch.manual_seed(2026)
    a = torch.tensor(x, dtype=torch.float32)
    yy = torch.tensor(y, dtype=torch.float32)
    gate = nn.Parameter(torch.zeros(x.shape[1]))
    net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.GELU(), nn.Linear(48, 1))
    opt = torch.optim.AdamW([gate, *net.parameters()], lr=0.003)
    for _ in range(5):
        for ii in torch.randperm(len(y)).split(2048):
            opt.zero_grad()
            pred = net(a[ii] * gate.sigmoid()).flatten()
            loss = nn.functional.huber_loss(pred, yy[ii], delta=6.0) + 0.05 * gate.sigmoid().mean()
            loss.backward()
            opt.step()
    sample = a[::12].detach()
    grads = []
    for t in range(1, 9):
        v = (sample * t / 8).requires_grad_(True)
        loss = net(v * gate.detach().sigmoid()).sum()
        grads.append(torch.autograd.grad(loss, v)[0])
    avg = (sample * torch.stack(grads).mean(0)).abs().mean(0)
    return dict(
        neural=avg.numpy(),
        gradient=grads[-1].abs().mean(0).numpy(),
        gate=gate.detach().sigmoid().numpy(),
    )


def inference(day: np.ndarray) -> dict:
    """Wild sign block reference for zero mean score, and historical resampling stability."""
    rng = np.random.default_rng(617)
    z = day.reshape(24, 5, -1).mean(1)
    norm = np.sqrt((z * z).sum(0)).clip(1e-7)
    t = abs(z.sum(0)) / norm
    sim = abs(rng.choice([-1.0, 1.0], size=(4096, 24)) @ z) / norm
    p = (1 + (sim >= t).sum(0)) / 4097
    adj = (1 + (sim.max(1)[:, None] >= t).sum(0)) / 4097
    idx = p.argsort()
    bh = np.zeros_like(p)
    bh[idx] = np.minimum.accumulate((p[idx] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    draws = abs(rng.multinomial(24, np.ones(24) / 24, 256) @ z)
    freq = np.zeros(len(p))
    np.add.at(freq, np.argpartition(-draws, 99, axis=1)[:, :100].ravel(), 1 / 256)
    return dict(
        p=p,
        adjusted=adj,
        bh=bh,
        frequency=freq,
        stable=abs(day.mean(0)) * freq,
        sign_score=day.mean(0),
    )


def structure(data: Data, x: np.ndarray, y: np.ndarray, mi: np.ndarray) -> dict:
    corr = (x.T @ x / len(x)).astype(float)
    diag = np.sqrt(corr.diagonal().clip(1e-10))
    rho = np.clip(abs(corr / diag[:, None] / diag[None, :]), 0, 1)
    np.fill_diagonal(rho, 0)
    ix = rho.argmax(1)
    cl = np.full(len(x.T), -1, int)
    for j in IDS:
        if cl[j] < 0:
            cl[(rho[j] >= 0.95) & (cl < 0)] = j
        if cl[j] < 0:
            cl[j] = j
    # Max relevance minus mean squared linear dependence, on a common rank scale.
    base = order(mi)
    score = base.copy()
    redundant = np.zeros(len(base))
    ranks = np.zeros(len(base))
    for i in range(250):
        j = int(np.argmax(score))
        ranks[j] = len(base) - i
        redundant += rho[j] ** 2
        score = base - 2 * redundant / (i + 1)
        score[ranks != 0] = -np.inf
    ranks[ranks == 0] = score[ranks == 0]
    fit = data.tr
    sign = np.sign(y)
    tick = (data.d[fit] - data.s + 120) * 55 + data.t[fit]
    _, first = np.unique(tick, return_index=True)
    n = np.diff(np.r_[first, len(sign)])
    diff = sign - np.repeat(np.add.reduceat(sign, first) / n, n)
    days = np.add.reduceat(x * diff[:, None], first[::4], axis=0) / n.reshape(-1, 4).sum(1)[:, None]
    stats = inference(days)
    blocks = days.reshape(4, 30, -1).mean(1)
    np.save(data.out / "blocks.npy", blocks)
    # Match a historical out-of-fold forecast, never the current training model's residuals.
    resid = y - data.frame["baseline"].to_numpy()[fit]
    xy = x.T @ y.clip(-12, 12) / len(x)
    beta = elastic(corr, xy, 0.01)
    beta2 = elastic(corr, xy, 0.05)
    np.save(data.out / "correlation.npy", rho.astype(np.float32))
    return dict(
        near=rho.max(1),
        neighbor=ix,
        cluster=cl,
        mrmr=ranks,
        elastic=abs(beta),
        strong=abs(beta2),
        residual=abs(x.T @ np.sign(resid)) / len(x),
        robust=abs(x.T @ np.sign(y)) / len(x),
        uncapped=abs(x.T @ y) / len(x),
        **stats,
    )


def tree_model(x: np.ndarray, y: np.ndarray, cat: np.ndarray, depth: int = 5) -> CatBoostRegressor:
    model = CatBoostRegressor(
        iterations=80,
        depth=depth,
        learning_rate=0.1,
        loss_function="MAE",
        random_seed=2026,
        thread_count=4,
        verbose=False,
        l2_leaf_reg=5,
        one_hot_max_size=32,
        allow_writing_files=False,
    )
    model.fit(Pool(x, label=y, cat_features=cat.tolist(), thread_count=4))
    return model


def importance(data: Data, states: np.ndarray, y: np.ndarray) -> dict:
    rng = np.random.default_rng(71)
    fit = rng.random(len(y)) < 0.5
    a = states[:, : len(y)][:, fit].T.astype(np.int32, order="F")
    model = tree_model(a, y[fit], IDS[NOM])
    measured = Pool(a[::40], label=y[fit][::40], cat_features=IDS[NOM].tolist(), thread_count=4)
    loss = model.get_feature_importance(measured, type="LossFunctionChange", thread_count=4)
    shap = abs(
        model.get_feature_importance(measured, type="ShapValues", thread_count=4)[:, :-1]
    ).mean(0)
    imp = model.get_feature_importance(type="PredictionValuesChange", thread_count=4)
    top = np.argsort(-imp)[:100]
    mini = tree_model(a[:, top], y[fit], np.flatnonzero(NOM[top]))
    # Historical-only permutations. Use the other half of stocks at each sampled tick.
    pos = np.flatnonzero(~fit)
    b = states[top, : len(y)][:, pos].T.astype(np.int32)
    actual = y[pos]
    tick = data.ids[data.tr[pos]] // 200
    rng = np.random.default_rng(114)

    def shuffle(labels: np.ndarray) -> np.ndarray:
        source = np.lexsort((rng.random(len(labels)), labels))
        v = np.empty(len(labels), int)
        v[labels.argsort(kind="stable")] = source
        return v

    perm = shuffle(tick)

    def err(v: np.ndarray) -> float:
        return float(np.mean(abs(mini.predict(v, thread_count=4) - actual)))

    base = err(b)
    rows = []
    for family in np.unique(FAMILY[top]):
        idx = np.flatnonzero(FAMILY[top] == family)
        moved = b.copy()
        moved[:, idx] = b[perm][:, idx]
        rows.append(
            dict(start=data.s, family=family, k=len(idx), base=base, increase=err(moved) - base)
        )
    pl.DataFrame(rows).write_csv(data.out / "permutation.csv")
    simple = np.full(len(IDS), np.nan)
    cond = simple.copy()
    for i, j in enumerate(top[:18]):
        moved = b.copy()
        moved[:, i] = b[perm, i]
        simple[j] = err(moved) - base
        other = 1 if i == 0 else 0
        shuffled = shuffle(tick * 20 + b[:, other])
        moved[:, i] = b[shuffled, i]
        cond[j] = err(moved) - base
    return dict(tree=imp, loss_change=loss, shap=shap, permutation=simple, conditional=cond)


def run(data: Data) -> None:
    if (data.out / "ranks.csv").exists():
        return
    while not (data.out / "scores.csv").exists():
        time.sleep(5)
    tic = time.perf_counter()
    frame = pl.read_csv(data.out / "inventory.csv")
    scores = pl.read_csv(data.out / "scores.csv", infer_schema_length=None)
    x = linear_view(data, data.tr)
    y = data.y[data.tr]
    print(data.s, "linear", x.shape, flush=True)
    result = structure(data, x, y, scores["mi"].to_numpy())
    print(data.s, "gates", flush=True)
    result.update(mlp(x, y))
    del x
    states = np.load(data.out / "states.npy", mmap_mode="r")
    print(data.s, "tree", flush=True)
    result.update(importance(data, states, y))
    frame.hstack(scores.drop("id")).hstack(pl.DataFrame(result)).write_csv(data.out / "ranks.csv")
    print(data.s, "ranked", round(time.perf_counter() - tic, 1), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    with threadpool_limits(limits=3, user_api="blas"):
        for s in ORIGINS:
            run(Data(s))
