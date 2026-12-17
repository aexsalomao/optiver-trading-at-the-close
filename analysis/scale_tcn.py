"""Train the 15-tick causal TCN at matched row counts and evaluate epoch checkpoints."""

import argparse
import gc
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch  # ty: ignore[import-not-found]

from analysis.neural_models import AuctionNet
from analysis.optiver_catboost import write_json
from analysis.scale_data import ARMS, FINAL, FOLDS, ROOT
from analysis.scale_features import CONTEXT
from analysis.scale_normalize import SIZES, context, encoded, stabilize
from analysis.scale_train import MODELS, Panel, record

BATCH = 8192
STEPS = (1, 2, 3, 5, 8, 12, 16)
SEEDS = (2026, 2027, 2028)


def fit_norm(p, fit):
    size = np.array([p.cols.index(k) for k in sorted(SIZES)])
    channel = np.array([p.cols.index(k) for k in CONTEXT])
    n = np.zeros(len(p.cols))
    s = n.copy()
    ss = n.copy()
    for offset in range(0, len(fit), 65536):
        x = stabilize(p.x[fit[offset : offset + 65536]], size).astype(np.float64)
        good = np.isfinite(x)
        x[~good] = 0
        n += good.sum(axis=0)
        s += x.sum(axis=0)
        ss += (x * x).sum(axis=0)
    mean = s / n.clip(min=1)
    std = np.sqrt((ss / n.clip(min=1) - mean**2).clip(min=1e-12))
    return dict(mean=mean, std=std, mask=np.flatnonzero(n < len(fit)), size=size, channel=channel)


def tensors(p, fit, test, wt, norm):
    rows = np.r_[fit, test]
    numeric = len(p.cols) + len(norm["mask"])
    device = "cuda"
    x = torch.empty((len(rows), numeric), device=device, dtype=torch.float16)
    ids = p.ids[rows]
    # Context includes all visible quotes, even those without a label.
    base = (ids.min() // 11000) * 11000
    end = ((ids.max() // 11000) + 1) * 11000
    first, last = np.searchsorted(p.ids, [base, end])
    ctx = np.zeros((end - base, 15), dtype=np.float32)
    for off in range(0, len(rows), 65536):
        sl = slice(off, off + 65536)
        x[sl] = torch.from_numpy(encoded(p.x[rows[sl]], norm))
    for off in range(first, last, 131072):
        sl = slice(off, min(last, off + 131072))
        ctx[p.ids[sl] - base] = context(p.x[sl][:, norm["channel"]], norm)
    return SimpleNamespace(
        x=x,
        numeric=numeric,
        ids=torch.tensor(ids - base, device=device),
        ctx=torch.tensor(ctx.reshape(-1, 200, 15), device=device),
        y=torch.tensor(p.y[fit], dtype=torch.float32, device=device),
        wt=torch.tensor(wt, device=device),
    )


def lr(epoch, fraction):
    # Identical optimization trajectory for a given prefix, including the final refit.
    if epoch == 1:
        return 0.001 * min(1.0, 0.1 + 3 * fraction)
    return 0.001 * (0.5 ** ((epoch - 1) // 4))


def train(p, start, arm, seed, batch, n, test, epochs, steps):
    prefix = f"tcn{seed}_{start}_{arm}"
    begin = perf_counter()
    torch.manual_seed(seed)
    model = AuctionNet("tcn", batch.numeric, batch.numeric, 0, 1).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    # T4 accelerators support FP16 but lack native BF16.
    half = torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float16 if half else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=half, init_scale=1024)
    loss = {}
    valid = torch.arange(n, n + len(test), device="cuda").split(BATCH)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, device="cuda")
        for j, rows in enumerate(order.split(BATCH)):
            optimizer.param_groups[0]["lr"] = lr(epoch, j * BATCH / n)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                pred = model(batch, rows, None, None)
                err = (pred - batch.y[rows]).abs()
                objective = (err * batch.wt[rows]).mean()
            scaler.scale(objective).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        if epoch in steps and start != FINAL:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                pred = torch.cat([model(batch, r, None, None) for r in valid]).cpu().numpy()
            loss[epoch] = record(p, test, pred, start, prefix, epoch)
        if not torch.isfinite(objective):
            raise ValueError("nonfinite loss")
    if start == FINAL:
        torch.save(model.cpu().state_dict(), MODELS / f"tcn_{seed}.pt")
    elapsed = perf_counter() - begin
    write_json(ROOT / f"{prefix}.json", dict(n=n, seconds=elapsed, steps=epochs, loss=loss))
    print("done", prefix, round(elapsed, 1), "s", flush=True)


def fit(p, start, arm, seeds, epochs):
    remaining = [
        s for s in seeds if start == FINAL or not (ROOT / f"tcn{s}_{start}_{arm}.json").exists()
    ]
    if not remaining:
        return
    fit_rows, test, wt = p.split(start, arm)
    print("preparing TCN", start, arm, len(fit_rows), flush=True)
    norm = fit_norm(p, fit_rows)
    batch = tensors(p, fit_rows, test, wt, norm)
    if start == FINAL:
        np.savez(MODELS / "norm.npz", **norm, cols=np.asarray(p.cols), basket=basket_for_final())
    for seed in remaining:
        train(p, start, arm, seed, batch, len(fit_rows), test, epochs, STEPS)


def basket_for_final():
    from analysis.scale_data import basket

    return basket(FINAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=["control", "all", *list(ARMS)[:-2]])
    parser.add_argument("--starts", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    MODELS.mkdir(exist_ok=True)
    panel = Panel()
    for arm in args.arms:
        for start in args.starts:
            fit(
                panel,
                start,
                arm,
                args.seeds or (SEEDS if arm == "all" else SEEDS[:1]),
                args.epochs or (STEPS[-1] if arm == "all" else 5),
            )
            gc.collect()
            torch.cuda.empty_cache()
