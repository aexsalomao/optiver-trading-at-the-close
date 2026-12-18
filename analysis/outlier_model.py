"""Controlled shallow-network ablations, all rows, identical initialization and minibatches."""

import numpy as np
import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]

from analysis.index_screen import center
from analysis.outlier_common import BASE

BATCH = 8192
EPOCHS = 3
EXTRA = 48


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stock = nn.Embedding(200, 8)
        self.model = nn.Sequential(
            nn.Linear(2 * len(BASE) + EXTRA + 8, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(96, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )

    def forward(self, x, stock):
        return self.model(torch.cat([x, self.stock(stock)], 1)).flatten().float()


def loss(residual, kind, delta):
    r = residual / delta
    if kind == "huber":
        return (
            torch.nn.functional.huber_loss(
                residual, torch.zeros_like(residual), reduction="none", delta=delta
            )
            / delta
        )
    if kind == "pseudo":
        return delta * (torch.sqrt(1 + r * r) - 1)
    if kind == "logcosh":
        return delta * (torch.logaddexp(r, -r) - np.log(2))
    if kind == "student":
        return delta * torch.log1p(r * r)
    if kind != "mae":
        raise KeyError(kind)
    return residual.abs()


def gpu(x):
    return torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device="cuda")


def standardized(x, n):
    valid = x[:n].isfinite()
    count = valid.sum(0).clamp_min(1)
    mu = x[:n].nan_to_num().sum(0) / count
    diff = (x - mu).nan_to_num()
    sd = ((diff[:n] * diff[:n]).sum(0) / count).sqrt().clamp_min(1e-6)
    return diff / sd


def train_quantiles(x, n, levels):
    result = []
    # Sort in chunks to avoid the GPU workspace of a full wide sort.
    for values in x.split(4, dim=1):
        a = values[:n].T.contiguous()
        support = a.isfinite().sum(1)
        order = a.nan_to_num(nan=torch.inf).sort(1).values
        rank = (gpu(levels)[:, None] * (support - 1).clamp_min(0)).round().long()
        result.append(order.gather(1, rank.T).T.nan_to_num(posinf=0))
    return torch.cat(result, 1)


class Trial:
    def __init__(self, z, seed):
        self.z = z
        self.seed = seed
        self.n = n = len(z.tr)
        self.out = z.path / f"screen_{seed}"
        self.out.mkdir(exist_ok=True)
        self.x = gpu(z.x[z.keep])
        self.x[:, 0] = 0
        self.std = standardized(self.x, n)
        self.rawmask = self.x.isnan().float()
        self.stock = torch.as_tensor(z.i[z.keep], device="cuda", dtype=torch.long)
        self.y = gpu(z.y[z.tr])
        self.w = gpu(z.w)
        self.mass = z.mass[z.va]
        self.yval = z.y[z.va]
        rng = np.random.default_rng(seed)
        self.batches = [
            b
            for _ in range(EPOCHS)
            for b in torch.as_tensor(rng.permutation(n), device="cuda").split(BATCH)
        ]
        self.design = torch.zeros(
            (len(self.x), 2 * len(BASE) + EXTRA), device="cuda", dtype=torch.float32
        )
        self.design[:, len(BASE) : 2 * len(BASE)] = self.rawmask

    def store(self, name, p):
        if not np.isfinite(p).all():
            raise ValueError(name)
        path = self.out / f"{name}.npy"
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, p.astype(np.float32))
        tmp.replace(path)
        print(self.z.s, self.seed, name, round(np.nanmean(abs(p - self.yval)), 7), flush=True)
        return p

    def trial(self, name, x=None, extra=None, y=None, w=None, kind="mae", delta=1.0):
        path = self.out / f"{name}.npy"
        if path.exists():
            return np.load(path)
        torch.manual_seed(self.seed)
        model = Net().cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01, fused=True)
        plan = torch.optim.lr_scheduler.OneCycleLR(
            opt, 0.003, total_steps=len(self.batches), pct_start=0.12, cycle_momentum=False
        )
        self.design[:, : len(BASE)] = self.std if x is None else x
        self.design[:, 2 * len(BASE) :] = 0
        if extra is not None:
            assert extra.shape[1] <= EXTRA
            self.design[:, 2 * len(BASE) : 2 * len(BASE) + extra.shape[1]] = extra.nan_to_num()
        target = self.y if y is None else gpu(y)
        weights = self.w if w is None else gpu(w / w.mean())
        for block in self.batches:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                residual = model(self.design[block], self.stock[block]) - target[block]
            obj = (loss(residual, kind, delta) * weights[block]).mean()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            preds = [
                model(a, b)
                for a, b in zip(
                    self.design[self.n :].split(32768),
                    self.stock[self.n :].split(32768),
                    strict=True,
                )
            ]
        p = center(torch.cat(preds).cpu().numpy(), self.mass)
        return self.store(name, p)
