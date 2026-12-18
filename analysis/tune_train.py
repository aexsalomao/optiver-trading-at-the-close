"""Chronological hyperparameter screening with complete batches, no random validation."""

import argparse
import gc
import json
import math
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.index_grid import HISTORY
from analysis.neural_models import MODELS
from analysis.neural_panels import graph
from analysis.optiver_catboost import write_json
from analysis.synthetic_index import DATA, TIME
from analysis.tune_models import PROFILES, TunedNet
from analysis.tune_panels import FOLDS, ROOT

SCORE = ROOT / "scores"
SEEDS = (2026, 2027, 2028)
BATCH = 40


def checkpoints(c):
    return sorted({2, 4, c.epochs})


def rate(c, step, total):
    """An 8% linear warm-up, then linear or half-cosine annealing."""
    if c.schedule not in ("cosine", "linear"):
        raise ValueError(c.schedule)
    progress = step / max(total - 1, 1)
    if progress < 0.08:
        return c.peak * (0.1 + 0.9 * progress / 0.08)
    x = (progress - 0.08) / 0.92
    decay = 1 - x if c.schedule == "linear" else 0.5 * (1 + math.cos(math.pi * x))
    return c.peak * (0.02 + 0.98 * decay)


def clock_batches(ids, seed, epochs, group=BATCH):
    """Shuffle training snapshots as units. Missing targets never become training rows."""
    clock = ids // 200
    counts = np.bincount(clock, minlength=HISTORY)
    assert len(counts) == HISTORY and np.all(np.diff(clock) >= 0)
    offset = np.r_[0, counts.cumsum()]
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        order = rng.permutation(HISTORY)
        for start in range(0, HISTORY, group):
            snaps = order[start : start + group]
            lengths = counts[snaps]
            local = np.repeat(np.arange(len(snaps)), lengths)
            prefix = np.r_[0, lengths.cumsum()]
            rows = offset[snaps[local]] + np.arange(prefix[-1]) - prefix[local]
            if rows.size:
                yield rows, snaps, local


class StudyPanel:
    def __init__(self, start, variant="full", device="cuda"):
        self.start, self.variant, self.device = start, variant, device
        path = ROOT / str(start)
        meta = json.loads((path / "ready.json").read_text())
        self.n = n = meta["n"]
        self.data = pl.read_parquet(path / "data.parquet")
        self.ids = np.load(path / "ids.npy")
        self.y = self.data["target"].to_numpy()
        self.weights = self.data["index_weight"].to_numpy()[n:].reshape(-1, 200)
        self.wt = self.data["train_weight"].to_numpy()[:n]
        assert np.isfinite(self.wt).all() and np.isfinite(self.y[:n]).all()
        assert np.all(self.ids[:n] < HISTORY * 200)
        assert np.array_equal(self.ids[n:], np.arange(HISTORY * 200, (HISTORY + 1650) * 200))
        assert np.allclose(self.weights.sum(1), 1.0)
        parts = meta["parts"][: 2 if variant == "clean" else 3]
        mask = [j for p in parts for j in p["masks"]]
        self.nvalue = parts[-1]["values"]
        self.ncat = parts[-1]["categories"]
        self.dims = (
            parts[0]["values"] + len(parts[0]["masks"]),
            self.nvalue + len(mask),
            self.ncat,
            parts[-1]["levels"],
        )
        self.cut = parts[0]["values"]
        self.first = len(parts[0]["masks"])
        self.mask = self.tensor(np.asarray(mask, dtype=np.int64))
        self.raw = np.load(path / "x.npy", mmap_mode="c")[:, : self.nvalue]
        self.codes = np.load(path / "c.npy", mmap_mode="c")[:, : self.ncat]
        raw = (
            pl.scan_parquet(DATA / "snapshots.parquet")
            .filter(pl.col("date_id").is_between(start - 120, start - 1))
            .select("date_id", TIME, "stock_id", "wap_return_10s")
            .collect()
        )
        pos = (
            (raw["date_id"].to_numpy() - start + 120) * 55 + raw[TIME].to_numpy() // 10
        ) * 200 + raw["stock_id"].to_numpy()
        r = np.full((HISTORY, 200), np.nan)
        r.flat[pos] = raw["wap_return_10s"].to_numpy()
        edges, strength = graph(r, max(p.degree for p in PROFILES.values()))
        self.state = SimpleNamespace(
            ctx=self.tensor(np.load(path / "context.npy")).float(),
            edges=self.tensor(edges),
            strength=self.tensor(strength).float(),
        )
        self.slots = self.tensor(self.ids)
        self.target = self.tensor(self.y[:n].astype(np.float32))
        self.weight = self.tensor(self.wt.astype(np.float32))
        self.x = self.tensor(self.raw[:n])
        self.c = self.tensor(self.codes[:n])
        self.orders = {}

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def batches(self, seed, epochs):
        if seed not in self.orders or self.orders[seed][0] < epochs:
            self.orders.clear()
            self.orders[seed] = (
                epochs,
                [
                    tuple(self.tensor(a) for a in batch)
                    for batch in clock_batches(self.ids[: self.n], seed, epochs)
                ],
            )
        return self.orders[seed][1][: epochs * math.ceil(HISTORY / BATCH)]

    def forward(self, model, rows, clock, local, valid=False):
        if valid:
            x, c = self.tensor(self.raw[rows]), self.tensor(self.codes[rows])
        else:
            x, c = self.x[rows], self.c[rows]
        missing = torch.isnan(x.index_select(1, self.mask)).to(x.dtype)
        x = x.nan_to_num()
        values = torch.cat(
            [
                x[:, : self.cut],
                missing[:, : self.first],
                x[:, self.cut :],
                missing[:, self.first :],
            ],
            1,
        )
        return model(self.state, values, c, self.slots[rows], clock, local)

    def predict(self, model):
        result = []
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for t in range(0, 1650, BATCH):
                stop = min(1650, t + BATCH)
                rows = slice(self.n + 200 * t, self.n + 200 * stop)
                clocks = torch.arange(t + HISTORY, stop + HISTORY, device=self.device)
                local = torch.arange(stop - t, device=self.device).repeat_interleave(200)
                result.append(self.forward(model, rows, clocks, local, valid=True))
        raw = torch.cat(result).cpu().numpy().reshape(-1, 200)
        out = (raw - (raw * self.weights).sum(1, keepdims=True)).ravel().astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite forecasts")
        return out


def tag(start, variant, kind, code, seed):
    return f"{start}_{variant}_{kind}_{code}_{seed}"


def train(panel, kind, code, seed, max_epoch=None, *, output=SCORE, objective=None):
    name = tag(panel.start, panel.variant, kind, code, seed)
    path = output / f"{name}.json"
    c = PROFILES[code]
    epochs = max_epoch or c.epochs
    marks = [epochs] if max_epoch else checkpoints(c)
    if path.exists():
        done = json.loads(path.read_text())
        if all(str(k) in done["mae"] for k in marks):
            return
        raise ValueError("An incomplete run has a conflicting checkpoint")
    torch.manual_seed(seed)
    net = TunedNet(kind, c, *panel.dims).cuda()
    groups = [
        dict(
            params=[p for p in net.parameters() if (p.ndim >= 2) == decay],
            weight_decay=c.decay if decay else 0.0,
        )
        for decay in (True, False)
    ]
    optimizer = torch.optim.AdamW(groups, lr=c.peak, fused=True)
    batches = panel.batches(seed, max(z.epochs for z in PROFILES.values()))
    per_epoch = len(batches) // max(z.epochs for z in PROFILES.values())
    total = c.epochs * per_epoch
    schedule = None
    if c.schedule == "onecycle":
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=c.peak,
            total_steps=total,
            pct_start=0.12,
            div_factor=10,
            final_div_factor=10,
            cycle_momentum=False,
        )
    torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    scores = {}
    for epoch in range(1, epochs + 1):
        net.train()
        for i in range((epoch - 1) * per_epoch, epoch * per_epoch):
            rows, clock, local = batches[i]
            if schedule is None:
                lr = rate(c, i, total)
                for group in optimizer.param_groups:
                    group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = panel.forward(net, rows, clock, local)
                r = pred - panel.target[rows]
                errors = r.abs() if objective is None else objective(r)
                loss = (errors * panel.weight[rows]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            if schedule:
                schedule.step()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        if epoch in marks:
            yhat = panel.predict(net)
            np.save(output / f"{name}_{epoch}.npy", yhat)
            scores[epoch] = float(np.nanmean(abs(panel.y[panel.n :] - yhat)))
            print(name, epoch, round(scores[epoch], 7), round(perf_counter() - t0, 1), flush=True)
    write_json(
        path,
        dict(
            n=panel.n,
            valid=int(np.isfinite(panel.y[panel.n :]).sum()),
            mae=scores,
            steps=epochs * per_epoch,
            parameters=sum(p.numel() for p in net.parameters()),
            seconds=perf_counter() - t0,
            gpu_mb=torch.cuda.max_memory_allocated() / 1e6,
        ),
    )


def wait_for(start):
    while not (ROOT / str(start) / "ready.json").is_file():
        sleep(15)


def screen(starts, variant):
    for start in starts:
        wait_for(start)
        panel = StudyPanel(start, variant)
        print("loaded", start, variant, panel.n, panel.dims, flush=True)
        for code in PROFILES:
            for kind in MODELS:
                train(panel, kind, code, SEEDS[0])
        del panel
        gc.collect()
        torch.cuda.empty_cache()


def setup():
    SCORE.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", type=int, nargs="+", default=FOLDS)
    parser.add_argument("--variant", choices=["full", "clean"], default="full")
    args = parser.parse_args()
    setup()
    screen(args.starts, args.variant)
