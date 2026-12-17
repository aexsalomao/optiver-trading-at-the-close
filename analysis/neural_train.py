"""Train the Optiver neural models on fixed chronological folds with per-fit checkpoints."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.index_grid import HISTORY
from analysis.index_screen import sample
from analysis.neural_extras import ROOT
from analysis.neural_models import ABLATIONS, MODELS, AuctionNet
from analysis.neural_panels import FIT
from analysis.optiver_catboost import write_json, write_parquet
from analysis.synthetic_index import FOLDS, KEYS

SEEDS = (2026, 2027, 2028)
EPOCHS = 5
BATCH = 100
DEVICE = "cuda"


def designs():
    for seed in SEEDS:
        for variant in ("clean", "all"):
            for kind in MODELS:
                yield kind, variant, seed
        if seed == SEEDS[0]:
            yield "mlp", "wide", seed
            for kind in ABLATIONS:
                yield kind, "all", seed


class Panel:
    def __init__(self, start: int):
        directory = ROOT / str(start)
        self.start = start
        self.meta = json.loads((directory / "ready.json").read_text("utf8"))
        self.data = sample(start)
        ids = np.load(directory / "ids.npy")
        self.ids = torch.as_tensor(ids, device=DEVICE)
        self.clock = ids[:FIT] // 200
        self.offset = np.r_[0, np.cumsum(np.bincount(self.clock, minlength=HISTORY))]

        def read(key: str):
            return torch.as_tensor(np.load(directory / f"{key}.npy"), device=DEVICE)

        self.x = read("x")
        self.c = read("c")
        self.ctx = read("context").float()
        self.edges = read("edges")
        self.strength = read("weights")
        rng = np.random.default_rng(2026)
        perm = rng.permutation(200)
        # Relabel the same directed topology to destroy its economic content.
        e = self.edges.cpu().numpy()
        self.random = torch.as_tensor(perm[e[np.argsort(perm)]], device=DEVICE)

        def pick(col: str, sl: slice):
            return torch.tensor(self.data[col][sl].to_numpy(), dtype=torch.float32, device=DEVICE)

        self.y = pick("target", slice(FIT))
        self.wt = pick("train_weight", slice(FIT))
        self.w = pick("index_weight", slice(FIT, FIT + 200))
        if not self.y.isfinite().all() or not self.wt.isfinite().all():
            raise ValueError("Bad sampled labels or weights")
        self.valid = []
        for tick in range(HISTORY, len(self.ctx), 40):
            end = min(tick + 40, len(self.ctx))
            clocks = torch.arange(tick, end, device=DEVICE)
            rows = torch.arange(
                FIT + 200 * (tick - HISTORY), FIT + 200 * (end - HISTORY), device=DEVICE
            )
            self.valid.append(
                (rows, clocks, torch.arange(end - tick, device=DEVICE).repeat_interleave(200))
            )
        self.batches = {}

    def batches_for(self, seed: int):
        if seed not in self.batches:
            rng = np.random.default_rng(seed)
            batches = []
            for _ in range(EPOCHS):
                order = rng.permutation(HISTORY)
                grouped = np.argsort(np.argsort(order)[self.clock], kind="stable")
                counts = np.diff(self.offset)[order]
                offset = np.r_[0, counts.cumsum()]
                local = np.repeat(np.arange(HISTORY) % BATCH, counts)
                rg, cg, lg = (torch.as_tensor(a, device=DEVICE) for a in (grouped, order, local))
                for t in range(0, HISTORY, BATCH):
                    sl = slice(offset[t], offset[t + BATCH])
                    batches.append((rg[sl], cg[t : t + BATCH], lg[sl]))
                if not np.array_equal(
                    order[np.repeat(np.arange(HISTORY), counts)], self.clock[grouped]
                ):
                    raise ValueError("Snapshot alignment mismatch")
            self.batches[seed] = batches
        return self.batches[seed]

    def network(self, kind: str, variant: str):
        names = ["wide", "independent", "forecast"][: {"wide": 1, "clean": 2, "all": 3}[variant]]
        self.numeric = sum(self.meta[k]["numeric"] for k in names)
        self.categories = sum(self.meta[k]["categorical"] for k in names)
        levels = self.meta["levels"][len(names)]
        return AuctionNet(
            kind, self.meta["wide"]["numeric"], self.numeric, self.categories, levels
        ).to(DEVICE)


def fit(panel: Panel, kind: str, variant: str, seed: int, *, export: Path | None = None) -> None:
    path = ROOT / str(panel.start)
    label = f"{kind}_{variant}_{seed}"
    torch.manual_seed(seed)
    net = panel.network(kind, variant)
    batches = panel.batches_for(seed)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=0.001,
        total_steps=len(batches),
        pct_start=0.12,
        div_factor=10,
        final_div_factor=10,
        cycle_momentum=False,
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    net.train()
    for rows, clocks, local in batches:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(panel, rows, clocks, local)
            loss = ((pred - panel.y[rows]).abs() * panel.wt[rows]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    net.eval()
    if export is not None:
        torch.save(net.cpu().state_dict(), export)
        net.to(DEVICE)
    then = perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = torch.cat([net(panel, *batch) for batch in panel.valid]).cpu().numpy()
    seconds = perf_counter() - then
    if not np.isfinite(prediction).all():
        raise ValueError(f"{label} nonfinite predictions")
    valid = panel.data.slice(FIT)
    out = valid.select(KEYS).with_columns(pl.Series("prediction", prediction))
    write_parquet(path / f"{label}.parquet", out)
    mae = np.nanmean(abs(prediction - valid["target"].to_numpy()))
    write_json(
        path / f"{label}.json",
        dict(
            seconds=elapsed,
            inference=seconds,
            parameters=sum(z.numel() for z in net.parameters()),
            gpu_mb=torch.cuda.max_memory_allocated() / 1e6,
            mae=float(mae),
        ),
    )
    print(
        f"{panel.start} {label} raw MAE {mae:.6f}, fit {elapsed:.1f}s, score {seconds:.2f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--starts", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(4)
    # Leave space for the desktop and avoid spilling cached allocations into system RAM.
    torch.cuda.set_per_process_memory_fraction(0.78)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    for s in args.starts:
        panel = None
        torch.cuda.empty_cache()
        for kind, variant, seed in designs():
            label = f"{kind}_{variant}_{seed}"
            if (args.models and kind not in args.models) or seed not in args.seeds:
                continue
            if args.resume and (ROOT / str(s) / f"{label}.json").exists():
                continue
            if panel is None:
                print(f"Loading {s}", flush=True)
                panel = Panel(s)
            torch.cuda.empty_cache()
            fit(panel, kind, variant, seed)


if __name__ == "__main__":
    main()
