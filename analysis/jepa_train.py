"""Run the four-window Optiver JEPA pilot. Keep weights and row-level output local."""

import argparse
import gc
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]

from analysis.jepa_data import DAYS, FOLDS, OUT, TRAIN, Panel
from analysis.jepa_models import D, Encoder, Forecast, Predictor, objective, update_teacher

EPOCHS = 4
SEED = 2026


@dataclass(frozen=True)
class Trial:
    kind: str
    task: str
    size: int = 13

    @property
    def name(self) -> str:
        return f"{self.size}_{self.kind}_{self.task}"


def design() -> list[Trial]:
    trials = [
        Trial("tcn", k)
        for k in (
            "scratch",
            "future",
            "long",
            "raw",
            "shuffle",
            "fast",
            "mid",
            "multi",
            "release",
            "placebo",
            "masked",
            "views",
            "relative",
        )
    ]
    for kind, extra in (("graph", "peer"), ("auction", "hierarchy"), ("transformer", None)):
        trials.extend(Trial(kind, k) for k in ["scratch", "future", "long"])
        if extra:
            trials.append(Trial(kind, extra))
    for size in (101, 1384):
        trials.extend(Trial("tcn", k, size) for k in ("scratch", "future", "long"))
    return trials


def rates(net: nn.Module, n: int) -> tuple[torch.optim.AdamW, torch.optim.lr_scheduler.OneCycleLR]:
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.002, total_steps=n * TRAIN, pct_start=0.12, cycle_momentum=False
    )
    return opt, schedule


def run(panel: Panel, t: Trial, seed: int, *, save_forecaster: bool = False) -> None:
    folder = OUT / str(panel.start) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / t.name
    checkpoint = path.with_suffix(".forecast.pt")
    if path.with_suffix(".json").exists() and (not save_forecaster or checkpoint.exists()):
        return
    start = perf_counter()
    torch.manual_seed(seed)
    model = Encoder(t.kind, panel.width, panel.levels).cuda()
    pre = t.task not in ("scratch", "long")
    trace = []
    if pre:
        target = deepcopy(model.stem).requires_grad_(False).eval()
        predictor = Predictor().cuda()
        if t.task == "hierarchy":
            predictor.levels = nn.Linear(D, 3 * D).cuda()
        modules = nn.ModuleList([model, predictor])
        opt, plan = rates(modules, EPOCHS)
        rng = np.random.default_rng(seed + 17)
        for epoch in range(EPOCHS):
            total = 0.0
            for j, day in enumerate(rng.permutation(TRAIN)):
                opt.zero_grad(set_to_none=True)
                x, c, ok = panel.day(int(day))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    obj = objective(
                        t.task, model, target, predictor, x, c, ok, panel.graph, epoch * TRAIN + j
                    )
                obj.backward()
                nn.utils.clip_grad_norm_(modules.parameters(), 1.0)
                opt.step()
                plan.step()
                update_teacher(target, model.stem)
                total = total + obj.detach()
            trace.append(float(total) / TRAIN)
        if not np.isfinite(trace).all():
            raise ValueError("Nonfinite representation loss")
        torch.save(
            dict(
                encoder=model.state_dict(),
                teacher=target.state_dict(),
                predictor=predictor.state_dict(),
            ),
            path.with_suffix(".pt"),
        )
    before = perf_counter()
    # New optimizer and exactly the same head and supervised order for a paired comparison.
    torch.manual_seed(seed + 99)
    head = Forecast().cuda()
    modules = nn.ModuleList([model, head])
    steps = EPOCHS * (2 if t.task == "long" else 1)
    opt, plan = rates(modules, steps)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        for day in rng.permutation(TRAIN):
            d = int(day)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(*panel.day(d), panel.graph)
                p = head(z)
                per_row = nn.functional.huber_loss(p, panel.y[d], reduction="none", delta=6.0) / 6
                loss = (per_row * panel.weights[d]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(modules.parameters(), 1.0)
            opt.step()
            plan.step()
    modules.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        forecasts = [head(model(*panel.day(d), panel.graph)[0]) for d in range(TRAIN, DAYS)]
    raw = torch.cat(forecasts).cpu().numpy()
    result = (raw - (raw * panel.mass).sum(1, keepdims=True)).ravel().astype(np.float32)
    assert np.isfinite(result).all()
    if save_forecaster:
        torch.save(modules.state_dict(), checkpoint)
    score = float(np.nanmean(abs(result - panel.yval)))
    np.save(path.with_suffix(".npy"), result)
    data = dict(
        **asdict(t),
        seed=seed,
        start=panel.start,
        train=panel.n,
        labels=int(np.isfinite(panel.yval).sum()),
        mae=score,
        objective=trace,
        pre_seconds=before - start,
        total_seconds=perf_counter() - start,
        parameters=sum(p.numel() for p in modules.parameters()),
        epochs=steps,
    )
    path.with_suffix(".json").write_text(json.dumps(data, indent=2))
    print(panel.start, t.name, seed, round(score, 7), round(perf_counter() - start, 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[SEED])
    parser.add_argument("--keep", nargs="+", choices=[t.name for t in design()])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    for s in args.starts:
        for size in (13, 101, 1384):
            todo = [
                (t, k)
                for t in design()
                for k in args.seeds
                if t.size == size
                and (not args.keep or t.name in args.keep)
                and not (OUT / str(s) / str(k) / f"{t.name}.json").exists()
            ]
            if not todo:
                continue
            print("Loading", s, size, len(todo), flush=True)
            panel = Panel(s, size)
            for trial, seed in todo:
                run(panel, trial, seed)
            del panel
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
