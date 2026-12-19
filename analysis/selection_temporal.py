"""Full-history supervised TCN feature swaps. Preserve the JEPA study S8 schedule."""

import argparse
import gc
import json
from time import perf_counter

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]

from analysis.jepa_data import DAYS, TRAIN, Panel, scatter
from analysis.jepa_models import Encoder, Forecast
from analysis.jepa_train import rates
from analysis.selection_data import CAT, CLEAN, IDS, LOCATION, NAMES, NUM, ORIGINS, Data, fixed


def recipes(data: Data, phase: str) -> dict[str, list[int]]:
    if phase == "controls":
        designs = {"wide": list(range(101)), "compact": list(range(35))}
        independent = NUM[(NUM >= 2) & CLEAN[NUM]]
        for r in range(3):
            rng = np.random.default_rng(941 + r)
            designs[f"random{r}"] = fixed(rng.permutation(independent), 101)
        designs["anchored"] = fixed(
            [*range(13), *np.random.default_rng(762).permutation(independent[independent >= 13])],
            101,
        )
        return designs
    ranks = pl.read_csv(data.out / "ranks.csv").sort("id")
    assert ranks["name"].to_list() == NAMES
    unique = ranks["unique_train"].to_numpy()
    eligible = IDS[unique & CLEAN]
    designs = {}
    for key in ("tree", "mrmr", "neural", "stable", "residual"):
        rank = eligible[np.argsort(-ranks[key].to_numpy()[eligible], kind="stable")]
        designs[key] = fixed(rank, 101)
        if key == "tree":
            designs["tree200"] = fixed(rank, 200)
            designs["plus"] = fixed([*range(101), *rank], 150)
    return designs


def columns(data: Data, items: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v = LOCATION[NUM[np.isin(NUM, items)]]
    cats = LOCATION[CAT[np.isin(CAT, items)]]
    available = {j for part in data.meta["parts"] for j in part["masks"]}
    mask = np.array([k for k, j in enumerate(v) if j in available], int)
    return v, cats, mask


def select(panel: Panel, data: Data, items: list[int]) -> None:
    v, cats, mask = columns(data, items)
    assert v[0] == 0
    v = v[1:]
    mask = mask[mask > 0] - 1
    x = np.empty((len(data.ids), len(v) + len(mask)), np.float16)
    c = np.empty((len(data.ids), len(cats)), np.int16)
    for a in range(0, len(data.ids), 32000):
        rows = slice(a, a + 32000)
        part = np.take(data.x[rows], v, axis=1)
        x[rows, : len(v)] = np.nan_to_num(part)
        x[rows, len(v) :] = np.isnan(part[:, mask])
        if len(cats):
            c[rows] = np.take(data.c[rows], cats, axis=1)
    panel.width = x.shape[1] + len(cats)
    panel.levels = data.meta["parts"][-1]["levels"] if len(cats) else 0
    panel.x = torch.from_numpy(scatter(x, data.ids)).cuda()
    panel.c = torch.from_numpy(scatter(c, data.ids)).cuda()


def run(panel: Panel, data: Data, name: str, items: list[int], seed: int) -> None:
    tag = f"s8_{name}_{seed}"
    dest = data.out / f"{tag}.json"
    if dest.exists():
        return
    start = perf_counter()
    torch.manual_seed(seed)
    model = Encoder("tcn", panel.width, panel.levels).cuda()
    torch.manual_seed(seed + 99)
    head = Forecast().cuda()
    modules = nn.ModuleList([model, head])
    opt, plan = rates(modules, 8)
    rng = np.random.default_rng(seed)
    for _ in range(8):
        for day in rng.permutation(TRAIN):
            d = int(day)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _ = model(*panel.day(d), panel.graph)
                per = nn.functional.huber_loss(head(z), panel.y[d], reduction="none", delta=6.0) / 6
                loss = (per * panel.weights[d]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(modules.parameters(), 1.0)
            opt.step()
            plan.step()
    modules.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        forecasts = [head(model(*panel.day(d), panel.graph)[0]) for d in range(TRAIN, DAYS)]
    data.save(tag, torch.cat(forecasts).cpu().numpy())
    p = np.load(data.out / f"{tag}.npy")
    score = float(np.nanmean(abs(p - data.yval)))
    seconds = perf_counter() - start
    dest.write_text(
        json.dumps(
            dict(
                name=name,
                seed=seed,
                items=items,
                seconds=seconds,
                n=data.n,
                mae=score,
                parameters=sum(p.numel() for p in modules.parameters()),
            )
        )
    )
    print(data.s, tag, round(score, 7), round(seconds, 1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["controls", "selected"], default="controls")
    parser.add_argument("--keep", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    for s in ORIGINS:
        data = Data(s)
        panel = Panel(s, 101)
        for name, items in recipes(data, args.phase).items():
            if args.keep and name not in args.keep:
                continue
            seeds = args.seeds or ([2027, 2028] if name == "wide" else [2026])
            if all((data.out / f"s8_{name}_{seed}.json").exists() for seed in seeds):
                continue
            if name != "wide":
                select(panel, data, items)
            for seed in seeds:
                run(panel, data, name, items, seed)
        del panel, data
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
