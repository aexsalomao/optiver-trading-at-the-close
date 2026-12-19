"""Apply the independently selected subsets to the separate A5 context architecture."""

import gc
import json
from types import SimpleNamespace

import numpy as np
import torch  # ty: ignore[import-not-found]

from analysis.outlier_neural import huber6
from analysis.selection_data import ORIGINS, Data
from analysis.selection_temporal import columns
from analysis.selection_tree import policy
from analysis.tune_train import StudyPanel, setup, tag, train


class Subset(StudyPanel):
    """Only the tabular stream varies. The seven-channel contextual stream is fixed."""

    def __init__(self, data: Data, name: str, items: list[int]) -> None:
        self.start = data.s
        self.device = "cuda"
        self.variant = name
        ids, cats, mask = columns(data, items)
        self.n = data.n
        self.y = data.y
        self.ids = data.ids
        self.weights = data.mass
        self.slots = self.tensor(data.ids)
        self.raw = np.take(data.x, ids, axis=1)
        self.codes = np.take(data.c, cats, axis=1)
        self.cut = int((ids < 100).sum())
        self.first = int((mask < self.cut).sum())
        self.mask = self.tensor(mask)
        self.dims = (
            self.cut + self.first,
            len(ids) + len(mask),
            len(cats),
            data.meta["parts"][-1]["levels"] if len(cats) else 1,
        )
        self.x = self.tensor(self.raw[: self.n])
        self.c = self.tensor(self.codes[: self.n])
        self.orders = {}
        self.state = SimpleNamespace(ctx=self.tensor(np.load(data.root / "context.npy")).float())
        self.target = self.tensor(data.y[: self.n].astype(np.float32))
        self.weight = self.tensor(
            data.frame["train_weight"].to_numpy()[: self.n].astype(np.float32)
        )


if __name__ == "__main__":
    setup()
    for s in ORIGINS:
        data = Data(s)
        recipes = policy(data)
        for name in ("wide", "tree", "plus"):
            dest = data.out / f"a5_{name}.npy"
            if dest.exists():
                continue
            panel = Subset(data, name, recipes[name])
            cache = data.out / "a5"
            cache.mkdir(exist_ok=True)
            train(panel, "tcn", "A", 2026, 5, output=cache, objective=huber6)
            src = cache / tag(s, name, "tcn", "A", 2026)
            np.save(dest, np.load(str(src) + "_5.npy"))
            stats = json.loads(src.with_suffix(".json").read_text())
            dest.with_suffix(".json").write_text(json.dumps(dict(items=recipes[name], **stats)))
            del panel
            gc.collect()
            torch.cuda.empty_cache()
