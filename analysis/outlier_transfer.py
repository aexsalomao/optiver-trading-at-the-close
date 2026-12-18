"""Transfer the winning stock-phase screen to the 1,252-field TCN with a matched control."""

import gc

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.outlier_common import KEY, XCOLS
from analysis.outlier_inventory import LOCAL, STARTS
from analysis.outlier_neural import OUT
from analysis.tune_train import SEEDS, StudyPanel, setup, train


class ExtendedPanel(StudyPanel):
    def __init__(self, s):
        super().__init__(s, "clean")
        fields = [f"local_{j}" for j in range(len(XCOLS))]
        frame = pl.read_parquet(LOCAL / str(s) / "signals.parquet", columns=[*KEY, *fields])
        aligned = self.data.select(KEY).join(
            frame, on=KEY, validate="1:1", maintain_order="left", how="inner"
        )
        assert aligned.select(KEY).equals(self.data.select(KEY))
        plus = aligned.select(fields).to_numpy()
        self.extra = self.tensor(np.nan_to_num(plus).clip(-6, 6).astype(np.float16))
        w, d, c, k = self.dims
        self.dims = (w, d + len(fields), c, k)
        self.use_extra = False

    def forward(self, model, rows, clock, local, valid=False):
        def extend(state, x, c, slots, clocks, ticks):
            a = self.extra[rows]
            if not self.use_extra:
                a = torch.zeros_like(a)
            return model(state, torch.cat([x, a], 1), c, slots, clocks, ticks)

        return super().forward(extend, rows, clock, local, valid)


if __name__ == "__main__":
    setup()
    for s in STARTS:
        panel = ExtendedPanel(s)
        for arm in ["padding", "local13"]:
            path = OUT / arm
            path.mkdir(parents=True, exist_ok=True)
            panel.use_extra = arm == "local13"
            print(arm, s, flush=True)
            for seed in SEEDS:
                train(panel, "tcn", "A", seed, 5, output=path)
        del panel
        gc.collect()
        torch.cuda.empty_cache()
