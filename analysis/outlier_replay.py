"""Select on the four development months, then replay the six finalists with three seeds."""

import gc
import json

import polars as pl
import torch  # ty: ignore[import-not-found]
from threadpoolctl import threadpool_limits

from analysis.outlier_inventory import LOCAL, STARTS
from analysis.outlier_neural import run
from analysis.outlier_report import SEEDS, finalists, main, replay_names
from analysis.outlier_screen import experiment
from analysis.tune_train import setup


def replay():
    main("select")
    chosen = finalists(pl.read_csv(LOCAL / "ablations.csv"))
    path = LOCAL / "selection.json"
    if path.exists() and json.loads(path.read_text()) != chosen:
        raise ValueError("Check the earlier selection before replaying different candidates.")
    path.write_text(json.dumps(chosen, indent=2))
    setup()
    for s in STARTS:
        for a in (chosen["cap"], chosen["transfer"]):
            run(s, "clean", a, ["tcn"], SEEDS)
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        for s in STARTS:
            for seed in SEEDS if s == STARTS[-1] else SEEDS[1:]:
                experiment(s, seed, replay_names(chosen["keep"]))
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    replay()
