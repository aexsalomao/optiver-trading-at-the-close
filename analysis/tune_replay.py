"""Post-hoc replay with the original TCN inputs, seeds and tree share held fixed."""

import argparse
import gc

import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

from analysis.tune_panels import FOLDS
from analysis.tune_report import PUBLIC, archive, blend_comparisons, code, labels
from analysis.tune_select import REFERENCE, lock, prediction
from analysis.tune_train import SEEDS, StudyPanel, setup, train


def fit_replay(start, chosen):
    panel = StudyPanel(start, "clean")
    for seed in SEEDS:
        for profile, epoch in dict.fromkeys([REFERENCE, chosen]):
            train(panel, "tcn", profile, seed, None if profile == "A" else epoch)
    del panel
    gc.collect()
    torch.cuda.empty_cache()


def replay(*, score_only=False):
    decisions = lock()["tcn"]
    fits = []
    by_window = []
    for s in FOLDS:
        # Apply the earlier full-panel decision verbatim. No search on the new predictions.
        chosen = tuple(decisions[str(s)])
        if not score_only:
            fit_replay(s, chosen)
        y = labels(s)
        base, original = archive(s)
        forecasts = {}
        for role, key in (("reference", REFERENCE), ("selected", chosen)):
            preds = [prediction(s, "tcn", key, "clean", seed) for seed in SEEDS]
            forecasts[role] = net = np.mean(preds, axis=0, dtype=np.float64)
            blend = 0.75 * base + 0.25 * net
            fits.append(
                dict(
                    start=s,
                    role=role,
                    setting=code(key),
                    labels=int(np.isfinite(y).sum()),
                    original=np.nanmean(abs(original - y)),
                    network=np.nanmean(abs(net - y)),
                    blend=np.nanmean(abs(blend - y)),
                    **{
                        f"seed_{k}": np.nanmean(abs(p - y))
                        for k, p in zip(SEEDS, preds, strict=True)
                    },
                )
            )
        by_window.append((base, original, y, forecasts["reference"], forecasts["selected"]))
    base, original, y, a, b = [np.concatenate(z) for z in zip(*by_window, strict=True)]
    metrics = list(
        blend_comparisons("tcn", "clean", base, original, y, dict(reference=a, selected=b))
    )
    PUBLIC.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(fits).write_csv(PUBLIC / "replay_windows.csv", float_precision=9)
    pl.DataFrame(metrics).write_csv(PUBLIC / "replay.csv", float_precision=9)
    print([(d["role"], d["mae"], d["improvement"]) for d in metrics])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true", help="Read saved predictions on CPU.")
    args = parser.parse_args()
    if not args.score_only:
        setup()
    replay(score_only=args.score_only)
