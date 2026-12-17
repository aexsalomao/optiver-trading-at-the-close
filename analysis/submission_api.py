"""Run the official Optiver API directly in the competition demo's Python environment."""

import numpy as np
import pandas as pd


def columns(frame):
    if frame is None:
        return {}
    return {
        c: frame[c].to_numpy(dtype=object, na_value=None).tolist()
        for c in frame
        if c not in ("time_id", "row_id", "currently_scored")
    }


def run_auction(predict, env=None):
    if env is None:
        import optiver2023  # ty: ignore[import-not-found]

        env = optiver2023.make_env()
    count = 0
    for test, revealed, sample in env.iter_test():
        # Feed every update to the model, including the unscored warm-up.
        pred = np.asarray(predict(columns(test), columns(revealed)), dtype=float)
        if pred.shape != (len(test),) or not np.isfinite(pred).all():
            raise ValueError("Missing or invalid prediction")
        if "row_id" in sample and "row_id" in test:
            positions = pd.Index(test["row_id"]).get_indexer(sample["row_id"])
            if (positions < 0).any():
                raise ValueError("Sample contains an unknown row")
            pred = pred[positions]
        sample["target"] = pred
        env.predict(sample)
        count += 1
    if not count:
        raise RuntimeError("Empty Optiver API feed")
    print("Completed", count, "API batches", flush=True)
