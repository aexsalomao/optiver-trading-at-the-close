"""Run in a Kaggle notebook with this source and a trusted model attached offline."""

from pathlib import Path

import joblib

from optiver.predict import predict_frame


def run(model_path: Path) -> None:
    # This module is supplied by the competition, not by PyPI.
    import optiver2023  # type: ignore[unresolved-import]

    model = joblib.load(model_path)
    environment = optiver2023.make_env()
    for test, _revealed_targets, sample_prediction in environment.iter_test():
        # The stateless features use only this timestamp; revealed targets are unused.
        sample_prediction["target"] = predict_frame(model, test)
        environment.predict(sample_prediction)


# In your Kaggle notebook:
# run(Path("/kaggle/input/your-private-model-dataset/model.joblib"))
