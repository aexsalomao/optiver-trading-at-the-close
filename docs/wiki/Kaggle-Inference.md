# Kaggle inference

[← Project overview](Home.md)

Kaggle's competition notebook uses `optiver2023.make_env()` and `iter_test()`.
The API yields test rows, revealed historical targets, and a sample prediction frame.
Populate `sample_prediction['target']` and call `environment.predict(sample_prediction)`
once for every yielded batch, including batches that are not scored.

## Packaging checklist

1. Train locally and record the source commit and dependency versions with the model.
2. Attach that source tree and the trusted `model.joblib` as private Kaggle notebook
   inputs, keeping the `src/optiver` package intact.
3. Add the attached source's `src` directory to `sys.path` in the notebook. Ensure
   compatible LightGBM, pandas, NumPy, scikit-learn, and joblib versions are present
   offline. If needed, attach compatible wheels and install them with internet disabled.
4. Copy or import `examples/kaggle_inference.py` and call `run(model_path)`.
5. Validate on the official example API files before attempting a late submission.

The baseline is stateless and ignores revealed targets. Batch predictions retain row
order and use the same feature code as training. The schema check rejects mismatched
model/source versions.

The competition's original notebook requirements include disabled internet, a runtime
limit, and an API-generated `submission.csv`. Check the current
[competition overview](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview)
for exact requirements and late-submission support. This adapter has been prepared;
an authenticated Kaggle notebook run is still needed to validate it against the official API.
