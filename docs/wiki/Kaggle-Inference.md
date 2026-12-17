# Kaggle inference

[← Project overview](Home.md)

Kaggle's competition notebook uses `optiver2023.make_env()` and `iter_test()`.
The API yields test rows, revealed historical targets, and a sample prediction frame.
Populate `sample_prediction['target']` and call `environment.predict(sample_prediction)`
once for every yielded batch, including batches that are not scored.

## Late submission with CatBoost and a temporal convolutional network

The [ensemble study](Deep-Learning-Models.md#the-leading-blend-by-window) selected a fixed 75/25 blend. Each auction update uses the full 1,384-field CatBoost model and three equally weighted TCN seeds. The TCN receives the 1,252 inputs independent of CatBoost forecasts and a causal 15-tick history. The tree receives additional forecasts from earlier models. The deployment code builds the same inputs from the auction prefix, current visible stocks and earlier history.

### Which score is which?

| Evaluation | Dates | Full CatBoost MAE | Ensemble MAE |
| --- | --- | ---: | ---: |
| Model selection, four windows | 330–449 | 6.114594 | 6.110462 |
| Additional local forward check | 450–479 | 5.838290 | 5.835927 |
| Kaggle late submission | Hidden private test | — | **5.5082** |

Kaggle scored [submission 59939822](https://www.kaggle.com/competitions/optiver-trading-at-the-close/submissions) from notebook version 9. The private MAE is the relevant result. The public field displays 0.0000. Only the blend was scored, so the hidden result alone cannot tell us whether the TCN helped.

At the [final leaderboard](https://www.kaggle.com/competitions/optiver-trading-at-the-close/leaderboard) precision of four decimals, 2,101 of 3,225 listed teams scored lower and one matched 5.5082. That places the late submission around **2,102nd** by score. This historical comparison leaves the official standings unchanged. The winning MAE was 5.4030, a gap of 0.1052 bps.

On the additional 330,000 rows, the blend reduced MAE by 0.002362 bps and won on 19 out of 30 dates. The TCN alone scored 5.861782. For this check we trained on 250,000 sampled rows from dates 330–449 and froze the models. This preserves a full forward month and uses the existing archive of historical forecasts. Price movement differs across periods, so compare scores **within** each row. The notebook uses the frozen models from that check. Daily calibration and recent target scale can update as earlier labels become available. The Kaggle example dates 478–480 overlap the public training file. Replaying them tests the submission mechanism.

### Live inference

1. [Read the feed](../../analysis/submission_api.py) through the official Python 3.10 extension. The notebook pins the image from [Kaggle’s original demo](https://www.kaggle.com/code/sohier/optiver-2023-basic-submission-demo). Its API creates the submission file. The default image at submission time used Python 3.13 and could not load the competition’s compiled extension.
2. [Rebuild the inputs](../../analysis/submission_predict.py) in stock order. Reset on each new date. Look up fitted [EDA](../../analysis/submission_eda.py), [index](../../analysis/submission_index.py) and [target](../../analysis/submission_targets.py) parameters. Reconstruct the target-neighbor index from Kaggle's mounted training data. Use only earlier dates for target statistics.
3. Average the three TCN predictions, blend with the tree and subtract the visible basket's renormalized index-weighted forecast. Restore the input row order. An unseen stock outside the 200-name universe receives zero. This fallback has no historical performance estimate. Match forecasts to the API sample by row ID, including reordered rows.
4. Check all predictions for finiteness, including warm-up batches. Return the original sample frame through the official API.

### Reproduce the private bundle

Start from the local [feature and forecast checkpoints](Deep-Learning-Models.md#reproduce-the-run). The commands assume the project's Windows GPU environment. The notebook itself uses CPU inference with internet disabled. Set `$owner` to the Kaggle account that owns the private inputs.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
uv run --locked --no-sync --with $torch python -m analysis.submission_train
uv run --locked --no-sync python -m analysis.submission_export
uv run --locked --no-sync --with $torch python -m analysis.submission_replay 450 478 479 480
uvx --from pip pip download --no-deps --platform manylinux2014_x86_64 --platform manylinux_2_28_x86_64 --python-version 3.10 --only-binary=:all: -d artifacts/submission/native-wheels polars==1.35.2 polars-runtime-32==1.35.2 lightgbm==4.6.0
uv run --locked --no-sync python -m analysis.submission_runtime $owner
uv run --locked --no-sync python -m analysis.submission_package $owner --bundle
~~~

[Training](../../analysis/submission_train.py) and [export](../../analysis/submission_export.py) reuse local checkpoints. Use a fresh artifact directory when changing the fitted configuration. The [runtime builder](../../analysis/submission_runtime.py) and [packager](../../analysis/submission_package.py) prepare only two private Kaggle inputs, `compat-native/` and `model-upload/`, under `artifacts/submission/`. Attach those inputs to the private notebook in `notebook/`. The notebook verifies their SHA-256 hashes before loading the models. The runtime input adds only Polars and LightGBM from the three pinned wheels. Keep the raw data, full research archive, row-level forecasts and credentials out of the package.

Use the [replay checker](../../analysis/submission_replay.py) with `--check-example` and the downloaded notebook output path to compare all example rows with the CPU replay. For a late submission, select the verified notebook version and its API-generated `submission.csv`. Kaggle reruns the notebook on its own inputs.

### Verification on Kaggle

The example API returned 165 batches for days 478–480. Version 9 produced 33,000 finite forecasts with matching row IDs. The mean absolute difference from the local CPU replay was 0.000944 bps and the maximum was 0.584433 bps. The forecast correlation was 0.999984. These measure implementation agreement. Only Kaggle can score the hidden dates.

Versions 6 and 7 ran the extension in a separate interpreter and passed the examples. Both failed during Kaggle's hidden rerun without a traceback. Check the submission's error description and private score even if the API marks it complete.

## LightGBM baseline checklist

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
for exact requirements and late-submission support. The standalone LightGBM adapter still needs a separate run against the official API.
