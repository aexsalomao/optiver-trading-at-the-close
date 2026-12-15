# Local competition data

Download data from the [Kaggle competition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data)
after accepting its rules in your own account. Extract the official files so that
`data/raw/train.csv` exists. Kaggle authentication is unnecessary for cloning or testing this repo.

Keep data, credentials, model files, and prediction outputs out of Git. The repository's
`.gitignore` excludes them. Competition data is governed by Kaggle and the competition rules;
this repository does not grant rights to redistribute it.

## Optiver wide feature dataset

The [CatBoost runner](../analysis/optiver_catboost.py) writes the local dataset to
`data/processed/optiver-wide/`.

| File | Contents |
| --- | --- |
| `snapshots.parquet` | Full archive with current, trailing and same-timestamp cross-sectional features. The original `target` is in bps. Unlabeled snapshots are retained. |
| `fold_330.parquet` through `fold_420.parquet` | The sampled training rows and all labeled validation rows for each forward window. These add profiles, residuals and other features fitted on the preceding training dates. |
| `manifest.json` | Raw CSV fingerprint, feature allowlists, split row counts and training-weight statistics. |

Rows are keyed by `stock_id`, `date_id` and `seconds_in_bucket`. The model
feature lists in the manifest include stock and auction second. Use `date_id`,
`split`, `target` and `train_weight` to identify the evaluation window,
select rows, and supply labels and weights. The $0.25$ stock–phase weighting
is defined on sampled training rows. Validation MAE gives each row equal weight.

```powershell
uv run --locked --group eda --group catboost python -m analysis.optiver_catboost --device GPU
uv run --locked --group eda --group catboost python -m analysis.optiver_catboost --reuse-data --device GPU --tune --output artifacts/optiver-catboost/tuned
uv run --locked --group eda --group catboost python -m analysis.optiver_catboost --reuse-data --device GPU --tune --tune-depths 7 --iterations 2400 --output artifacts/optiver-catboost/extended
```

CPU is the default device. `--build-only` writes the datasets, and
`--reuse-data` reads the existing fold files. The tuning run selects tree depth
and iteration count on the last 30 days of each outer training period, after
fitting features and models on the preceding 90 days. The saved models, forward
predictions and metrics are under `artifacts/optiver-catboost/`.

### Optional categorical states

The [categorical study](../docs/wiki/Feature-EDA-DeepDive.md#categorical-feature-discovery-construction-and-evaluation)
keeps experimental states separate from the wide control. With the wide files in place, run
`uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories build`.
This writes `artifacts/feature-eda-categories/states_{start}.parquet` for each fold.
Join only to the corresponding fold by stock, day and auction second. Check the split
matches and retain the original training weights. The five book states are
`ref_touch`, `quote_pair`, `depth_pair`, `pressure_side` and `wap_step`. Treat the codes
as nominal. A learned ID in one fold may refer to a different partition in another.

### Synthetic index experiment

Follow the [study commands](../docs/wiki/Synthetic-Index-Weights.md#reproduce-the-study)
to build `artifacts/synthetic-index/`. Each `weights_{start}.parquet` maps stock IDs to
weights estimated on the preceding training period. The matching `fold_{start}.parquet`
adds `index_weight` and paired `index_` and `equal_` market means and deviations to
the wide features. Validation retains all visible names, including rows without labels.

Use `predictions_{start}.parquet` for the joint feature comparisons and
`lag_predictions_{start}.parquet` for the single-feature refits. Match by stock, day
and second within the same fold. Compute centering before excluding missing labels
from MAE. Only aggregate diagnostics and the estimated weight map belong in the wiki.

The [25-direction catalogue](../docs/wiki/Synthetic-Index-Catalog.md#results-and-reproduction)
adds earlier out-of-sample forecasts and per-fold feature blocks under
`artifacts/synthetic-index/catalog/`. Blocks follow the row order of the corresponding
synthetic-index fold. Rebuild them after any change to the sample, features, raw data
or time splits. Each fold's `recipes.json` lists the numerical and nominal fields.
