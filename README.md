# Optiver — Trading at the Close

Reproducible research starter for the [Kaggle competition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview):
predict stock price movements relative to a synthetic index using closing-auction and order-book data.
The evaluation metric is mean absolute error (MAE).

[Project wiki](docs/wiki/Home.md) ·
[Prediction target](docs/wiki/Prediction-Target.md) ·
[Code style](CODE_STYLE.md) ·
[GitHub Project](https://github.com/users/aexsalomao/projects/3) ·
[Roadmap issues](https://github.com/aexsalomao/optiver-trading-at-the-close/issues) ·
[Competition rules](https://www.kaggle.com/competitions/optiver-trading-at-the-close/rules)

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```powershell
uv sync --locked
uv run pytest
uv run optiver-train --help
```

Python 3.12 is selected in `.python-version`; `uv.lock` pins dependencies.
Tests use synthetic auction rows and require no Kaggle account or data.

## Train and evaluate

Accept the competition rules on Kaggle and download the official data. Extract it to
`data/raw/`, leaving `data/raw/train.csv` available. Then run:

```powershell
uv run optiver-train --data data/raw/train.csv --validation-days 30 --output artifacts/baseline
```

The baseline trains LightGBM with an absolute-error objective on earlier trading days,
and evaluates on the final 30 labeled days. It reports MAE alongside zero and training-median
baselines. Missing or infinite labels are dropped. Features use only each row's current inputs;
target, date ID, time ID, and row ID are excluded. Stock ID is initially a numeric feature.

Outputs are `model.joblib`, `metrics.json`, and `validation_predictions.csv` in the chosen
artifact directory. The saved model is fitted on the training portion only, with early stopping
on the holdout. Treat this score as a development score; use fresh walk-forward folds before
claiming generalization. No result on the official data has been measured yet.

For local batch inference:

```powershell
uv run optiver-predict --model artifacts/baseline/model.joblib --data data/raw/example_test_files/test.csv --output artifacts/predictions.csv
```

This writes `row_id,target` in input order. Load only model files from trusted sources.

## Kaggle inference

The competition uses the provided `optiver2023` time-series API in a Kaggle notebook.
[`examples/kaggle_inference.py`](examples/kaggle_inference.py) shows how to call the same
feature builder for each timestamp and submit predictions through `environment.predict`.
Attach the source and a compatible model to the notebook with dependencies available offline;
the exact setup is described in the [wiki](docs/wiki/Kaggle-Inference.md).
The local prediction CSV is for inspection and does not replace the competition API.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/optiver/` | Features, chronological split, training, inference |
| `tests/` | Synthetic integrity and end-to-end pipeline checks |
| `examples/` | Kaggle streaming inference adapter |
| `docs/wiki/` | Versioned source for the GitHub Wiki |
| `data/` | Local inputs, excluded from Git |
| `artifacts/` | Local models, metrics, predictions, excluded from Git |

## Development

Generate the [target EDA plots](docs/wiki/Prediction-Target.md) from the official data:

```powershell
uv run --group eda python analysis/target_eda.py --data data/raw/train.csv
```

Follow [CODE_STYLE.md](CODE_STYLE.md): prefer Polars for internal dataframe work,
simple Python, and native typing syntax. The initial pandas baseline will be migrated
in focused implementation changes.

```powershell
uv run ruff check .
uv run ruff format --check .
uv run ty check src
uv run pytest
```

GitHub Actions runs these checks without competition data or credentials. Record each
experiment's Git commit, data version, day split, parameters, feature list, and MAE in the wiki.
Keep the wiki's source in `docs/wiki/` current when editing the hosted wiki.
