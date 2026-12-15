# Experiment log

[← Project overview](Home.md)

## Neural models and CatBoost ensembles · 2026-12-15

| Field | Result |
| --- | --- |
| Evaluation | Four consecutive 30-day windows starting at 330, 360, 390 and 420. Each fit used 250,000 labels from the preceding 120 days. |
| Scope | 160 neural fits across five architectures, two primary input sets and controls. Four new 1,384-input CatBoost fits joined the 101- and 109-input baselines. |
| Centered MAE | Full CatBoost scored 6.114594 bps. The strongest individual network was the full TCN at 6.126205. |
| Ensemble | 75% full CatBoost and 25% independent TCN scored 6.110462. Selecting the neural share on earlier windows scored 6.110579. |
| Decision | Confirm the 75/25 blend on fresh dates. It improved on full CatBoost in four windows and on the original 101-input tree in three. |
| Reproduction | [Protocol and code](Deep-Learning-Models.md#how-the-experiment-worked) · [Scores](assets/neural/scores.csv) · [Fit diagnostics](assets/neural/fits.csv). Keyed forecasts stay in local `artifacts/neural/`. |

## Target EDA · 2026-12-09

| Item | Result |
| --- | --- |
| Data | Official `train.csv`; 5,237,980 rows, 200 stocks, 481 days |
| Valid targets | 5,237,892 finite; 88 NaNs excluded |
| Full-data mean absolute target | 6.408 bps; descriptive zero-prediction MAE |
| Report | [Plots and findings](Prediction-Target.md) |
| Provenance | [Data SHA-256 and summary](assets/target/summary.json) |
| Code | [Polars + Plotly graph objects](../../analysis/target_eda.py) |

The target study is descriptive. The neural study above reports local forward validation only.

## Model experiment template

Copy this table when an experiment has real measurements:

| Field | Value |
| --- | --- |
| Experiment ID and date | |
| Git commit | |
| Data version / checksum | |
| Train and validation day ranges | |
| Feature changes and hypothesis | |
| Parameters and seed | |
| Model MAE | |
| Zero / median baseline MAE | |
| Runtime and peak memory | |
| Artifact location (private/local) | |
| Conclusion and next action | |

Do not publish raw data or row-level prediction files here. Record measured results
and concise findings, subject to the competition's terms.
