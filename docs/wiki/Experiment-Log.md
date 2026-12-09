# Experiment log

[← Project overview](Home.md)

## Target EDA · 2026-12-09

| Item | Result |
| --- | --- |
| Data | Official `train.csv`; 5,237,980 rows, 200 stocks, 481 days |
| Valid targets | 5,237,892 finite; 88 NaNs excluded |
| Full-data mean absolute target | 6.408 bps; descriptive zero-prediction MAE |
| Report | [Plots and findings](Prediction-Target.md) |
| Provenance | [Data SHA-256 and summary](assets/target/summary.json) |
| Code | [Polars + Plotly graph objects](../../analysis/target_eda.py) |

Model holdout scores and leaderboard results are still pending.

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
