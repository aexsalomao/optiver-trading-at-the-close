# Experiment log

[← Project overview](Home.md)

## S8 allocation on later dates · 2026-12-19

The [fixed comparison](Feature-Selection-Forward.md) favored 40% CatBoost, 40% Huber A5 and 20% S8. MAE fell from 5.823233 to **5.821985** on 450–479. The higher S8 weight won 22 of 30 dates and all six five-date blocks. Those dates were new to the allocation comparison but familiar from earlier component evaluations. On 480 the original seed saved 0.000159 bp and the other two lost ground. Keep 40/40/20 as the local default and retain 45/45/10 as the control.

## Feature selection · 2026-12-18

The [50 investigations](Feature-Selection.md) evaluated 1,384 candidate fields across dates 330–449. The study included 104 full-history model refits. At a fixed 10% allocation the original 101-field S8 remained the best tested ensemble addition, with 6.095948 local MAE. Adding 49 selected inputs improved the 128-tree control but hurt both temporal networks.

The [allocation check](Feature-Selection-Ensembles.md#50--matched-seeds-and-allocation) reached **6.093972** with 40% archived CatBoost, 40% Huber A5 and 20% original S8. It improved all four previously examined windows. Keep this as a candidate for fresh dates. No new Kaggle score was obtained.

## JEPA and closing-auction representations · 2026-12-18

The [JEPA research program](JEPA.md) tested ten ideas on dates 330–449. The raw 60-second encoder improved on latent persistence by 26.0%. Frozen features did not improve the 101-field CatBoost model. [Four-window comparisons](JEPA-Experiments.md) favored a supervised control for the ensemble.

| Local blend | MAE in bp |
|---|---:|
| Equal CatBoost and Huber A5 | 6.098856 |
| 90% reference + 10% 101-field JEPA | 6.097570 |
| 90% reference + 10% 101-field supervised TCN, eight epochs | **6.095948** |

The eight-epoch control won all four windows against the reference. Repeat across seeds and new dates before deployment. The book/auction pretraining task is the next label-scarcity experiment. No new submission.

## Outliers and robust learning · 2026-12-18

The [25 studies](Outliers-and-Robust-Learning.md) keep every finite validation label. Four targeted removal rules lost to random controls. The top 1.01% of absolute outcomes accounted for 7.24% of the reference blend's absolute error.

| Local comparison | Dates 330–449 | Dates 450–479 |
|---|---:|---:|
| 75% CatBoost + 25% A5 | 6.103314 | 5.828436 |
| 50% CatBoost + 50% A5 | 6.099787 | 5.826562 |
| 50% CatBoost + 50% Huber A5, threshold 6 bp | **6.098856** | **5.825402** |

The later gain has a five-day block interval spanning zero. Keep the original labels and test the fixed Huber blend on fresh data. No new submission.

## Five configurations per neural architecture · 2026-12-17

| Question | Finding |
| --- | --- |
| How much history? | All 1.315–1.320 million eligible training labels per 120-day window. We checked 181 fits and 465 saved forecasts against the CSV, covering 100 screening fits, 60 later fits and 21 TCN replay fits. |
| How long to train? | An earlier checkpoint beat the final epoch in 97 of 100 fits. Choosing the stopping epoch alone beat the broader search for all five standalone networks in forward validation. |
| What helped the blend? | With 1,252 fields, three seeds and the same tree, the updated A5 TCN blend scored **6.103314** on days 330–449 and **5.828436** on days 450–479. It beat the original on 118 of 120 and 29 of 30 dates. The earlier windows were replayed after inspecting the later period. |
| Decision | Keep A5 at 25% and score future candidates by blend MAE. D4 merits a separate test for the last six updates. [Findings, plots and verification](Neural-Configuration-Study.md#rechecking-the-original-ensemble). No new submission. |

## Optiver late submission · 2026-12-15

| Field | Result |
| --- | --- |
| Submission | Notebook version 9, Kaggle reference 59939822. The 75% full CatBoost and 25% independent TCN blend scored **5.5082 private MAE**. |
| Historical comparison | About 2,102nd among 3,225 final scores. One tie at the displayed precision. |
| Forward check | The same frozen models scored 5.835927 on days 450–479. Full CatBoost scored 5.838290 on those dates. Only the ensemble received a hidden score. |
| Reproduction | [Model inputs, inference and replay checks](Kaggle-Inference.md#which-score-is-which) |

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
