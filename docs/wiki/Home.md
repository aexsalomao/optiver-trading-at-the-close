# Optiver — Trading at the Close

A research workspace for the [Kaggle Optiver competition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview).
Use the code repository for executable work, this wiki for research decisions, and
GitHub Projects for the roadmap.

- [Getting Started](Getting-Started.md)
- [Competition and Data](Competition-and-Data.md)
- [Feature EDA (X) - Overview](Feature-EDA.md)
- [Outliers and robust learning · 25 studies](Outliers-and-Robust-Learning.md)
- [Prediction Target: y](Prediction-Target.md)
  - [Learning features from the target · 25 studies](Target-Informed-Feature-Engineering.md)
- [Synthetic index weights](Synthetic-Index-Weights.md)
  - [25 feature studies and ablations](Synthetic-Index-Catalog.md)
- [Five deep learning models and CatBoost ensembles](Deep-Learning-Models.md)
  - [Tuning 25 configurations on complete 120-day windows](Neural-Configuration-Study.md)
- [JEPA and auction representations](JEPA.md)
  - [Theory](JEPA-Theory.md) · [Ten research avenues](JEPA-Research-Plan.md) · [Forward experiments](JEPA-Experiments.md)
- [Feature selection · 50 studies](Feature-Selection.md)
  - [Methods](Feature-Selection-Theory.md) · [Four-window evidence](Feature-Selection-Results.md) · [Ensemble allocation](Feature-Selection-Ensembles.md) · [Later dates](Feature-Selection-Forward.md)
- [Validation and Baselines](Validation-and-Baselines.md)
- [Kaggle Inference](Kaggle-Inference.md)
- [Experiment Log](Experiment-Log.md)
- [Roadmap](Roadmap.md)
- [Code Style](../../CODE_STYLE.md)

## Research status

The repository includes a LightGBM baseline with current-row features, chronological
holdout evaluation, local inference, synthetic tests, and CI. Competition data and trained
models are stored locally. [Target EDA](Prediction-Target.md) now covers the official
training data. The [synthetic index study](Synthetic-Index-Weights.md#do-the-weights-improve-forecasts)
compares CatBoost forecasts across four forward windows using local competition data.
On those same windows, [adding a 25% temporal convolutional network forecast](Deep-Learning-Models.md#the-leading-blend-by-window)
reduced the full CatBoost model's pooled local validation MAE from 6.114594 to 6.110462 bps.
The [three-seed TCN replay](Neural-Configuration-Study.md#rechecking-the-original-ensemble)
used all eligible labels in each 120-day history and reduced the blend's local MAE to
**6.103314**. It narrowly beat the 101-input tree in the last window. The replay reused
previously examined dates. The [outlier study](Outliers-and-Robust-Learning.md) improved the
local result to **6.098856** using equal parts CatBoost and a Huber-trained TCN.
The [supervised S8 addition](JEPA-Experiments.md) reached **6.095948**. In the
[feature selection study](Feature-Selection.md), the same 101 S8 inputs remained preferred.
Giving S8 20% of the blend reached **6.093972** on these reused validation windows.
On [dates 450–479](Feature-Selection-Forward.md), 40/40/20 beat 45/45/10 on 22 of 30 dates
and lowered local MAE from **5.823233 to 5.821985**. We now use 40/40/20 as the local research default.
Only the original blend has a [Kaggle result](Kaggle-Inference.md#which-score-is-which).

[Code repository](https://github.com/aexsalomao/optiver-trading-at-the-close)
