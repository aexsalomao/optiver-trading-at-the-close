# Optiver — Trading at the Close

A research workspace for the [Kaggle Optiver competition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview).
Use the code repository for executable work, this wiki for research decisions, and
GitHub Projects for the roadmap.

- [Getting Started](Getting-Started.md)
- [Competition and Data](Competition-and-Data.md)
- [Prediction Target: y](Prediction-Target.md)
- [Validation and Baselines](Validation-and-Baselines.md)
- [Kaggle Inference](Kaggle-Inference.md)
- [Experiment Log](Experiment-Log.md)
- [Roadmap](Roadmap.md)
- [Code Style](../../CODE_STYLE.md)

## Initial state

The repository includes a LightGBM baseline with current-row features, chronological
holdout evaluation, local inference, synthetic tests, and CI. Competition data and trained
models are intentionally stored locally. Official-data MAE and leaderboard results have
not yet been measured.

[Code repository](https://github.com/aexsalomao/optiver-trading-at-the-close)
