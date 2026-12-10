# Validation and baselines

[← Project overview](Home.md)

The [target definition](Prediction-Target.md) explains the 60-second forecast horizon,
its units, and why label availability matters for validation.

## Initial protocol

Hold out the last 30 labeled `date_id` values and train on all earlier days. Never
randomly split auction rows: stocks share timestamps, and nearby labels overlap.
The split keeps complete days together even when input rows arrive unsorted.

The initial features contain an explicit input allowlist plus spread, book imbalance,
auction imbalance, signed imbalance size, and WAP/reference-price gap. All are derived
from the current row. There are no target aggregates, forward fills from future rows,
cross-day rolling windows, or full-data normalization fits.

## Metrics and artifacts

`metrics.json` records holdout MAE, zero-prediction MAE, training-median MAE, row counts,
day boundaries, feature names, seed, fitted parameters, and selected boosting iteration.
`validation_predictions.csv` supports error analysis by stock and auction time.

The holdout is used for early stopping, so its MAE is a development estimate. The
saved model excludes holdout days from fitting. Before final inference, freeze parameters,
evaluate on fresh walk-forward folds, and implement a separately documented all-data refit.

## Next improvements

- Validate across several chronological folds with a fixed experiment protocol.
- Measure missingness and errors by stock, day, and auction time.
- Add causal lags grouped by stock and day, matching the streaming API's available history.
- Compare numeric versus categorical stock IDs and feature ablations.
- Record actual runtime and memory before increasing model complexity.

No official-data score is claimed by the scaffold.

The [auction lag case study](Case-Optiver-Auction-Lag.md) reports a separate fixed-budget forward development comparison using the current-row feature builder.
