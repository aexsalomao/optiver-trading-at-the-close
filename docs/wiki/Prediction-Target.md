# Prediction target: y

[← Project overview](Home.md) · [Competition and data](Competition-and-Data.md)

For each stock and observation time, we predict **the stock's return over the next
60 seconds relative to the synthetic index's return over those same 60 seconds**.
The training column is `target`, and its values are in **basis points (bps)**.
This is a regression problem with one numerical prediction per input row.
[Kaggle's data description](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data)
defines the label and the custom index constructed by Optiver.

## Definition and formula

Let $P_{i,t}$ be stock $i$'s weighted average price (WAP) at time $t$, and let $I_t$
be the synthetic index level. Both future values refer to $t+60$ seconds within the
same trading session. Then:

```math
y_{i,t} = 10{,}000\left(
\frac{P_{i,t+60}}{P_{i,t}}
- \frac{I_{t+60}}{I_t}
\right).
```

Equivalently, define the two simple returns:

```math
r^{stock}_{i,t} = \frac{P_{i,t+60}}{P_{i,t}} - 1,
\qquad
r^{index}_{t} = \frac{I_{t+60}}{I_t} - 1.
```

Their difference gives $y_{i,t} = 10{,}000(r^{stock}_{i,t} - r^{index}_t)$ because
the two subtracted ones cancel. The formula uses ratios and simple returns.
An independent description of the same formula appears in
[Hettich et al., ESANN 2024, section 4](https://www.esann.org/sites/default/files/proceedings/2024/ES2024-159.pdf).

| Symbol or field | Meaning |
| --- | --- |
| `stock_id` | Which stock the prediction concerns |
| `date_id`, `seconds_in_bucket` | Trading session and observation time |
| $P_{i,t}$ | WAP observed now |
| $P_{i,t+60}$ | That stock's WAP 60 seconds later |
| $I_t$, $I_{t+60}$ | Synthetic index levels at the same two times |
| `target` / $y_{i,t}$ | Realized relative return, expressed in bps |
| $\hat y_{i,t}$ | Our prediction, also expressed in bps |

For example, an observation at `seconds_in_bucket = 120` asks about the interval
from second 120 to second 180. Each observation starts its own forecast interval.

## What WAP represents

Kaggle's `wap` describes the best quotes in the non-auction order book. With best
bid and ask prices $p_b,p_a$ and their associated sizes $s_b,s_a$, it is:

```math
WAP = \frac{p_b s_a + p_a s_b}{s_b+s_a}.
```

The weights use the size on the opposite side of the book. For equal sizes, WAP
is the bid/ask midpoint; a larger bid size moves WAP toward the ask. This quote-based
measure differs from a transaction-volume average or the final auction clearing price.
Kaggle supplies normalized price fields relative to the stock's WAP at the start
of the auction period. A consistent scaling cancels in a same-stock price ratio.
See the [competition data description as displayed in a Kaggle notebook's Input Data tab](https://www.kaggle.com/code/jirkaborovec/optiver-pipe-2-3-xgboost-regression/data)
for the WAP equation and price normalization notes.

## Units, signs, and worked examples

One basis point is `0.0001` as a decimal return, or `0.01%`. Therefore 100 bps
equals 1%. The dataset already expresses `target` in bps: a prediction of `7.0`
means seven basis points of relative return. Do not multiply the supplied labels
by 10,000 again.

These are illustrative calculations, not measurements from the dataset:

| Stock's next 60-second return | Index's next 60-second return | Calculation in bps | Target |
| --- | --- | --- | --- |
| +0.12% | +0.05% | 12 − 5 | +7 |
| −0.02% | −0.10% | −2 − (−10) | +8 |
| +0.03% | +0.07% | 3 − 7 | −4 |
| +0.05% | +0.05% | 5 − 5 | 0 |

A positive target means the stock outperformed the index over the forecast interval.
A negative target means it underperformed. The second example has a positive target
even though the stock fell; the third has a negative target even though it rose.
A zero target means equal returns, including cases where both moved substantially.

For a concrete price-ratio calculation, suppose the stock's WAP goes from `100.00`
to `100.12` and the index goes from `200.00` to `200.10`:

```text
stock return = 100.12 / 100.00 - 1 = 0.0012
index return = 200.10 / 200.00 - 1 = 0.0005
target       = (0.0012 - 0.0005) * 10_000 = 7.0 bps
```

Our output estimates relative performance. It does not by itself determine the
stock's future dollar price or absolute direction; those also depend on the index move.

## What is available when we predict

The model receives current auction and order-book observations. The label depends
on future prices and is supplied only for training. Use Kaggle's existing `target`
column as the label; the synthetic index is custom, so replacing it with an equal-weight
average or a named public market index would define a different label.
[Kaggle's data description](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data)
is the authority for the dataset fields.

The `revealed_targets` API input exposes historical labels separately. The
[Kaggle discussion of its delivery mechanism](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/443275)
describes previous-day labels arriving at the start of a new day. Historical-label
features must reproduce their actual arrival time. The current baseline ignores
revealed targets.

The 60-second horizon does not make the immediately preceding row's label available.
For observations ten seconds apart, that earlier label still depends on prices
50 seconds ahead of the current observation. Also, shifting six rows is not a reliable
substitute for a 60-second time join: rows can belong to different stocks or days,
and a stock can have missing observations.

## How the prediction is scored

Kaggle evaluates mean absolute error over the evaluated predictions:

```math
MAE = \frac{1}{N}\sum_{j=1}^{N}|y_j - \hat y_j|.
```

Lower is better. Since both label and prediction use bps, MAE also uses bps.
For an actual target of `7` and a prediction of `4`, the absolute error is `3` bps.
An MAE of `5` means an average absolute relative-return error of five basis points;
it does not mean 5% error or 95% directional accuracy.
See [Kaggle's evaluation section](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview).

For absolute-error loss, a conditional median is an optimal point prediction. The
training-set median is therefore a useful constant baseline; zero is another useful
baseline, representing a prediction that the stock will match the index's return.
Neither baseline's performance is known here until measured on the official data.

## Implications for this repository

- [Training](../../src/optiver/train.py) reads `target` directly, removes non-finite
  labels, fits LightGBM with `regression_l1`, and reports MAE against zero and
  training-median baselines. A missing label must not be replaced with zero.
- [Features](../../src/optiver/features.py) use an explicit input allowlist that
  excludes `target`. Neither future WAP nor full-data target aggregates may enter
  the feature set.
- [Validation](Validation-and-Baselines.md) holds out complete later trading days.
  Nearby 60-second labels overlap, so random row splits can share future information.
  Any future within-day split must account for overlapping label intervals.
- [Inference](../../src/optiver/predict.py) returns the predicted target in its
  original bps scale, preserving input row order. The
  [Kaggle adapter](../../examples/kaggle_inference.py) assigns those values to the
  API's prediction frame without rescaling.

The project has synthetic pipeline checks, but no official-data target distribution,
validation MAE, or leaderboard result has been measured yet. The next data audit should
record finite/missing label counts and quantiles by stock, day, and auction time.

Reviewed against Kaggle competition material on 2026-12-09.
