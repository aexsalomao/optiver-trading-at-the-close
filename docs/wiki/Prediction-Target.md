# Prediction target: y

[← Project overview](Home.md) · [Competition and data](Competition-and-Data.md)

**Predict each stock's next 60-second return minus the synthetic index's return, in basis points.**

```math
y_{i,t} = 10{,}000\left(
\frac{P_{i,t+60}}{P_{i,t}}
- \frac{I_{t+60}}{I_t}
\right)
```

`P`: stock WAP. `I`: Optiver's custom index. `t`: current observation time.
One basis point is `0.01%`; the supplied `target` is already in bps.

| Stock return | Index return | Target | Interpretation |
| ---: | ---: | ---: | --- |
| +0.12% | +0.05% | +7 bps | Outperformed |
| −0.02% | −0.10% | +8 bps | Outperformed despite falling |
| +0.03% | +0.07% | −4 bps | Underperformed despite rising |
| +0.05% | +0.05% | 0 bps | Matched the index |

## Target EDA

<!-- TARGET_EDA_START -->

Data: **5,237,980 rows** · **200 stocks**
· **481 days**.
Finite labels: **5,237,892**.
Missing/non-finite: **88**.

| Target statistic | bps |
| --- | ---: |
| Mean | -0.048 |
| Median | -0.060 |
| Standard deviation | 9.453 |
| 1st / 99th percentile | -25.65 / 25.99 |
| Minimum / maximum | -385.29 / 446.07 |
| Zero-prediction MAE, full training data | 6.408 |

### Distribution and tails

![Target distribution and tail probabilities](assets/target/distribution.png)

Central histogram shows 99% of finite labels; tail plot uses all finite labels.
**4.19%** have `|y| > 20 bps`.

### Auction time

![Target quantiles and magnitude by auction time](assets/target/by-time.png)

Band: 10th-90th percentiles. Largest mean `|y|`: **9.49 bps**
at **270 seconds**.

### Trading day

![Target quantiles and magnitude by trading day](assets/target/by-day.png)

Daily zero-prediction MAE ranges from **4.43 to 13.57 bps**.
`date_id` preserves trading order; it is not a calendar date.

### Stock and auction time

![Mean absolute target by stock and auction time](assets/target/stock-time.png)

Each cell averages `|y|` over trading days. IDs are anonymous stocks.

### Serial dependence

![Target correlation at exact time lags](assets/target/lag-correlation.png)

Matched by stock, day, and exact elapsed seconds. Overlapping 60-second labels
can be correlated; these historical labels are not necessarily available as features.

[Interactive report — download HTML and open](assets/target/target-eda.html) ·
[Counts, quantiles, and data fingerprint](assets/target/summary.json)

PNG previews render on GitHub. The HTML report provides Plotly hover and zoom.

<!-- TARGET_EDA_END -->

## WAP and scoring

WAP uses the best quotes in the non-auction book, weighted by opposite-side sizes:

```math
WAP = \frac{p_b s_a + p_a s_b}{s_b+s_a}
```

Lower mean absolute error is better; the score is also in bps:

```math
MAE = \frac{1}{N}\sum_{j=1}^{N}|y_j - \hat y_j|
```

Predicting zero means “match the index's return.” Its MAE equals mean `|target|`.

## Modeling implications

- Use the supplied `target`. Missing labels are not zero.
- Hold out complete later days; nearby 60-second label windows overlap.
- A lagged target can still depend on future prices. Match the API's actual label availability.
- Preserve row order and the bps scale during inference.

## Reproduce

```powershell
uv run --group eda python analysis/target_eda.py --data data/raw/train.csv
```

Polars for analysis; Plotly `graph_objects` for figures. Only aggregate plots and
statistics are tracked. Raw data stays in ignored `data/raw/`.

[Kaggle data and target definition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data) ·
[Evaluation](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview) ·
[Historical label delivery](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/443275)
