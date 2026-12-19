# What makes a field worth keeping?

[Feature selection](Feature-Selection.md) · [Evidence and reproduction](Feature-Selection-Results.md)

The decision here is whether to pay for a field, given the other fields and the learner we will actually use. The competition scores the absolute error on each stock's return relative to the synthetic index over the next 60 seconds. An estimator of the conditional median is the natural point forecast under this loss. A field can tell us that the next minute will be turbulent without telling us which side of zero its median will fall on.

## Four questions with four answers

1. **Availability.** Can we reproduce the value from the auction snapshot, contemporaneous peers and history available before prediction? Late labels, a mapping fitted on future dates and a full-day statistic invalidate a real-time claim.
2. **Dependence.** Does knowing this field change the distribution of the target? Mutual information can detect a change in scale. A binned estimate depends on the partition and sample size.
3. **Incremental utility.** Can the learner lower forward error after retraining with the field? A new basis function can simplify a decision boundary even when its inputs already contain all its information.
4. **Portfolio of forecasts.** Does moving the component forecast closer to the target help the combined forecast? For absolute error, the direction of the existing residual matters. Averaging can eliminate a useful offset.

For a training algorithm $A$, subset $S$, training history $H_s$ and forward rows $V_s$, define

$$
R_s(A,S)=\frac{1}{|V_s|}\sum_{i\in V_s}|y_i-\hat f_{A,H_s,S}(x_i)|,\qquad
G_s=R_s(A,S_{\rm control})-R_s(A,S).
$$

A positive gain saves basis points of MAE. A milli-bp in the figures is 0.001 bp. When a rule estimates $S_s$ anew each month, we evaluate the rule. Copying a list chosen after seeing all four months would answer a different question. The [feature selection overview by Guyon and Elisseeff](https://jmlr.org/papers/v3/guyon03a.html) discusses how objective and learner shape the choice of subset.

## Exactly which rows?

| Inclusive training dates | Eligible labels | Fast screen | Forward dates | Scored rows |
|---|---:|---:|---|---:|
| 210–329 | 1,315,269 | 95,656 | 330–359 | 330,000 |
| 240–359 | 1,316,919 | 95,776 | 360–389 | 329,945 |
| 270–389 | 1,318,514 | 95,892 | 390–419 | 330,000 |
| 300–419 | 1,319,889 | 95,991 | 420–449 | 329,999 |

The 55 ten-second snapshots per date contain up to 200 stocks. Forward predictions cover all 1,320,000 slots, including the 56 with unavailable targets. We remove those labels **after** applying the same basket correction to every forecast. For weights estimated before the window, it subtracts $\sum_j w_j \hat y_{jt}$ at each timestamp. This is a fixed forecasting convention. It does not follow from optimality under absolute loss. The single-field and two-way lookup diagnostics are explicitly uncentered.

Dates are disjoint **for scoring**. Adjacent training histories overlap by 90 days. We reused these development dates from the [deep learning](Neural-Configuration-Study.md), [outlier](Outliers-and-Robust-Learning.md) and [JEPA](JEPA-Experiments.md) studies. The search stopped at 449. The [later comparison](Feature-Selection-Forward.md) tested two fixed allocations separately on 450–480. Earlier component studies had already examined 450–479.

## What went into X?

The [ordered manifest](assets/neural/inputs.csv) is the contract. The fold archives carry normalized float16 measurements, signed log transforms for selected sizes, capped standardized inputs, missing values, categorical level offsets and an unknown code. Every recipe has one zero-based ID. Treat a count as logical fields. Missing masks, embeddings, clock encodings and a model's fixed context can increase its actual input dimension.

- **Original 101** means the existing wide auction panel, including stock and clock. The first 13 give the raw control. The first 35 give a smaller prefix control.
- **Full 1,384** means all 1,032 numerical and 352 nominal fields. This panel permits historical model forecasts and their derivatives. Its score partly measures stacking.
- **Independent 1,252** removes 122 CatBoost-derived fields and ten related controls. Historical target statistics and label-informed features can remain. “Independent” here only describes exclusion of that model lineage. Statistical independence is not assumed.
- **Unique independent** keeps one training representative per encoded equivalence class in that panel. All $k$-field comparisons reserve stock and clock unless stated. A tie falls back to manifest order for stable sorts. The raw 85-field nested search has its own controls.

All scores are conditional on the existing [neural archive construction](../../analysis/tune_panels.py). The reporter rechecks timestamp keys, labels, finite predictions and basket centering. These checks cannot establish that every upstream stack or external input can be rebuilt live. Preserve historical out-of-fold predictions for supervised training features and verify causal release timing before deployment. The study never uses the forward diagnostic columns `gain` or `days` to rank fields.

## Why several levels of evidence?

| Code prefix | Fitted experiment | Valid interpretation |
|---|---|---|
| `path_` | Common additive ridge screen, four snapshots daily, full forward evaluation | Compare many candidate sets cheaply under a controlled model |
| `wrap_` | Nested static-group selection, then a ridge refit on all eligible history | Test a specific stopping and search rule |
| `cb_` | 128-tree depth-six GPU CatBoost with native categoricals, full history | Paired changes within a fixed, smaller tree budget |
| `s4_` and `s8_` | Supervised four- or eight-epoch temporal convolutional network from the JEPA study | Sensitivity to training horizon and panel |
| `a5_` | Five epochs of TCN configuration A with Huber 6 and a constant seven-channel sequence stream | Effect of changing the tabular stream on a second architecture |

The fast screen splits the 55 clock positions into four contiguous strata and draws one timestamp per stratum per day, seed 7125. It retains all eligible stocks at each selected time. The shared sample lets us compare selectors without a different set of rows for each one. It undersamples rare auction events. No forward window is subsampled.

### Common readout

Numeric training deciles collapse repeated edges and reserve a missing bin. Nominal fields retain the 15 most frequent levels plus a fallback. For training quarter $q$ and state $b$, the lookup for each field is

$$
z_{jb}^{(-q)}=\frac{\sum_{i\notin q}\mathbf 1[B_{ij}=b]\operatorname{clip}(y_i,-12,12)}
{500+\sum_{i\notin q}\mathbf 1[B_{ij}=b]}.
$$

Excluding the row's 30-day block avoids using its own target in the lookup. Other training blocks can be later than that row. This is a cross-fitted basis within one historical batch. Only the outer evaluation is forward. The validation lookup uses all four historical blocks. Standardize the columns using training values, floor the standard deviation at 0.05, cap at ±6 and solve

$$
\hat\beta_S=(Z_S^\top Z_S/n+\lambda I)^{-1} Z_S^\top y_{\rm clipped}/n,\quad \lambda=0.5.
$$

Use a linear solve for each subset. Scoring always uses the original target. Binning discards resolution and gives category frequency an important role. The raw numeric PCA, constant-static group experiments and full refits separately test the influence of representation.

### Search and deployment

For the nested wrappers, restrict the universe to 85 static inputs to avoid inner folds inheriting future fitted transforms. Three chronological splits use days 1–60, 1–80 and 1–100 with the following 20 days for each score. Normalize separately by prefix, subtract an equal-stock mean within each inner snapshot and choose by mean inner MAE. Refit on the full 120 days with historical basket weights for the outer score. The change of centering and sampling can matter. See [Varma and Simon on evaluating tuned choices](https://pubmed.ncbi.nlm.nih.gov/16504092/).

Other selectors use specified rankings and budgets. Their forward curves are a sensitivity analysis. Picking the lowest point and quoting the same score as a fresh performance estimate would introduce selection bias. The online replay chooses next month's rule using only previously completed windows.

### Uncertainty and promotion rule

Pool sum of absolute errors divided by finite label count. Resample six five-day blocks with replacement inside each forward window, jointly for every arm, 5,000 times with seed 5527. This retains within-day dependence and overlapping 60-second labels. Report percentile intervals, win counts and the day distribution. Sensitivity checks use blocks of one and ten days. For the fixed 10% replacement, a second band adds and subtracts the 95th percentile of the largest absolute centered bootstrap deviation over all reported arms.

These are **fixed-forecast** intervals. They omit retraining uncertainty, alternative analysis choices and future structural breaks. Four windows are too few to establish stationarity. Inspect absolute changes, seed variability, regime slices, operational dependencies and numerical cost before considering promotion. Require a forward replication on new dates before treating a small apparent benefit as durable.
