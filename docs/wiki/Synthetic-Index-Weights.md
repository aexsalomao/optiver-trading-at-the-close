# Synthetic index weights and relative returns

[Home](Home.md) · [Prediction target](Prediction-Target.md) · [Feature deep dive](Feature-EDA-DeepDive.md#column-and-feature-interactions) · [25 research directions](Synthetic-Index-Catalog.md) · [Forward tests](#do-the-weights-improve-forecasts) · [Reproduce](#reproduce-the-study)

**The index weights tell us how much of each stock's return the target subtracts from everyone.** We can use them to remove a common move from our predictions, approximate the previous minute's target from visible WAPs and measure market-wide auction pressure.

**Start by centering the existing CatBoost forecasts.** For each complete batch, subtract $\sum_j w_j\hat y_j$ from every prediction. This helped in all four windows and reduced pooled unweighted MAE from **6.124087 to 6.122190 bps**. A refit with eight new features and half-strength centering scored **6.121896**. Its advantage over the simpler adjustment was uncertain on these same dates.

## What Pims recovered

[Pims's Kaggle discussion](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/442851) asks whether the custom benchmark in the [competition target](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data) behaves like a fixed-weight portfolio. The reconstruction below follows the supplied post and comments. All measurements and forward tests on this page use the local training CSV and stop at date ID 449.

Let $t$ be one day and auction second, $W_{i,t}$ the stock's WAP and $b_t$ the common forward index return in basis points. Then

$$
r_{i,t}=10^4\left(\frac{W_{i,t+60}}{W_{i,t}}-1\right),
\qquad y_{i,t}=r_{i,t}-b_t,
\qquad b^{(i)}_t=r_{i,t}-y_{i,t}.
$$

If a stock rose 8 bps and its target was +3 bps, that row implies a **+5 bps index move**. The same benchmark is subtracted from every stock in the batch. The subtraction of one turns a price ratio into a return. Those ones cancel when subtracting two returns.

| Step in the post | What it does | Safeguard in the local reproduction |
| --- | --- | --- |
| Shift WAP six places | On a regular 10-second grid, `(wap / wap.shift(6)).shift(-6)` gives $W_{t+60}/W_t$. | Join the same stock and day at **exactly** $t+60$. A missing row must never stretch the horizon or cross a day. |
| Back out the index | Subtract the supplied label from each realized stock return. | Keep both quantities in bps. The Polars version in the comments works in decimals by dividing the target by 10,000. |
| Average across stocks | Use $\bar b_t=\mathrm{mean}_i\,b^{(i)}_t$ as one estimate of the shared benchmark. | Keep one observation per day **and** second. Across later complete snapshots the mean within-batch standard deviation of the implied values was 0.00497 bps. Finite quote and label precision are plausible contributors. |
| Regress on stock returns | Each row of $X$ is a timestamp, each column a stock in numeric ID order. Regress $\bar b$ on these 200 returns with an intercept. | Exclude incomplete baskets, check rank and solve least squares on centered inputs. Zero-filling absent stocks can silently distort the benchmark. |
| Round and retest | Round each estimated coefficient to 0.001 and set the intercept to zero. | Check nonnegativity, sum, agreement with the posted vector and accuracy on **later** dates. No posted weight enters model training. |

This is a historical exercise. The near-perfect fit requires **realized future stock returns**. Those returns, the current label, and the inferred forward index return must stay out of the live inputs.

## What the data support

![The 200 stock weights by ID and the total benchmark share of each weight tier.](assets/synthetic-index/weights.png)

[Interactive weights](assets/synthetic-index/weights.html) · [All 200 stock IDs and unrounded fold estimates](assets/synthetic-index/weights.csv). Plot the first training fit's rounded coefficients against stock ID, then sum stocks with equal weights. The five 4% names are **41, 45, 112, 168, 191**. The five 2% names are **84, 88, 95, 175, 179**. Together these ten names carry 30%. The concentration is equivalent to $1/\sum_i w_i^2=75.19$ equally weighted names by that measure.

A 10 bps rise in a 4% constituent with every other return flat contributes 0.4 bps to the benchmark. Its own target would be +9.6 bps and the other stocks' targets −0.4 bps each. This illustrates why a large name's move matters even when predicting a small name.

### Does the relationship hold up over time?

Each regression uses only complete 200-stock baskets from the preceding 120 trading days. The first such snapshot appears on day 295. The earliest fold can therefore learn from just 33 complete days. The observed WAP grid ends at second 540, so **0–480** are the only usable forecast origins for this regression.

| Later dates | Fit baskets | Later baskets | Condition number | Max coefficient error vs post | Rounded index MAE (bps) | Equal-weight MAE (bps) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 330–359 | 1,617 | 1,470 | 77.35 | 0.00001231 | 0.000352 | 0.97452 |
| 360–389 | 3,087 | 1,421 | 61.16 | 0.00000635 | 0.000341 | 0.97809 |
| 390–419 | 4,508 | 1,470 | 55.32 | 0.00000566 | 0.000325 | 0.80292 |
| 420–449 | 5,733 | 1,421 | 54.81 | 0.00000343 | 0.000343 | 0.64188 |

**All four fits matched all 200 posted weights after rounding.** Over 5,782 later complete snapshots, rounded reconstruction scored $R^2=0.9999999941$ and **0.000340 bps MAE**. Unrounded OLS with its fitted intercept scored 0.000363 bps. Equal weights still gave $R^2=0.95987$, yet missed by **0.85002 bps** on average. [Recovery metrics](assets/synthetic-index/recovery.csv)

The centered design had rank 200 in every fit. The reported condition number is the largest divided by the smallest singular value. Correlated stocks can destabilize individual coefficients even at high $R^2$. Agreement across time, the coefficient errors and later reconstruction give stronger evidence here. Overlapping 60-second horizons and shared training days make these correlated tests. Future membership and weighting rules remain uncertain.

### Can averaging hide stock-specific errors?

Yes. Compare each $b_t^{(i)}$ directly with $w^\top r_t$ on the same 5,782 complete snapshots. Across stocks, MAE ranged from **0.00386 to 0.00416 bps**. The largest absolute average signed error was 0.000125 bps. The stocks agree closely, but using the average alone would understate the error on an individual row. [Per-stock diagnostics](assets/synthetic-index/by-stock.csv)

The benchmark's daily MAE ranged from 0.000228 to 0.000456 bps across 118 days. Days 388 and 438 had no complete return baskets. Day 388 also had no complete label batches. The tables show zero coverage separately from a measured zero error. [By date](assets/synthetic-index/by-date_id.csv) · [By auction second](assets/synthetic-index/by-seconds_in_bucket.csv)

### What about fewer stocks and the last six snapshots?

- **Earlier baskets.** Apply the first recovered vector retrospectively on 14,406 earlier snapshots with 191–199 stocks and complete returns for their active names. Summing only observed contributions missed by 0.06315 bps. Dividing by the observed weight mass cut that to **0.00733 bps**. This remains well above the full-panel error. Treat renormalization as an approximation. This check uses later weights on earlier dates and is excluded from the forward claims. [Results by active count](assets/synthetic-index/universe.csv)
- **Seconds 490–540.** The future WAP is absent. We can still test a necessary implication using completed historical labels. If $b_t=w^\top r_t$ and $\sum_i w_i=1$, then $w^\top y_t=0$. Mean absolute weighted label sums were **0.000271 bps** through second 480 on 5,830 complete label batches and **0.000274 bps** over the final 714 complete batches. The latter supports near-neutrality without directly verifying the unavailable future WAPs.

## Features we can compute live

At a given second, let $A_t(x)$ contain the stocks with a finite reading for signal $x$. For each signal compute two columns, a market average and a stock deviation.

$$
m_t(x)=\frac{\sum_{j\in A_t(x)} w_j x_{j,t}}{\sum_{j\in A_t(x)}w_j},
\qquad d_{i,t}(x)=x_{i,t}-m_t(x).
$$

The implementation names them `index_mean_<signal>` and `index_rel_<signal>`. It builds the synchronized cross-section **before** sampling training rows or filtering labels. Each mean includes the stock itself, consistent with the benchmark. With fewer than 30 finite readings or zero mass, leave the mean undefined. Missing local readings also have undefined deviations. The equal-weight comparison uses the same inputs and masks.

| Signal | Current or trailing input $x$ | What the deviation asks | Forward rank correlation range |
| --- | --- | --- | ---: |
| `trailing_60` | $10^4(W_t/W_{t-60}-1)$ within the stock-day | Has the stock just outperformed its benchmark? | −0.051 to −0.038 |
| `reference_gap` | $10^4(\mathrm{reference\_price}/W_t-1)$ | Is the auction reference unusually high relative to this stock's WAP, after removing common dislocation? | +0.091 to +0.111 |
| `book_pressure` | $(B-A)/(B+A)$ for bid and ask sizes | Is the bid queue unusually heavy relative to the basket? | −0.117 to −0.106 |
| `auction_share_revision_10s` | $\Delta_{10}[sI/(I+M)]$ using imbalance side, imbalance size and matched size | Is demand changing locally or across the entire auction? | +0.027 to +0.044 |

The weight-only test uses `index_weight` as a static numeric feature. The other eight columns express four signals in market and relative terms. Only the trailing simple return has a direct benchmark identity. Weighting book and auction signals is an economic hypothesis. These weights are distinct from [training sample weights](Prediction-Target.md#5-stockphase-weighting).

### A proxy for the previous label

$$
d_{i,t}(\mathrm{trailing\_60})\ \approx\ y_{i,t-60}.
$$

At second 300, use WAPs from seconds 240 and 300 to reconstruct the target **starting at 240**. The target starting at 300 still needs the future. Leave the first six readings undefined. The price-derived feature requires no live label release. It uses exact same-day lags and reverses the wide dataset's log-return transform before aggregation.

![Earlier target reconstruction error and high-minus-low next-target medians for four stock-relative signals.](assets/synthetic-index/signals.png)

[Interactive chart](assets/synthetic-index/signals.html) · [Lag accuracy](assets/synthetic-index/lag.csv) · [Thresholds, cell sizes and rank correlations](assets/synthetic-index/signals.csv)

**Left.** Compare the observable proxy with the earlier historical label on 1,175,902 matched rows. MAE was **0.00422 bps** with recovered weights versus **0.84704** with equal weights. The vertical axis is logarithmic. This check includes some incomplete return baskets and uses the stored feature precision.

**Right.** For each relative signal, learn its 20th and 80th percentiles on sampled training rows. Subtract the later median target at or below the low cut from the median above the high cut. In days 420–449, the strongest recent relative performers had a next-minute median of −0.52 bps versus +0.52 for the weakest. This is mild reversal. The larger reference and pressure contrasts can duplicate information in the existing model.

## Do the weights improve forecasts?

Use the same four chronological windows as the [wide feature study](Feature-EDA-DeepDive.md#what-the-states-add). Fit CatBoost on 250,000 sampled rows per preceding 120 days with the original bps target, stock–phase training exponent 0.25, MAE loss, depth 7, 2,400 trees, seed 2026 and GPU. Keep the 101-feature control fixed. Compare one new stock weight, eight equal-weight context features, and eight index-weighted context features. Each variant is a separate refit.

Predict all **1,320,000** rows of the 6,600 live batches, including 56 without a finite label. Only after computing batch adjustments score the same **1,319,944** labeled rows. Positive gain means lower unweighted MAE than the indicated control.

| CatBoost setup | MAE (bps) | Gain vs wide | 95% block interval for gain | Windows ahead |
| --- | ---: | ---: | ---: | ---: |
| Wide control | 6.124087 | — | — | — |
| Add only `index_weight` | 6.124156 | −0.000069 | [−0.000177, +0.000038] | 1/4 |
| Add eight equal-weight features | 6.123140 | +0.000947 | [+0.000303, +0.001607] | 3/4 |
| Add eight index-weighted features | 6.123020 | +0.001067 | [+0.000481, +0.001638] | 3/4 |
| Wide, full equal center | 6.123296 | +0.000791 | [−0.000399, +0.001978] | 2/4 |
| **Wide, full index center** | **6.122190** | **+0.001897** | **[+0.000970, +0.002832]** | **4/4** |
| Wide, full orthogonal projection | 6.123192 | +0.000895 | [+0.000655, +0.001121] | 4/4 |
| Equal-weight features, half index center | 6.122045 | +0.002042 | [+0.001217, +0.002937] | 4/4 |
| **Index-weighted features, half index center** | **6.121896** | **+0.002191** | **[+0.001440, +0.002952]** | **4/4** |

**Where the benefit came from.** On the same unadjusted model, full index centering beat full equal centering by **0.001107 bps** [0.000576, 0.001624]. Among the two feature refits, changing only the aggregation weights saved **0.000120** [−0.000386, +0.000582] and won two windows. The data support using the weights to adjust predictions more clearly than using them to replace every market average.

### Does the previous return help on its own?

[Direction 06](Synthetic-Index-Catalog.md#b-price-auction-and-liquidity) has a particularly strong reconstruction result. To isolate its forecast value, add **one column** to the wide model and leave the forecasts uncentered. The control already includes the stock's trailing 60-second WAP log return. The added column subtracts a market average from the trailing simple return. All four alternatives use the same rows and capacity.

- **Numerical** passes the relative return in bps, leaving unavailable observations missing.
- **Categorical** uses four nominal codes. Code 0 means no observation, 1 means at or below training P20, 2 means above P20 through P80, and 3 means above P80. Fit both cutoffs on finite training values separately for each window and weighting method. The first six snapshots of each day have no 60-second history.

| Added relative return | MAE (bps) | Gain vs wide | Windows ahead |
| --- | ---: | ---: | ---: |
| Equal, numerical | 6.124036 | +0.000051 | 3/4 |
| Index, numerical | 6.124024 | +0.000063 | 3/4 |
| Equal, categorical | 6.124182 | −0.000095 | 1/4 |
| Index, categorical | 6.124127 | −0.000040 | 1/4 |

![The paired intervals for both representations and both averages all cross zero.](assets/synthetic-index/lag-refits.png)

[Interactive comparison](assets/synthetic-index/lag-refits.html) · [Lag study code](../../analysis/index_lag.py) · [Category counts and training cutoffs](assets/synthetic-index/lag-states.csv) · [Paired refit scores](assets/synthetic-index/lag-refits.csv)

Each dot is the pooled reduction in MAE for the first model in the legend against the second. Lines show paired 95% day-block intervals. **Every interval includes zero.** Switching the numerical lag from equal to index weighting saved just 0.000012 bps [−0.000109, +0.000126]. The index-weighted category increased error in three windows. Retain the numerical lag for diagnostics and deprioritize the four-state version. The isolated test leaves open whether the lag helps in combination with other signals.

### Why adjust the model output?

The target is almost weight-neutral. Forecasts from an unconstrained model need not be. For the full 200-stock prediction vector $p$, compute $c=w^\top p$ from the current predictions alone. We tested three adjustments.

| Adjustment | Formula | What changes |
| --- | --- | --- |
| Equal center | $p_i-\lambda\,\mathrm{mean}_j p_j$ | Removes part or all of the simple average. This is a control for generic centering. |
| Index center | $p_i-\lambda c$ | Applies a common correction. A full correction preserves all pairwise differences and sets the weighted sum to zero. |
| Orthogonal projection | $p_i-\lambda w_i c/\sum_j w_j^2$ | At full strength this is the smallest Euclidean change that sets the weighted sum to zero. Larger constituents absorb more of the adjustment. |

We tested $\lambda=0.5$ and $1$. Exact neutrality need not minimize MAE. For example, if three equally weighted stocks have equally likely return vectors given by the three permutations of $(2,-1,-1)$, every realization sums to zero. Each stock's conditional median is −1. Enforcing a zero sum on those medians worsens expected absolute error.

If the current predictions average **+0.30 bps** under the index weights, full centering changes +1.20 to +0.90 and −0.70 to −1.00. The rank order is unchanged.

<details>
<summary>Polars example for one synchronized batch</summary>

Supply a frozen mapping from the matching training fold. The fallback returns the original wide forecasts when coverage is incomplete.

```python
import polars as pl


def center_batch(batch: pl.DataFrame, weights: pl.DataFrame) -> pl.Series:
    # batch contains stock_id, date_id, seconds_in_bucket and prediction
    if batch.select("date_id", "seconds_in_bucket").unique().height != 1:
        raise ValueError("Expected exactly one snapshot")
    p = batch["prediction"]
    if batch.height != 200 or batch["stock_id"].n_unique() != 200:
        return p
    w = batch.select("stock_id").join(
        weights.select("stock_id", "index_weight"),
        on="stock_id",
        how="left",
        validate="1:1",
        maintain_order="left",
    )["index_weight"]
    if w.null_count() or not w.is_finite().all() or abs(w.sum() - 1) > 1e-10:
        return p
    if p.null_count() or not p.is_finite().all():
        raise ValueError("Check model output before centering")
    return p - (w * p).sum()
```

</details>

![Paired forward MAE gains for each CatBoost feature set and centering method.](assets/synthetic-index/gains.png)

[Interactive comparison](assets/synthetic-index/gains.html) · [All tested settings and matched comparisons](assets/synthetic-index/scores.csv) · [MAE by time and index concentration](assets/synthetic-index/segments.csv)

Each heatmap cell is the average of control absolute error minus candidate absolute error on the same rows. Everything in the plot uses the unchanged wide model as reference. The CSV also compares each correction with its own unadjusted model. Intervals use 1,999 paired resamples of circular five-day blocks within each window. They describe day variation conditional on the fits. They omit retraining variability and selection across settings.

### What to carry forward

1. **First choice for an existing model.** Try full index centering on complete batches. On the wide control it saved 0.00446 bps in the last six snapshots and 0.00158 earlier. The orthogonal projection increased MAE for the ten heaviest stocks by 0.00233 bps despite an overall gain.
2. **Candidate for the next refit.** Keep the eight market and relative columns together with half index centering. Gains versus the original control were 0.001241, 0.001384, 0.003614 and 0.002525 bps in date order. The net edge over centering the old forecasts was just **0.000294** [−0.000269, +0.000827] and reversed in the last window. Next, remove one signal pair at a time to see which ones the joint model relies on.
3. **Deprioritize the standalone weight.** Stock ID already distinguishes the names. A weight is a benchmark exposure, with no direct implication that the row deserves more influence in the MAE objective.

**Why prefer the simple correction?** On the 64,228 rows with absolute target above the corresponding training sample's P95, full centering saved **0.00477 bps** against wide. The refit with half centering saved **0.00154**. For the ten heaviest stocks the gains were 0.00392 and 0.00340. These are descriptive slices of the same evaluation. Tail membership is known only after outcomes arrive.

The 32 CatBoost fits use one seed on reused development windows. The existing inference pipeline is unchanged.

**Follow-up.** The [25-direction catalogue](Synthetic-Index-Catalog.md#evidence-and-priorities) tests market features as numerical and nominal inputs. It also [tests the raw-return decomposition](Synthetic-Index-Catalog.md#25-target-aligned-auxiliary-predictions) on matched training rows. The wider research set did not establish a reliable improvement over centered wide.

## Questions from the discussion

**Why one index for all stocks?** The benchmark is a common return for that time interval. Averaging $r_i-y_i$ reduces discrepancies among the row estimates. To turn predicted stock returns into relative predictions, subtract the same estimated benchmark from every name in the full basket. With perfect weights, a common additive stock-forecast error cancels. A large error on one heavy constituent can contaminate all names.

**Can we forecast the stock and index separately?** A coherent alternative is to learn raw simple returns $\hat r$ and output $\hat r_i-w^\top\hat r$. The training WAP endpoints only cover origins through 480 s. This would change label coverage and the loss being optimized. The median of a difference generally differs from the difference of medians. This alternative was not part of the direct-target refits.

**Can we invert the labels to recover all stock returns?** Write $y=(I-\mathbf 1w^\top)r$. Since $w^\top\mathbf 1=1$, the matrix annihilates $\mathbf 1$ and has rank 199. Both $r$ and $r+C\mathbf 1$ yield the same $y$. Relative differences are identified. The common level requires an independent anchor, such as a known realized index return or one stock return. A direct solve can explode when rounding makes the matrix barely nonsingular. A pseudoinverse chooses a convention for the missing level.

**Does this imply a fixed weighted average of WAP levels?** No. For an index of fixed quantities $q_i$ and comparable prices $P_i$, its return weights are $q_iP_{i,t}/\sum_j q_jP_{j,t}$ and can drift. The experiment recovers an empirical relation between **returns**. The competition's normalized WAP levels alone cannot establish its full construction.

**Can we use this with changing membership?** Key the map by stock ID, check coverage and monitor available weight mass. The feature builder refuses unknown IDs. For incomplete or unfamiliar batches, fall back to an independently validated model without index features and skip full-basket centering. Review the mapping using newly completed historical periods. No forward evidence here establishes performance for a different universe.

## Reproduce the study

Run from the repository root with the [local competition data](../../data/README.md). Skip the first line when the wide archive and fold files are current.

```powershell
uv run --locked --group eda --group catboost python -m analysis.optiver_catboost --build-only
uv run --locked --group eda --group catboost python -m analysis.synthetic_index --device GPU
uv run --locked --group eda --group catboost python -m analysis.index_report
uv run --locked --group eda --group catboost python -m analysis.index_lag --device GPU
uv run --locked --group eda --group catboost python -m analysis.index_charts
```

The [builder and CatBoost runner](../../analysis/synthetic_index.py) saves fold-specific weights, augmented datasets and full-batch forecasts under `artifacts/synthetic-index/`. Use `--build-only` and then the [report](../../analysis/index_report.py) with `--audit-only` to check the reconstruction without training a booster. The [figures](../../analysis/index_charts.py) use aggregate tables only. The preferred production feature set remains separate from these research files. CPU fits and GPU reruns can differ.
