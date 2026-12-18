# Outliers and robust learning in the Optiver closing auction

[Home](Home.md) · [Feature EDA](Feature-EDA-DeepDive.md) · [Target](Prediction-Target.md) · [Neural baseline](Neural-Configuration-Study.md) · [All ablations](assets/outliers/ablations.csv) · [Reproduce](#reproduce-the-study)

**Keep the large moves. Change how the network learns from them.** The strongest result in these experiments was a 50/50 blend of the existing CatBoost and a temporal convolutional network (TCN) trained with Huber loss at 6 basis points. It scored **6.098856 MAE** across the four forward windows, down from **6.103314**. On the later 30 dates the corresponding scores were **5.825402** and **5.828436**. Most of the improvement came from the blend weight. These are local results on previously studied dates. The later estimate is positive but imprecise.

| Question | What the evidence supports |
|---|---|
| Does the tail dominate the competition score? | Large outcomes made up 1.01% of scored rows, 7.24% of absolute error and 27.82% of squared error. Optimizing around a few dramatic events can easily cost more elsewhere. |
| Should we discard unusual training rows? | Keep them unless an integrity check establishes a problem. Each of four targeted removal rules lost to its random control on pooled MAE. |
| What did the strongest feature experiment teach us? | Preserve the original measurements and append deviations relative to each stock and auction phase. Replacing measurements with those deviations hurt every window of the smaller network. See the [transfer check](#transfer-to-the-larger-network). |
| Should we clip? | Leave validation targets untouched. A ±20 bp training cap changed zero scored TCN predictions. Tightening the feature cap from six to three standard deviations hurt all five full-panel networks on pooled MAE. |
| Can we see an extreme event coming? | We can rank risk. The high-risk decile had about 43 times the event rate of the low-risk decile. The same risk model barely distinguished up from down on realized large moves. |

![Paired gains from changing the blend weight and the loss, with cumulative contributions from body and tail rows](assets/outliers/decision.png)

[Interactive result](assets/outliers/decision.html) · [Study design](#study-design) · [01–07 Inputs](#input-extremes) · [08–12 Outcomes](#target-extremes) · [13–16 Influence](#where-errors-come-from) · [17–21 Feature treatments](#feature-treatments) · [22–25 Learning and blending](#robust-learning) · [Decisions](#decision-record)

## Study design

Each row is one stock at one ten-second update in the closing auction. The [target](Prediction-Target.md) is the stock's next 60-second weighted average price (WAP) return less a synthetic market return, scaled by 10,000. One basis point (bp) is 0.01%. We evaluate **unweighted mean absolute error on the original target**. Every comparison uses the same finite labels. An extreme value can be unusual for a stock, inconsistent with a data rule, influential in training, or costly to forecast. Each claim requires a different check.

| Train dates | Forward dates | Train labels | Scored labels | Training P99 of absolute y, bp | Tail rows | Reference MAE |
|---|---|---:|---:|---:|---:|---:|
| 210–329 | 330–359 | 1,315,269 | 330,000 | 30.733 | 3,728 | 6.140830 |
| 240–359 | 360–389 | 1,316,919 | 329,945 | 30.791 | 3,930 | 6.378491 |
| 270–389 | 390–419 | 1,318,514 | 330,000 | 31.670 | 3,599 | 6.309482 |
| 300–419 | 420–449 | 1,319,889 | 329,999 | 32.420 | 2,070 | 5.584499 |

The **reference** is the [three-seed A5 replay](Neural-Configuration-Study.md#rechecking-the-original-ensemble) with 75% archived 1,384-input CatBoost and 25% independent 1,252-input TCN. A5 means configuration A at epoch five. The TCN excludes tree forecasts. The tree is frozen from the earlier sampled study. All new model fits use the preceding 120 days of eligible training rows, with zero training weights for removal experiments. No new 250,000-row model cap was applied.

- **Timing.** Fit thresholds, scales, detectors and index weights on history. Same-time features require a full incoming snapshot. Lags reset at the stock-day boundary. We center each forecast by subtracting its [synthetic-index weighted mean](Synthetic-Index-Weights.md) across the 200 stocks. The 56 rows with missing labels stay in those baskets and leave the score. The six final updates stay in validation.
- **Definitions.** Unless specified, a **tail** row has $|y|>Q_{.99,\mathrm{train}}(|y|)$. The **body** contains all other finite targets. The **X flag** uses the calibrated training P99 rule in study 03. The separate fixed 20 bp event gives risk forecasts a comparable definition over time. Tail membership is known only after the outcome.
- **Scoring.** Pool absolute errors by label count. Average predictions across seeds before computing loss. In tables, **gain = control MAE − treatment MAE** in bp. Positive is better. Some plots multiply gains by 1,000 to make small effects legible. A win is a strictly positive gain.
- **Uncertainty.** Resample paired, non-overlapping five-date blocks 5,000 times within each 30-date window, retaining all stocks and ticks together. Report percentile intervals. The [simultaneous bands](assets/outliers/bands.csv) also use the 95th percentile of the maximum absolute standardized bootstrap deviation within each model and seed-count group, with 1-, 5- and 10-date blocks. They help assess the width of the search. They condition on the fitted models and do not cover every research choice or dependence across rolling training sets.
- **Selection.** Rank on dates 330–449. Replay four screen winners, the best alternative TCN cap and the better of two TCN transfer treatments using seeds 2026–2028. Fit on 330–449 for the later check on 450–479. That period has appeared in previous research. Follow-up blending and feature transfer are exploratory. There is no new hidden-test score.

### Three different model comparisons

| Setting | Matched control | What changes |
|---|---|---|
| Broad screen | 28 source fields including stock ID, missingness indicators, stock embedding, 96 and 48 hidden units, weighted absolute loss. One seed **6.136981**, three seeds **6.133970** | 107 alternatives including individual experts and mixtures. Keep network width, empty input slots, initialization, minibatch order and training schedule fixed. |
| Tree check | Original 101 fields, CatBoost MAE, depth 6, 128 iterations, learning rate 0.065. **6.124245** | Input caps, label caps, risk priors or robust features. This is a smaller, separately fitted tree. |
| Neural transfer | Original five architectures on 1,384 inputs and independent TCN on 1,252. A5 uses full eligible histories. | Change one cap, transformation or training objective. Reuse the same tree in each blend. |

The small network uses SiLU, layer normalization, dropout 0.1, AdamW, peak learning rate 0.003, a one-cycle schedule, gradient norm cap 1, batch size 8,192 and three epochs. The starting weights follow the original stock × auction-phase inverse-count rule with exponent 0.25, bounded before final normalization. Its original phase boundaries are 240, 300 and 480 seconds. For the new anomaly diagnostics we separately distinguish pre-release, observable forward WAP and final six ticks at 300 and 490. The screen uses standardized inputs without a global cap in the control. The archived TCN already caps at ±6. Gains between these controls are not directly interchangeable.

## Input extremes

### 01 · Which columns actually hit the limits?

The [raw profile](assets/outliers/raw.csv) covers all 13 inputs plus the label. Treat stock, clock and side as support checks. In the four evaluation windows, imbalance size ran from zero to 2.98 billion and matched size reached 7.33 billion. Ask size reached 51.8 million versus 9.85 million for bid size. The raw far price reached 2.614455 with the largest WAP only 1.077675. A common numerical cutoff across these fields has no economic interpretation.

We rebuilt all **1,032 numeric and 352 nominal fields** before the panel's final normalization. The [field inventory](assets/outliers/fields.csv) includes support, missingness, quantiles, median absolute deviation (MAD), skew, excess kurtosis, zero rates, new category counts and cap hits. After the original size transformations, 1,871,662 of 1,266,100,811 observed numeric validation cells exceeded six training standard deviations, about 0.148%. Fifty or 51 numeric fields had zero training MAD in each window. Unseen nominal values contributed 0, 990, 0 and 418 cells. Counts are cells, so several columns can flag the same row.

**A valid rare state can trigger the cap.** `forecast_ends_at_cross` equals one at second 540. An indicator with prevalence $p=1/55$ takes the standardized value $\sqrt{(1-p)/p}=\sqrt{54}$ when active. All 24,000 occurrences crossed six. Keep that information and handle unseen categories explicitly. A standardized extreme alone is poor evidence of a bad quote.

![Numeric fields reaching the cap and the frequency by source](assets/outliers/fields.png)

[Interactive field audit](assets/outliers/fields.html) · [Field definitions and sources](assets/neural/inputs.csv)

### 02 · Can we identify corrupt records?

Across 1,320,000 visible rows we found no crossed or locked markets, nonpositive observed prices, negative sizes, invalid sides, side/size contradictions or WAP outside the spread by more than $10^{-6}$. Of **110 rows with missing WAP**, 56 lacked targets and **54 still counted toward MAE**. Preserve the masks. A blanket complete-case filter would alter the scored population.

Both indicative prices were absent before second 300. At or after release, near price was missing 50 times and far price 7,673 times. Matched amount fell on 109,970 within-stock updates, so enforcing a nondecreasing series would rewrite real observations without a verified accounting rule.

One example is stock 31, date 349, second 450. Its far price was **16,328 bp** above WAP and the subsequent relative move was **+19.51 bp**. The 1,124 scored observations beyond a 1,000 bp absolute far gap had blend MAE 9.17 bp. The far indication can move greatly even when the next tradable-price move is modest. Investigate provenance before substituting a quote.

The [event traces](assets/outliers/events.csv) align the first observed upward crossing of each fold's historical P99 absolute far gap per stock-day with 60 seconds of clock room either side. The counts were 11, 12, 4 and 4. Only 11 events had an observed far price 60 seconds earlier. This small, selected sample cannot establish mean reversion. Positive event times are for retrospective inspection only.

### 03 · What should count as unusual for this stock?

Use 13 measurements across the auction and book. These are the far, near and reference gaps relative to WAP, 10-second WAP return, bid move, ask move, spread, imbalance size, matched size, bid size, ask size, 10-second signed auction-share revision and book pressure. Apply $\log(1+x)$ to those four size fields for local scores. For stock × phase group $g$ and field $j$ define

$$
z_{ij}^{(g)}=\frac{x_{ij}-m_{gj}}{\max(1.4826\,\mathrm{MAD}_{gj},\ 0.1s_j,\ 10^{-6})},
\qquad m_{gj}=\operatorname{median}_{g}(x_j).
$$

Here $s_j$ is the pooled training MAD times 1.4826 with a small floor. Groups with fewer than 50 finite observations fall back to pooled training statistics. Phases cover seconds 0–290, 300–480 and 490–540.

**The first rule failed.** With $\max_j |z_{ij}^{(g)}|$, the 10-second share revision caused all 14,308 validation alarms across four windows. Its scale is tiny when the series spends many updates unchanged. A calibrated version maps each field's absolute deviations through its own historical quantiles to $-\log_{10}(1-q)$ before taking the maximum. Linear interpolation uses knots at 0, 50, 90, 99, 99.5, 99.9, 99.95, 99.99 and 99.999 percent. Ties take the lower score. Missing entries contribute zero with availability handled separately.

For each rule we set a threshold at its own training P99. Precision here means the fraction of flagged rows that later exceeded the training P99 of $|y|$. The unconditional rate was 1.01%.

| Reference for the maximum | Flagged | Tail hits | Precision |
|---|---:|---:|---:|
| All history | 14,238 | 379 | 2.66% |
| Stock | 14,314 | 564 | 3.94% |
| Phase | 13,975 | 346 | 2.48% |
| Stock × phase | 14,308 | 559 | 3.91% |
| Stock × exact second | 14,416 | 393 | 2.73% |
| Historical depth tercile | 14,297 | 436 | 3.05% |
| Recent noise tercile, separate missing level | 15,103 | 188 | 1.24% |
| Calibrated stock × phase | 15,670 | 1,031 | 6.58% |

The calibrated rule spreads alarms across all 13 fields. Its largest source, imbalance size, accounts for 2,040. We use it as a broad audit flag. Keep the signed deviations for prediction, since a maximum discards both direction and identity.

### 04 · Does a jump convey more than a level?

Compare the current observation with the preceding tick or the mean of up to six earlier ticks, requiring at least three for the mean. Scale the innovations against historical medians and MADs, take the maximum absolute score and reset at each new stock-day. The one-tick flag hit 400 tails in 14,009 alerts (2.86%). The trailing version hit 206 in 13,246 (1.56%). Adding the raw stock-phase maximum, six-scale breach count, consecutive duration and ticks since a breach gained only 0.000110 bp in two winning windows. The raw maximum also inherits the revision problem. Keep individual innovations available. A generic jump alarm is a weak replacement.

### 05 · Does the current cross-section make a better reference?

At each tick we compared deviations from the cross-sectional median with MAD scaling, the weighted mean with weighted standard deviation, and the equal-weight mean and standard deviation **excluding the focal stock**. The floor uses historical scale. Weighted moments renormalize over available constituents.

| Method | Flags | Tail hits | Precision | Mean fold ROC AUC |
|---|---:|---:|---:|---:|
| Snapshot median | 11,903 | 184 | 1.55% | 0.624 |
| Index-weighted | 17,608 | 2,042 | 11.60% | 0.740 |
| Leave one out | 16,563 | 1,854 | 11.19% | 0.713 |

The index and leave-one-out scores identify risky cross-sectional positions. The comparison changes location, scale and self-inclusion together. It does not identify a pure effect of index weights. Deploy these only when peer observations are available together.

### 06 · Does an unusual combination help?

The common detector input is book pressure, signed auction share, reference gap, spread, log depth and 10-second WAP return. Center on historical medians, floor each robust scale at 10% of the ordinary standard deviation and $10^{-6}$, fill missing standardized entries with zero, then apply inverse hyperbolic sine. Fit on a seeded subset of 40,000 training observations unless specified. Compute scores for every row. ROC AUC measures ranking of large absolute outcomes. The final column measures the different task of adding the score to a signed-return predictor.

| Detector | Mean fold AUC | Tail precision | Small-network MAE gain, bp |
|---|---:|---:|---:|
| Minimum covariance determinant, 3,000 rows, 80% support | 0.790 | 11.73% | −0.000313 |
| Ledoit–Wolf squared Mahalanobis distance | 0.777 | 12.21% | −0.000188 |
| Isolation forest, 32 trees of 512 samples | 0.772 | 12.27% | −0.000224 |
| Local outlier factor, novelty mode, 15 neighbors, 2,048 rows | 0.714 | 9.09% | +0.000019 |
| Autoencoder reconstruction, 12–3–12 hidden units | 0.664 | 6.76% | −0.000118 |
| Three-component PCA reconstruction | 0.658 | 7.40% | −0.000207 |

The autoencoder hit its 30-iteration budget, so its result is provisional. Adding all six scores lost 0.000266 bp. The covariance detector with the highest AUC hurt signed MAE in all four windows. Retain risk ranking for monitoring. Prefer a simpler risk estimate when latency matters.

![Tail precision against the alert rate, with sources of calibrated and raw alarms](assets/outliers/detectors.png)

[Interactive detectors](assets/outliers/detectors.html) · [All 19 rules, thresholds, overlaps and fold results](assets/outliers/scores.csv) · [Alarm sources](assets/outliers/leaders.csv)

### 07 · How far can one input spread through the basket?

In each of 3,000 eligible far-price snapshots replace the observation farthest from the cross-sectional median with the median. Recompute only the summary and measure its absolute movement. Each change can alter a feature shared by up to 200 stocks.

| Far-gap statistic | Mean movement, bp | Maximum, bp |
|---|---:|---:|
| Equal-weight mean | 4.73 | 87.81 |
| Index-weighted mean | 2.78 | 514.23 |
| 10% trimmed mean | 0.94 | 3.29 |
| 10% winsorized mean | 1.30 | 8.39 |
| Four Huber location updates | 0.77 | 5.70 |
| Weighted median | 0.23 | 25.03 |
| Median | 0.08 | 7.81 |

This is a sensitivity experiment. It does not establish that the replacement was correct or that a more stable summary predicts better. Study 20 tests the latter.

![Magnitude of one-stock contamination across seven peer statistics](assets/outliers/peers.png)

[Interactive comparison](assets/outliers/peers.html) · [Four source features and all windows](assets/outliers/propagation.csv)

## Target extremes

### 08 · How heavy and how stable are the tails?

Across the four validation windows $y$ ranged from −385.29 to +235.00 bp. There were 6,955 positive and 6,372 negative tail hits. The counts were uneven across windows even though each threshold came from 120 prior days.

As a sensitivity check, fit a generalized Pareto distribution to training excesses of $|y|$ over the 95th or 99th percentile, fixing excess location at zero. For threshold $u=Q_q$, the forecast of P99.9 is $u+G^{-1}(1-0.001/(1-q))$. Compare it to the next month's empirical quantile.

| Forward start | Shape at P95 / P99 | Implied P99.9 from P95 / P99, bp | Observed P99.9, bp |
|---|---:|---:|---:|
| 330 | 0.184 / 0.193 | 56.85 / 56.99 | 65.42 |
| 360 | 0.198 / 0.222 | 58.06 / 58.28 | 63.31 |
| 390 | 0.214 / 0.254 | 60.77 / 60.97 | 65.03 |
| 420 | 0.230 / 0.267 | 63.43 / 63.65 | 56.17 |

Changing the threshold moved the projected quantile less than a quarter bp, while forward misses reached 8.57 bp. Within-history agreement can coexist with substantial regime drift. These fits pool overlapping, heterogeneous returns. Treat the shapes as descriptive sensitivity checks, with no inference about far-off return periods or existence of population moments.

### 09 · Large for the market or unusual for the stock?

Compute $|y-m_g|/s_g$ with the stock-phase location and scale from history, then compare with the training P99 of that standardized magnitude. The absolute rule flagged 13,327 rows and the conditional rule 14,199. They agreed on only 7,915. The ten stocks with the most absolute hits had 5,295 of them (39.7%) but just 2,499 conditional hits (17.6%). Stock 92 went from 520 to 24. Stock 82 remained exceptional under both, at 1,197 and 992.

Use absolute tails for competition loss attribution and conditional tails to investigate surprises within a stock. Treat both as outcome slices. A live model can observe historical scale but cannot know which rows will enter these slices.

### 10 · Are large labels consistent with the target definition?

Within each date and stock, verify an exact 60-second gap on the sorted ten-second grid. For ticks through second 480 and complete 200-stock baskets, reconstruct

$$
r_{it}=10^4\left(\frac{\mathrm{WAP}_{i,t+60}}{\mathrm{WAP}_{it}}-1\right),\qquad
\tilde y_{it}=r_{it}-\sum_j w_j r_{jt}.
$$

The fold's [recovered weights](Synthetic-Index-Weights.md) gave **5,782 complete snapshots**, or 1,156,400 comparisons. Mean absolute discrepancy was about 0.00405 bp, maximum 0.01616 bp or less, with zero above 0.1 bp. At seconds 490–540 we cannot observe the future WAP. Across 714 complete late baskets, the fold means of $|\sum_i w_i y_i|$ ranged from 0.00026 to 0.00030 bp. That is a necessary consistency check under the benchmark hypothesis. It cannot verify an individual late label or detect offsetting errors. Never feed future WAP or this reconstruction to the predictor.

[Label integrity, distribution and episode checks by window](assets/outliers/checks.csv)

### 11 · How many distinct events are there?

Group successive hits for one stock and day whenever their 60-second horizons touch or overlap. A chain can last longer than a minute. The 13,327 hits form **4,496 episodes**, with 11,546 hits (86.6%) in 2,715 multi-hit episodes. The longest had 47 hits. A single snapshot contained as many as 53 affected stocks. Even episodes can share market shocks.

The highest absolute-tail rate was **3.38% at second 270**, when the forecast horizon spans the release of indicative prices. At second 300 it fell to 1.35%, while calibrated X alarms jumped to 7.78%. The ten busiest dates supplied 3,036 hits. A random row split would let the same event appear on both sides. Inspect the lead-up to release separately from the first indicative tick.

![Observed tail and input alert rates over time and across stocks](assets/outliers/clock.png)

[Interactive clock and stock curves](assets/outliers/clock.html) · [Per-date, per-stock and per-second counts and losses](assets/outliers/segments.csv)

### 12 · Can we forecast magnitude or direction before the move?

Use the strictly historical risk estimates from study 24. For a fixed large move $|y|>20$ bp, the validation event rate averaged 3.87%. The top risk decile averaged 14.93%, the lowest 0.35%. The reference blend's mean decile MAE rose from 3.74 to 10.88 bp. This is useful monitoring information.

Among 51,107 realized large moves, classify the sign by whether $\hat P(y>20)/\hat P(|y|>20)>0.5$. Accuracy was **50.51%** versus **50.16%** for always positive. The predicted conditional mean of $|y|$ also lost to a constant historical median on absolute magnitude error, 4.280 versus 4.209 bp. A mean estimate need not optimize absolute error. Keep probability ranking, test recalibration through time and require direct evidence before using risk to predict direction.

![Calibration and validation MAE by predicted risk decile](assets/outliers/risk.png)

[Interactive calibration](assets/outliers/risk.html) · [Risk deciles and loss totals](assets/outliers/strata.csv)

## Where errors come from

### 13 · How much of MAE is in the tail?

Use each historical quantile cutoff on subsequent data. Bucket counts therefore need not equal the nominal training proportions.

| Training percentile of absolute target | Scored rows | Reference MAE, bp | Fraction of all absolute error |
|---|---:|---:|---:|
| 0–50 | 676,910 | 2.242 | 18.84% |
| 50–90 | 514,410 | 7.502 | 47.90% |
| 90–95 | 64,272 | 15.117 | 12.06% |
| 95–99 | 51,025 | 22.055 | 13.97% |
| 99–99.9 | 11,743 | 38.415 | 5.60% |
| Above 99.9 | 1,584 | 83.183 | 1.64% |

For prevalence $\pi$, $\Delta_{\mathrm{all}}=(1-\pi)\Delta_{\mathrm{body}}+\pi\Delta_{\mathrm{tail}}$. With $\pi=0.0101$, a 0.10 bp gain on the tail buys only about 0.00102 bp of permissible deterioration elsewhere. Nearly half of all absolute error sits between the median and P90. Measure both terms before approving a change.

![Contribution to loss and the distribution of absolute error](assets/outliers/burden.png)

[Interactive loss attribution](assets/outliers/burden.html) · [Concentration curves sorted independently by magnitude and error](assets/outliers/lorenz.csv)

### 14 · Do X outliers explain y outliers?

| Calibrated X | Realized y | Rows | MAE, bp | Absolute error share |
|---|---|---:|---:|---:|
| Ordinary | Body | 1,291,978 | 5.697 | 91.36% |
| Flagged | Body | 14,639 | 7.738 | 1.41% |
| Ordinary | Tail | 12,296 | 42.855 | 6.54% |
| Flagged | Tail | 1,031 | 54.252 | 0.69% |

The intersection has the highest error per row. Yet this X flag misses **92.3% of realized tail rows**, and 93.4% of its alerts have body outcomes. Deleting the flagged rows would mostly remove ordinary outcomes and leave most of the large moves. This statement applies to this flag and threshold.

### 15 · Are the observations influential enough to remove?

Zero the weights of affected training rows, renormalize the remaining weights and keep the batch schedule. Score all original validation targets. Compare each removal with one seeded placebo. The last placebo matches the number of rows, so it does not preserve cluster geometry.

| Removed from small-network training | Gain vs keep all | Gain vs random removal | Mean absolute forecast change on body rows |
|---|---:|---:|---:|
| Calibrated X alerts | −0.000234 | −0.000181 | 0.0315 |
| Absolute y above historical P99 | −0.000486 | −0.000320 | 0.0617 |
| Three most tail-heavy dates by rate | −0.000363 | −0.000237 | 0.0568 |
| Stock-days with six or more tail rows | −0.000929 | −0.000722 | 0.0827 |

The effects reach beyond the excluded regime. Removing extreme labels worsened tail MAE by 0.07343 bp against the untouched model. The X and stock-day rules lost all four windows. These are retraining sensitivities for one architecture, not proof that every individual extreme helps. Reserve exclusion for verified data faults and document what disappears.

### 16 · Which model is sensitive to the chosen treatment?

| Archived predictor | Overall MAE | Body MAE | Tail MAE | MAE on X alerts |
|---|---:|---:|---:|---:|
| 101-input CatBoost | 6.122190 | 5.736 | 43.945 | 10.831 |
| 1,384-input CatBoost | 6.114594 | 5.730 | 43.813 | 10.817 |
| Independent TCN, three seeds | 6.115590 | 5.734 | 43.506 | 10.821 |
| 75/25 reference | **6.103314** | **5.719** | 43.736 | **10.798** |

The TCN had lower tail error than either tree. The blend earned its advantage on the much larger body. The full-panel single-seed GRU had the lowest tail MAE among the five full networks (43.434) but a pooled MAE of 6.127991. Selecting on tail MAE alone would reward a different predictor.

Under a matched change from ±6 to ±3 standard deviations, pooled MAE increased by 0.001398 for the multilayer perceptron, 0.000695 for the TCN, 0.000947 for attention, 0.001337 for the gated recurrent unit and 0.001061 for the graph network. The single-seed intervals for the TCN and attention cross zero. The consistency of direction is stronger evidence than any precise ranking among architectures.

![Five architecture comparisons and independent TCN cap sweep](assets/outliers/caps.png)

[Interactive cap sensitivity](assets/outliers/caps.html) · [All model × outcome slices](assets/outliers/errors.csv) · [Direct paired comparisons](assets/outliers/contrasts.csv)

## Feature treatments

The next five studies use the smaller network to test feature definitions across every eligible training row. The default is ordinary mean/standard-deviation scaling estimated on the training data, missing indicators and a separate stock embedding. Extra slots are zero in the control. The [full ablation table](assets/outliers/ablations.csv) includes every score, fold, win count, body and tail effect, late-tick effect and mean movement on body rows.

![Individual feature treatments and deletion experiments across four windows](assets/outliers/inputs.png)

[Interactive input heatmap](assets/outliers/inputs.html)

### 17 · Winsorize globally or condition on the stock?

Cap each numeric screen input at both empirical training quantiles and recompute training mean and scale. Apply those frozen limits to validation. Stock ID stays in its embedding. In a separate experiment replace only the 13 inputs in study 03 with clipped local scores.

| Change | Pooled gain, bp | Windows won | Tail gain, bp |
|---|---:|---:|---:|
| Winsorize 0.01% per side | +0.000046 | 2 | −0.00425 |
| 0.1% | +0.000217 | 3 | −0.00645 |
| 0.5% | +0.000366 | 3 | −0.00259 |
| 1% | +0.000338 | 2 | −0.00501 |
| Replace 13 inputs with local scores clipped at ±6 | −0.007729 | 0 | −0.12143 |
| Append those scores and retain original inputs | **+0.005999** | **4** | **+0.04208** |

The local score measures surprise, while the original value retains the level. The append and replace results moved in opposite directions in every window. For the matched 101-field tree, capping the 13 inputs at 0.1% per side changed **zero** validation predictions in all five periods. Tree splits can already put extreme values on the same side of a threshold. The result is specific to this fit and these fields.

### 18 · Which normalization and cap make sense?

- **Robust scales.** Center at the training median, divide by $1.4826\,\mathrm{MAD}$ or $\mathrm{IQR}/1.349$, fall back to ordinary standardization for scale below $10^{-6}$, then cap at ±6. Gains were −0.001634 and −0.000662 bp. Both cost tail accuracy.
- **Ranks.** Map inputs through 255 empirical cuts using midpoint ranks for ties. Linear rescaling of the ranks lost 0.005051 bp. The inverse-normal map gained 0.001113 overall but lost 0.02585 bp on tails. A bounded rank obscures how far outside the historical distribution the observation lies.
- **Hard caps.** In the small network, ±3, ±4, ±6, ±8 and ±12 gained +0.000645, +0.000349, +0.000102, −0.000027 and −0.000012 bp versus no cap. Its sensitivity differs from the larger models.

For the independent TCN, recover the actual pre-cap values first. The reconstructed panel had **zero numeric discrepancies exceeding 0.01** after recapping and converting to half precision. Restore saturated cells and the seven historical channels before testing relaxed limits. Changing an already clipped tensor from ±6 to ±12 without recovery would be a null experiment.

| TCN input cap | One-seed TCN MAE | Gain in 75/25 blend vs ±6 |
|---|---:|---:|
| ±3 | 6.123757 | −0.000490 |
| ±4 | 6.123456 | −0.000308 |
| ±6 | 6.122788 | 0 |
| ±8 | 6.122336 | +0.000177 |
| ±12 | 6.122296 | +0.000205 |
| None | 6.122456 | +0.000234 |

The uncapped three-seed blend gained 0.000220 on the four windows but lost 0.000489 later. The uncapped TCN's tail loss worsened later by 0.05829 bp. **Retain ±6** as the operating default pending new data. The observed evidence also argues against tightening to ±3 across the board.

### 19 · Can smooth compression preserve useful ordering?

For standardized $z$, compare $c\,\operatorname{asinh}(z/c)$ and $c\tanh(z/c)$. Both have unit slope at zero. Only the second saturates at a fixed limit.

| Scale $c$ | Asinh gain | Tanh gain |
|---:|---:|---:|
| 1 | +0.001525 | −0.002877 |
| 3 | +0.000907 | +0.001281 |
| 6 | +0.000398 | +0.000681 |

Signed $\log(1+|z|)$ gained 0.001293 bp, signed square root lost 0.001776, and Yeo–Johnson with fixed $\lambda=0.5$ followed by standardization lost 0.000095. Asinh at 1 won in all four windows. Under the predefined smoother transfer to the much wider TCN, asinh at 3 gained 0.000637 standalone but only 0.000087 in the single-seed blend, with an interval spanning zero. Keep asinh as a lightweight option for inputs with genuinely continuous long tails. The sweep transformed many fields at once and cannot assign its gains to a single feature.

### 20 · Does robust peer aggregation improve forecasts?

At each date and second compute $A(x)$ for the far gap, reference gap, 10-second WAP return and signed auction share. Add the peer level and $x_i-A(x)$, standardize on history and cap these extra columns at ±6. The leave-one-out version excludes stock $i$. Trimming discards values outside P10–P90. Winsorization caps there. The Huber approximation starts at the median and takes four mean clipped-residual steps with limit 1.5 scaled MADs.

| Peer feature | Gain vs no extra peers | Gain vs ordinary mean |
|---|---:|---:|
| Mean | +0.002064 | 0 |
| Winsorized mean | +0.002132 | +0.000068 |
| Trimmed mean | +0.002066 | +0.000001 |
| Index mean | +0.002044 | −0.000020 |
| Leave-one-out mean | +0.002034 | −0.000030 |
| Huber location | +0.001996 | −0.000069 |
| Weighted median | +0.001911 | −0.000153 |
| Median | +0.001759 | −0.000305 |

Residuals alone gained 0.002149 for the index, 0.001917 for the winsorized mean and 0.001875 for the median. The last won all four windows. The ordinary and winsorized pairs both lost on dates 420–449. Winsorization's advantage over the ordinary mean had a paired interval of **[−0.000130, +0.000273]** bp. The clear sensitivity reduction in study 07 did not translate into a clear predictive advantage. Use the ordinary mean as the comparison for future robust peers.

### 21 · Can the model use both the bounded value and its excess?

For each of the 13 scores let $b=\operatorname{clip}(z,-c,c)$ and $e=z-b$. Compare adding only $\operatorname{sign}(e)$ with giving the model $b$, $\operatorname{sign}(e)$ and $\operatorname{asinh}(e)$. In the global split, $b$ replaces the corresponding standardized input. The local split appends all three alongside the untouched base.

| Variant | One-seed gain | Windows won |
|---|---:|---:|
| Global flags at ±3 / ±6 | +0.000316 / +0.000187 | 4 / 3 |
| Global split at ±3 / ±6 | +0.001551 / +0.000041 | 4 / 3 |
| Separate detector flags at P95 / P99 / P99.9 | −0.000150 / +0.000310 / +0.000005 | 1 / 3 / 2 |
| Calibrated maximum, count above score 2 and sum | +0.000349 | 3 |
| Append local scores only at ±6 | +0.005999 | 4 |
| Append local scores, flags and excess at ±6 | +0.005769 | 4 |

Three-seed gains for local scores alone and with excess were **0.005895 and 0.005731** on the earlier dates and **0.003553 and 0.003917** later. The direct gain from adding excess was −0.000164 earlier and +0.000364 later. Both paired intervals cross zero. The simpler 13-column addition has the better cost case for this small model. Its precision as a detector is secondary to whether the signed features improve predictions.

## Robust learning

![Loss, weighting and gating experiments on the small neural model](assets/outliers/objectives.png)

[Interactive objective comparisons](assets/outliers/objectives.html)

### 22 · What does clipping the training target change?

Test symmetric caps at 20, 30, 50 and 100 bp, global absolute percentiles 99, 99.5, 99.9 and 99.99, stock-phase P99, and group median ±3, 5, 8 or 12 robust scales. **Twelve of the thirteen** small-network alternatives produced identical predictions on every scored row. Only the three-scale rule changed forecasts, in the first window, with pooled gain below 0.000001 bp.

For prediction $f$, threshold $c>0$ and $|f|<c$,

$$
\operatorname{sign}\{f-\operatorname{clip}(y,-c,c)\}
=\operatorname{sign}(f-y).
$$

This is the absolute-loss derivative away from ties. When the condition holds along the optimization path, clipping labels changes loss values without changing gradients. This explains why many caps can have no practical effect. We verified prediction equality, not every intermediate gradient. Different objectives, intercept initialization, tree algorithms or predictions beyond the cap can break the equivalence.

At ±20 the single-seed TCN changed zero predictions and the 101-input CatBoost **lost 0.000398** bp over four windows, then gained 0.000685 later. Keep the original labels.

### 23 · Change the loss or the observation weights?

Let $r=f-y$ in bp. For $\delta$ of 2 or 6, the Huber variant uses $r^2/(2\delta)$ inside $|r|\le\delta$ and $|r|-\delta/2$ outside. It smooths the center of absolute loss and keeps unit slope in the tails. Its effect differs from throwing away large residuals.

| Loss for the small network | Gain at 2 | Gain at 6 |
|---|---:|---:|
| Huber | +0.000242 | +0.000400 |
| Pseudo-Huber $\delta(\sqrt{1+(r/\delta)^2}-1)$ | +0.000369 | +0.000279 |
| $\delta\log\cosh(r/\delta)$ | +0.000339 | +0.000302 |
| $\delta\log(1+(r/\delta)^2)$ | −0.003687 | −0.000179 |

For local standardized target magnitude $a$, multiply base weights by $1/[1+(a/c)^g]$. Gains for $(c,g)$ equal to $(3,1),(3,2),(6,1),(6,2)$ were **−0.008289, −0.004956, −0.003392 and −0.000922**. The most aggressive observed loss included a 0.18819 bp deterioration on tails. Multiplying local P99 weights by 1.5 or 2 gave +0.000007 and −0.000087. Inverse local scale with a 1 bp floor lost 0.000074 and uniform weights lost 0.000337. Retain the baseline weights.

We also combined a ±6 X cap, ±30 bp training-label cap, ±6 exceedance flags and Huber at 2. The gains were +0.000102 for both caps, +0.000112 for X and flags, +0.000112 after also capping y, and +0.000518 with all four. In three seeds the combined treatment gained 0.000851 against the base and lost 0.000048 against Huber at 6 alone. The extra machinery has no clear advantage. These are selected combinations, not a complete factorial experiment.

**The large TCN behaved differently.** At three seeds Huber at 6 lowered tail MAE by 0.07909 bp and increased body MAE by 0.00237. Standalone MAE rose from 6.115590 to 6.117139, losing all four windows. Yet the same change in the 75/25 blend improved every window, to 6.102412. Evaluate a candidate in the ensemble where it will be used.

### 24 · What can we learn from historical tail and error rates?

For every 30-date block starting at 210, estimate six outcomes from the previous 60 dates only. They are $P(|y|>20)$, $P(y>20)$, mean $|y|$, next-tick absolute signed-share revision above its historical P99, next-tick spread above its P99, and $P(|y-\hat y_{\rm prior}|>20)$ for the archived out-of-fold 101-input forecast. Next ticks stay inside a stock-day. For the earliest block, use the target-tail proxy for error risk. The next block has 30 prior forecast dates. Subsequent blocks use 60.

For each outcome and cell use $(\sum v +80\bar v)/(n+80)$, where the mean is the past unconditional rate or magnitude. Give 35% weight to stock × phase and split the remaining 65% evenly over two refinements. One crosses spread with absolute 10-second return. The other crosses absolute auction revision with absolute log depth. Each variable uses training P50, P90, P99 and a missing state. This produces forward estimates even for the rows used to train the final regressor.

| Event | Mean rate | Rate in top risk decile | Mean AUC | Mean average precision | Brier score |
|---|---:|---:|---:|---:|---:|
| Absolute y above 20 bp | 3.87% | 14.93% | 0.794 | 0.136 | 0.0352 |
| Large prediction error | 3.70% | 14.48% | 0.794 | 0.131 | 0.0337 |
| Next auction shock | 1.04% | 4.25% | 0.809 | 0.045 | 0.0102 |
| Next spread stress | 1.26% | 12.54% | 0.998 | 0.947 | 0.0036 |

The top decile is a retrospective ranking summary with tied scores included. The gate experiments below use training cutoffs. For the Brier score we average squared probability errors. Lower is better.

**Check persistence first.** Of 16,360 next-tick spread events, 15,914 were already above the threshold. Current spread alone ranked them at mean AUC 0.9982 versus 0.9979 for the learned rate. Among currently quiet observations there were only 446 new events. AUC was 0.927 for spread and 0.967 for the learned rate. For new auction shocks, the corresponding AUCs were 0.744 and 0.815 on 12,336 events. The persistence checks require a finite current value as well as the next tick, so the shock sample is slightly smaller.

Appending target risk and magnitude, liquidity risks, prior-error risk or all six produced small-network gains of −0.000327, +0.000022, +0.000243 and +0.000309. The last interval spans −0.000232 to +0.000831. Adding all six to CatBoost lost 0.000683. Adding the calibrated scores, duration variables and Huber peer levels instead lost 0.001150. Keep the probabilities as monitoring tools. There is little evidence here to justify the extra online computation for signed MAE.

[Probability diagnostics](assets/outliers/probability_diagnostics.csv) · [Persistence and new events](assets/outliers/persistence.csv)

### 25 · Should risk route predictions to different models?

**Two specialists.** Partition training rows by the forward estimate $p=P(|y|>20)$ at training P80 or P95, denoted $q$. Fit high- and low-risk networks by masking weights. Compare hard membership with high-risk weight $\operatorname{clip}(p/q-0.5,0,1)$. Combine centered predictions and center again.

| Gate | P80 gain | P95 gain |
|---|---:|---:|
| Hard | −0.004648 | −0.001400 |
| Soft | −0.002582 | −0.000677 |

The least damaging rule won one window. Smaller effective samples and imperfect risk estimates are plausible explanations. We did not establish which mechanism caused the loss.

**Vary the tree/TCN blend.** Take three live scores (tail probability, robust covariance distance, shrinkage distance), four training thresholds (P80, P90, P95, P99) and three TCN weights on flagged rows (0%, 50%, 100%). Keep 25% elsewhere. The best of 36, robust covariance distance above P80 with 50% TCN, gained 0.001363 earlier and 0.000912 later. Raising the TCN share to 50% for **every** row gained 0.003527 and 0.001873.

![Fixed TCN allocation and gain by forward window](assets/outliers/allocation.png)

[Interactive allocation curve](assets/outliers/allocation.html) · [Fixed weights and conditional rules](assets/outliers/allocation.csv) · [Simultaneous bands](assets/outliers/allocation_bands.csv)

**Hold the average allocation fixed.** For a flag $h_i$ set TCN share to $0.5+b(h_i-\bar h)$, using each snapshot's unweighted flag rate and $b\in\{-0.25,0.25,0.5\}$. This keeps the mean share at 50% before recentering. Of 36 rules the best shifted weight away from the highest 1% of tail-risk scores. Its earlier gain of 0.000100 bp had a simultaneous five-day band of [−0.000036, +0.000235]. It lost 0.000129 later. Retain the fixed blend. The apparent benefit of risk routing depended on the comparison.

## Decision record

### What survived selection?

The most optimistic small-network result uses all four evaluation windows to pick and score the same winner. To gauge this selection effect, start at the control and use only **earlier** validation MAE to choose subsequent treatments. Exclude deletion placebos, targeted removals and standalone experts. Keep the control if there is no positive prior gain.

| Forward dates | Candidate selected from prior results | Control MAE | Selected MAE | Gain |
|---|---|---:|---:|---:|
| 330–359 | Base, no prior results | 6.180574 | 6.180574 | 0 |
| 360–389 | Winsorized peers | 6.419817 | 6.415665 | +0.004153 |
| 390–419 | Add 13 stock-phase scores | 6.340140 | 6.333558 | +0.006582 |
| 420–449 | Add 13 stock-phase scores | 5.607439 | 5.602094 | +0.005345 |
| Pooled | Prior-only sequence | **6.136981** | **6.132961** | **+0.004020** |

The gain falls from 0.005999 for the retrospectively selected winner to 0.004020 under this procedure. The candidate list itself benefited from previous work on these dates. Across the 107 alternatives, the simultaneous five-day interval for the 13 added features was [0.003217, 0.008780] bp. The corresponding interval for Huber at 6 was [0.000045, 0.000754].

The three-seed replay took the best input treatment, objective or label change, indicator or peer addition, and risk, joint or mixture treatment by small-network MAE. For the TCN it used the **blend** to pick one alternative cap and one of asinh at 3 or Huber at 6. All choices were made on the earlier four windows and held fixed for the later comparison. This search did not jointly optimize blend weight, input caps and every loss setting.

![Paired changes in earlier and later windows for the six shortlisted treatments and CatBoost checks](assets/outliers/confirmation.png)

[Interactive intervals](assets/outliers/confirmation.html) · [Sequential choices](assets/outliers/sequential.csv) · [Per-date absolute losses](assets/outliers/daily.csv)

### Transfer to the larger network

Adding columns changes the size of the input projection and its initialization. We repeated the 13-score experiment on the independent A5 TCN with **two controls**. Keep the original 1,252-field model for the operational comparison. For the feature comparison also fit an extended network with the same 13 channels filled with zero. In the treatment, fill those slots with training-scaled, signed stock-phase deviations clipped at ±6, zero for missing. Use the same seeds, batches, MAE and history.

| Three-seed comparison | Original TCN inputs | Padded control | 13 live scores | Gain vs padded | Gain vs original |
|---|---:|---:|---:|---:|---:|
| TCN alone, four windows | 6.115590 | 6.117225 | 6.117091 | +0.000134 | −0.001501 |
| 75/25, four windows | 6.103314 | 6.103896 | 6.103713 | +0.000183 | −0.000399 |
| 50/50, four windows | 6.099787 | 6.100803 | 6.100541 | +0.000262 | −0.000754 |
| TCN alone, later | 5.845914 | 5.848244 | 5.848775 | −0.000531 | −0.002861 |
| 75/25, later | 5.828436 | 5.829011 | 5.828749 | +0.000261 | −0.000314 |
| 50/50, later | 5.826562 | 5.827698 | 5.827428 | +0.000269 | −0.000866 |

The added channels recover a little of the padded model's loss. The original 50/50 configuration still wins every development window versus this expanded version. The small model's large improvement did not carry over intact. **Do not add the 13 channels to the existing TCN by default.** This experiment cannot separate every effect of width, optimization and correlated existing features. It does prevent a win against padding from being mistaken for an improvement over the original system.

[Transfer scores](assets/outliers/transfer.csv) · [Per-date comparisons](assets/outliers/transfer_days.csv) · [Transfer bands](assets/outliers/transfer_bands.csv)

### Recommended candidate

Keep the existing CatBoost forecasts, the original 1,252-field independent TCN inputs, the ±6 neural cap and the original sample weights. Fit three A5 seeds with the scaled Huber loss at 6 bp and average their predictions. Combine **50% CatBoost and 50% TCN** with the same basket centering. Keep the current 75/25 model for comparison.

| Forward window | Original 75/25 | 50/50 with Huber | Gain, bp | Winning dates |
|---|---:|---:|---:|---:|
| 330–359 | 6.140830 | 6.133760 | +0.007071 | 25/30 |
| 360–389 | 6.378491 | 6.372116 | +0.006375 | 24/30 |
| 390–419 | 6.309482 | 6.306280 | +0.003202 | 14/30 |
| 420–449 | 5.584499 | 5.583311 | +0.001187 | 19/30 |
| **Four pooled** | **6.103314** | **6.098856** | **+0.004459** | **82/120** |
| Later 450–479 | 5.828436 | 5.825402 | +0.003033 | 17/30 |

The development gain is about **0.073%** relative to baseline. Its paired 95% interval is [0.003574, 0.005419] bp. The later interval is [−0.000614, 0.006440]. A few practical conclusions follow.

1. **Separate blending from robustness.** With MAE training, increasing the TCN share alone gained 0.003527. Changing the loss at 50% added 0.000931 [0.000501, 0.001393]. The latter gained 0.001160 later with an interval crossing zero. Reversing the order gives 0.000902 from Huber at 25% and 0.003557 from reweighting the Huber blend. Differences use unrounded scores.
2. **Keep the body in view.** Against 75/25, the combined change gained 0.11647 bp per tail row, 0.003316 per body row and 0.003339 on the final six ticks. Because ordinary rows are so common, they supplied about 74% of the total gain.
3. **Use a fresh test before deploying.** Gains shrank over successive windows. The tree has not been retrained with the new loss, input set or additional history. A changed tree could change the preferred weight. Lock the candidate, compare both forecasts on new consecutive dates, and track body, tail, last-minute, coverage and daily paired error. No leaderboard change follows from this study.

[Combined treatments and matched controls](assets/outliers/contrasts.csv) · [Daily gains](assets/outliers/contrast_days.csv) · [Daily allocation results](assets/outliers/allocation_days.csv)

## Reproduce the study

### Inputs and order

Use the original Optiver `train.csv` and the [feature, target-history and tree archives](Deep-Learning-Models.md#reproduce-the-run). Build the [complete A5 panels, controls and later replay](Neural-Configuration-Study.md#reproduce-the-study) first. The scripts expect `data/raw` and the project's existing `artifacts` layout including the synthetic-index weights, snapshots, earlier out-of-fold forecasts and `artifacts/neural-tuning`. The data and trained artifacts stay local. The 12 figures can be regenerated directly from the published aggregates with the final chart command. The PNGs work offline. To hover over individual values, download the linked HTML and open it in a browser with access to the Plotly CDN.

Run from the repository root. These commands assume the project environment already contains the locked EDA, CatBoost and developer dependencies. The neural commands use the Windows Python 3.12 CUDA wheel from the original study. Plotly's static export needs a browser accessible to Kaleido.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
uv run --locked --no-sync python -m analysis.outlier_inventory
uv run --locked --no-sync python -m analysis.outlier_aux
uv run --locked --no-sync python -m analysis.outlier_signals
uv run --locked --no-sync python -m analysis.outlier_diagnostics
uv run --locked --no-sync python -m analysis.outlier_events
uv run --locked --no-sync python -m analysis.outlier_tree --threads 3
uv run --locked --no-sync --with $torch python -m analysis.outlier_neural --mode initial
uv run --locked --no-sync --with $torch python -m analysis.outlier_screen
uv run --locked --no-sync --with $torch python -m analysis.outlier_neural --mode expand
uv run --locked --no-sync --with $torch python -m analysis.outlier_replay
uv run --locked --no-sync --with $torch python -m analysis.outlier_transfer
uv run --locked --no-sync python -m analysis.outlier_report all
uv run --locked --no-sync python -m analysis.outlier_audit
uv run --locked --no-sync python -m analysis.outlier_charts
uv run --locked --no-sync --with $torch python -m pytest -q
~~~

The scripts resume saved runs in `artifacts/outliers`. Use a separate clean artifact directory when changing inputs or settings. Reusing a filename can reuse an old result. Preserve the selected settings with the run. GPU kernels, hardware and floating-point reductions may alter close rankings.

### What was checked

The [verification table](assets/outliers/verification.csv) reconciles the original CSV, chronological split, row order, target values, saved forecasts, neural checkpoint scores and basket centering. The [tests](../../tests/test_outliers.py) cover historical cutoffs, sparse groups, causal lags, event grouping, robust peer statistics, unchanged validation labels, allocation constraints, objective gradients and public totals.

Across the five periods we checked **600 new predictive fits** (471 small-network, 104 larger neural and 25 CatBoost) plus 16 derived expert mixtures. These counts exclude diagnostic estimators and reused models. All 616 prediction arrays were finite and aligned to 330,000 visible rows per run. The largest absolute weighted basket mean was below $1.61\times 10^{-7}$ bp. All 104 recorded neural MAEs matched recomputation against the CSV. The daily tables reproduce pooled losses and gains to within $10^{-11}$ bp.

- `ablations.csv` uses `model`, `arm`, `seeds` and `period` as keys. `d330` through `d450` are paired gains for each forward window. `tail`, `body` and `late` are within-slice gains. `changed` counts changed finite-label predictions. `shift` is mean absolute forecast movement on body rows.
- Daily files store sums. Divide total `loss` or `gain` by total `n` for pooled scores. For ±6-cap comparisons choose the same seed count and model. In `transfer.csv`, `share_0.5` means 50% TCN. In `allocation.csv`, `tilt` uses the fixed 50% control and `allocation` uses 25%.
- `fields.csv` reports native pre-normalization statistics separately from saturation in the transformed numeric panel. `scores.csv` uses only labeled rows for precision. `leaders.csv` attributes the maximum over all visible rows. `errors.csv` contains several overlapping breakdowns, so sum only within one mutually exclusive partition.

[Feature definitions](../../analysis/outlier_common.py) · [Detector construction](../../analysis/outlier_signals.py) · [Risk estimates](../../analysis/outlier_aux.py) · [Training treatments](../../analysis/outlier_labels.py) · [Ablations](../../analysis/outlier_screen.py) · [Neural controls](../../analysis/outlier_neural.py) · [Transfer](../../analysis/outlier_transfer.py) · [Scoring](../../analysis/outlier_report.py) · [Audit](../../analysis/outlier_audit.py) · [Figures](../../analysis/outlier_charts.py)
