# 06–10 · What does each field tell us about the next minute?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

![Mutual information versus held-forward median gain, with leading independent fields](assets/selection/relevance.png)

[Interactive figure](assets/selection/relevance.html)

In the left panel the strongest distributional signals can have almost zero value for a median forecast. The right panel ranks fields **after** evaluation to explain the results. The subset experiments used training statistics only.

## 06 · Pearson and rank association

Compute correlations on sampled normalized numeric features, replacing missing values with zero in that representation. Sort by absolute value. Hold stock and clock fixed and take the remaining 99 from unique independent fields. Pearson selected a panel scoring **6.170784**, Spearman **6.170938**, against **6.176041** for the original 101 in the same additive reader. Both won three windows. Spearman retained 94 of 99 selections at all four origins, Pearson 87.

Use them as inexpensive controls. An ordinal rank can hide a discontinuity or a U-shaped response. Numeric correlations are undefined for nominal labels here. The implementation puts their missing scores at zero.

## 07 · Target separation and single-feature MAE

For each training bin, estimate the lower median rounded to 0.1 bp on the ±40 bp grid and shrink it by $n_b/(n_b+250)$. For separation take the maximum minus minimum fitted median over bins with at least 250 rows. Apply the mapping without centering on every forward date. Gain compares with forecasting zero. Values below are unweighted means of four window estimates.

| Field | Training gain | Forward gain | Winning days of 120 |
|---|---:|---:|---:|
| `f00_base_prediction` | 0.098932 | 0.104350 | 120 |
| `f08_main_impact` | 0.065447 | 0.060711 | 119 |
| `book_pressure` | 0.038251 | 0.037989 | 120 |
| `reference_gap` | 0.036370 | 0.032828 | 118 |
| `signed_auction_share` | 0.003052 | 0.002507 | 75 |
| `spread_bps` | 0.000930 | −0.000620 | 52 |
| `seconds_in_bucket` | 0.002581 | −0.003142 | 36 |

The first row is a previous model. Among independent fields, `leaf_4` also gained 0.060075. Hold these candidates to a conditional test against book pressure and reference displacement. The separation-ranked panel scored **6.169700**, winning four windows. Ranking by training gain scored **6.171633**, also four wins.

## 08 · Mutual information and the wrong objective

Use the plug-in mutual information $I(B;Q)=\sum p_{bq}\log[p_{bq}/(p_b p_q)]$ for feature states and training target quintiles. `f02_alt_size` reached **0.037722 nats**, higher than the earlier model's 0.021506, yet its forward median gain was **−0.001023**. Spread had 0.017946 nats versus 0.006534 for book pressure. Their forward median results reverse the ordering.

The independent MI top 101 scored 6.174534. Consider high-MI, weak-median fields as scale or interaction candidates. The table alone cannot identify whether the dependence comes from scale, tails, shifts or conditional location.

## 09 · Nonlinear relevance without a fitted predictor

Use centered distance matrices on the same bins for distance correlation, unordered distances for nominal values and a separate missing-state distance. Also normalize the squared dependence between one-hot state and quintile vectors by their self-dependence, a delta-kernel version of HSIC.

Distance correlation selected 88 common fields across the four origins and scored **6.176918**. HSIC retained 89 and scored **6.176484**. Both trailed the original 101. The discretization, tied levels and empirical bias matter. These are comparative scores. Neither procedure provides a calibrated independence test here.

## 10 · Conditional information and joint states

For 12 economically chosen pairs, compare $I(Q;B\mid A)$ in training with the forward performance of a two-dimensional lookup. The additive control sums two marginal clipped-mean maps, each shrunk by 500 pseudo-observations, and removes the training mean once. Joint tables use 50 or 500 pseudo-observations per state. Losses remain in original bp. These simple lookup comparisons include differences in shrinkage, calibration and cell size.

![All twelve pair tests, comparing 50 and 500 pseudo-observations per joint cell](assets/selection/interactions.png)

[Interactive figure](assets/selection/interactions.html)

Reference gap × book pressure saved **0.007101 bp** with 50 and **0.003378** with 500, winning every window at both settings. Auction pressure × clock saved 0.005017 and 0.005622. Signed auction share × book pressure **lost 0.001822** at 50 despite its 0.008115 nats of conditional information. Preserve the first two interactions for model-specific tests. Do not add all combinations on the strength of a positive plug-in estimate.

[Every individual field](assets/selection/ranks.csv) · [All pair scores](assets/selection/pairs.csv) · [Selector windows](assets/selection/windows.csv)

---

[Next · Redundancy](Feature-Selection-Redundancy.md) · [All 50 studies](Feature-Selection.md)
