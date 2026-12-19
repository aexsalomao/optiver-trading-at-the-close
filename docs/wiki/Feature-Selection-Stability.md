# 31–35 · What persists when the history changes?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

The same name appearing every month is useful for maintenance. We also need to know whether its predictive value persists. Results below separate membership, direction, forward gains and coverage across stocks.

## 31 · Resampling historical days

For each field, standardize the zero-filled numeric or log-frequency nominal input. Measure the daily mean of $x_j$ times the sign of the target minus the contemporaneous mean sign. Demeaning the sign limits exposure to a common market move. Divide each history into 24 contiguous five-day blocks and draw 256 bootstrap histories. Let $\pi_j$ be the fraction in which the field is among the 100 largest absolute scores. The stability ranking multiplies $\pi_j$ by the absolute original score.

**Ranking and hard filtering gave opposite decisions.** Frequency alone and the weighted ranking both scored 6.166458 at the independent 101-field budget. A strict frequency cutoff of 80% retained only 56–62 fields after eligibility and scored 6.177257. Many aliases compete for the same 100 places. Use frequency as a ranking aid. This bootstrap is different from formal [stability selection](https://arxiv.org/abs/0809.2932) with specified error bounds.

## 32 · Disjoint training months

Recompute the sign scores in four consecutive 30-day quarters of each training history. The all-quarter intersection of their top 100 was 87, 84, 88 and 90 fields across the four origins. All 100 full-history leaders retained their sign in all four quarters at each origin. Average pairwise Spearman rank correlations of the absolute scores were 0.853–0.868.

This is a consistency diagnostic on a retrospectively chosen set. Multiple equivalent order-flow features can all remain stable together. Do not interpret them as 100 independent sources of information.

## 33 · Turnover between deployed panels

Remove the two forced fields. For four panels $A_s$, report the mean of six Jaccard overlaps $|A_s\cap A_t|/|A_s\cup A_t|$ and the size of their intersection. Rank correlations in the file use the complete eligible score arrays before subset filtering, with ties.

| Selection rule | Mean Jaccard | Common out of 99 | Additive MAE |
|---|---:|---:|---:|
| Absolute sign score | 0.980 | 97 | 6.172380 |
| Spearman | 0.938 | 94 | 6.170938 |
| Stability | 0.817 | 84 | 6.166458 |
| Discrete mRMR | 0.698 | 69 | 6.176563 |
| Integrated gradients | 0.217 | 13 | 6.175448 |
| Tree | 0.126 | 3 | 6.174444 |
| SHAP | 0.115 | 2 | 6.172978 |

The tree ranking changed heavily while spanning 15 economic groups on average. A changing field can still have a stable economic role. Compare substitute families before explaining every rerank as market drift.

## 34 · Forward consistency and a misleading optimum

![Nine scoring rules and gains relative to the original additive 101 over four windows](assets/selection/stability.png)

[Interactive figure](assets/selection/stability.html)

| Gain vs original additive 101, bp | 330 | 360 | 390 | 420 |
|---|---:|---:|---:|---:|
| Stability | +0.010745 | +0.009868 | +0.008840 | +0.008877 |
| Strong elastic net | +0.005016 | +0.008076 | +0.006829 | +0.002827 |
| Tree | +0.002544 | +0.008018 | −0.001953 | −0.002221 |
| SHAP | +0.008118 | +0.007641 | +0.004401 | −0.007908 |
| Residual score | +0.000237 | +0.004131 | −0.004083 | −0.010734 |

At 101 independent fields stability beat the original reader on 114/120 days. In contrast, among the full-universe budget paths, the 300-field stability subset's pooled lead over all 1,384 came **entirely from the final window**. The first three scores were 6.189469, 6.418568 and 6.342982 against 6.187376, 6.415643 and 6.341713. A minimum on a curve merits an explicit fold-by-fold comparison with its closest competitor.

## 35 · Breadth across stocks and trading conditions

The independent additive panel beat the original 101 for **163/200** stocks, median per-stock gain 0.012313. Permitting the full prior-dependent panel improved over the independent panel for **193/200**, median 0.018732. Original S8 beat its first random 101 control on 157/200. Shared market shocks and the common basket correction couple these comparisons.

On wide-spread rows, the full additive panel improved over the original 101 by 0.089238 bp against 0.016158 on tight spreads. Time, liquidity and scale can account for part of this gap. Evaluate absolute levels alongside gains and inspect the [neural regime breakdown](Feature-Selection-Ensembles.md) before inferring a trading rule.

[Within-history checks](assets/selection/months.csv) · [Between-origin stability](assets/selection/stability.csv) · [Stock aggregates](assets/selection/stocks.csv) · [Regime sums](assets/selection/segments.csv)

---

[Next · Economics](Feature-Selection-Economics.md) · [All 50 studies](Feature-Selection.md)
