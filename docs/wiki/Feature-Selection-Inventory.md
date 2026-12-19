# 01–05 · What is actually in the panel?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

A count of 1,384 includes many parameter variants, alternative controls and fields computed from other models. Establish the universe before ranking anything.

![Encoded field counts by source and average number retained by each training-only structural filter](assets/selection/structure.png)

[Interactive figure](assets/selection/structure.html)

## 01 · Provenance and eligibility

The [manifest](assets/neural/inputs.csv) contains 101 original fields, 17 benchmark fields, 257 EDA fields, 774 synthetic-index variants and 235 target-history recipes. Of the last two sources, respectively 27 and 95 use prior CatBoost outputs. The independent universe also excludes ten related controls.

The full additive forecast scored **6.138514** against **6.157657** on the independent panel. A 0.019143 bp difference is large relative to most pruning effects here. Changing the allowable upstream learners changes the problem. Specify the permissible model dependencies before setting a feature budget. Retain dependencies in the cost estimate even if only one derived feature survives.

## 02 · Exact duplicates and false equivalence

Hash all training values after encoding. Numeric hashes canonicalize missing values and signed zeros. Compare nominal codes after subtracting each field's first training code to remove offsets. This detects equal codes up to translation, with stock kept separately. It misses arbitrary relabelings. Prefer the independent representative and then the earliest manifest entry.

| Forward start | Numeric representatives | Nominal | Discarded | Discarded fields that later differed |
|---:|---:|---:|---:|---:|
| 330 | 843 | 280 | 261 | 8 |
| 360 | 846 | 280 | 258 | 3 |
| 390 | 848 | 280 | 256 | 0 |
| 420 | 846 | 281 | 257 | 3 |

The 330 history made `f09_main_last` look identical to `06_equal_N_relative`. They differed on **293,028** forward slots. In contrast, three categorical comparisons at 420 changed on one slot each. The [forward equality audit](assets/selection/equivalence.csv) counts encoded disagreements, including missing states. Keep a reversible alias table. Require a formula-level explanation before permanently deleting either generator.

Dropping training duplicates changed full-panel MAE from 6.138514 to **6.138479** and independent MAE from 6.157657 to **6.157403**. Small changes are expected even if values stay identical. Splitting one ridge coefficient over two copies halves its effective squared penalty.

## 03 · Missingness and availability

Between 684 and 723 fields had at least one missing value in the sampled history. This measures numeric missingness in the archive. Nominal special codes and unknowns can remain populated. A lag at the first snapshot has a different interpretation from an unexplained feed failure.

| Independent panel after deduplication | Mean count | Additive MAE |
|---|---:|---:|
| No additional removal | 1,021 | 6.157403 |
| Missing rate below 50% | 960.75 | 6.158481 |
| No sampled missing entries | 470 | 6.168154 |

Blanket completeness filtering cost **0.010751 bp**. Keep a missing state, test its behavior before and after price dissemination and check availability by timestamp. The experiment changes many fields at once. It cannot establish that a particular missing flag predicts the target.

## 04 · Constants, near-constants and rare states

Use occupied states, entropy in bits and the largest bin probability, computed in training. Eleven fields had one occupied bin per fold. Twelve or thirteen had at least 99.5% in one state. Thresholding the full set of representatives left 1,119–1,124 fields and scored **6.138482**, within 0.000003 of exact deduplication. On the independent set it moved 6.157403 to 6.157408.

Remove confirmed constants for simplicity. Review low-support event flags against their intended release window. A single global threshold could discard a useful late-auction exception. Quantile bins and normalized standard deviations cannot diagnose original dollar-scale variance.

## 05 · Numeric, nominal and mixed representations

With stock and clock retained, the additive numeric arm scored 6.138790, nominal 6.166342 and mixed 6.138514. Under a separate 101-field consensus budget on the independent panel, a numeric preference scored 6.170715 versus 6.168571 with up to 25 nominal fields given priority. The nominal quota can include mandatory stock. These are different budgets and representations.

Keep meaningful discrete states as candidates. A 15-level lookup, a CatBoost category and a learned embedding expose different information. In particular, stock ID is heavily pooled in the lookup. The original 101 and its learned stock identity remain a stronger control for deployment.

[Field-level diagnostics](assets/selection/ranks.csv) · [Exact subset IDs](assets/selection/subsets.csv) · [All scores](assets/selection/summary.csv)

---

[Next · Relevance](Feature-Selection-Relevance.md) · [All 50 studies](Feature-Selection.md)
