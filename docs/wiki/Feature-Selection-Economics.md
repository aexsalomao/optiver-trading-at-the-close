# 36–40 · What part of the auction carries the signal?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

We assigned a primary economic role to every field using metadata, the original catalogue direction, then a name-based rule. This yields 16 groups. The [assignment code](../../analysis/selection_data.py) is auditable and intentionally approximate. A stock-relative momentum variable can depend on both market data and trades. Removing its group does not necessarily remove its source information.

![Standalone family forecasts versus the cost of deleting those families and refitting the other fields](assets/selection/families.png)

[Interactive figure](assets/selection/families.html)

## 36 · Raw market state versus engineered representations

The 13 raw fields scored **6.215016** versus **6.176041** for 101 and **6.138514** for the full additive set. Removing the eleven raw measures while keeping their derivatives, clock and stock still gave 6.138514 to six decimals. The raw values remain necessary to compute derivatives. Remove an input channel only when the computation graph preserves it upstream.

The S8 raw control scored 6.153012, against 6.111752 on 101. A learned temporal architecture still benefited from the engineered snapshot. This is a direct reason to protect the existing panel in future experiments.

## 37 · Book, matching and auction dislocation

With clock and stock, the combined order-book and liquidity reader scored **6.191636**. The combined auction, matching and prices reader scored **6.175585**. The latter already matched the original 101-field reader to within 0.0005. In contrast, deleting book variables from the 85-field static model cost 0.022671 bp. The larger panel supplies substitutes that the smaller model lacks.

In the independent 1,252-field panel, removing prices cost 0.001658, response 0.001280, dynamics 0.001259 and book 0.000439. Retain both book pressure and auction displacement for compact implementations. A useful next question is whether their [two-way lookup](Feature-Selection-Relevance.md#10--conditional-information-and-joint-states) adds to a strong, already nonlinear learner.

## 38 · Relative value and synthetic-index information

Relative and market features together scored **6.180276**. Excluding the 17 benchmark fields from the full reader changed MAE by about −0.000015 bp. Removing the much larger synthetic-index catalogue slightly improved it, from 6.138514 to 6.137904. In the independent reader, removing the eligible catalogue instead **raised error by 0.002198**. The EDA source showed a similar reversal.

![Deleting whole sources with and without upstream model predictions in the panel](assets/selection/lineage.png)

[Interactive figure](assets/selection/lineage.html)

This is a substitution pattern. The full reader can delegate part of a source's job to previous forecasts. Basket centering remains active throughout. Dropping benchmark input features cannot tell us the effect of turning off the basket correction.

## 39 · Momentum, lags and risk state

Add to the raw 13 the explicit 10/20/30-second fields, or alternatively the 60/120/180-second fields, selected by the suffix patterns in [the subset builder](../../analysis/selection_paths.py). The 83 short fields scored 6.199220 and 77 long fields scored 6.204999. Both improved on raw. Counts and families differ, and these patterns omit unmarked rolling features. This does not identify a uniquely optimal horizon.

The dynamics-and-momentum reader alone scored 6.208567. Risk and coverage alone scored 6.244516. On the independent set removing the risk group moved 6.157657 to 6.157346. Prefer testing risk as a conditioner for another signal. The small deletion change does not warrant declaring volatility useless.

## 40 · Historical labels and stacked forecasts

Removing the target-history source raised full MAE from **6.138514 to 6.152931**. On the independent panel the corresponding increase was **6.157657 to 6.163320**. Taking all model-prediction roles out of the full reader raised MAE to **6.157639**. Conversely the prediction group with mandatory fields already scored **6.138068**.

This is the largest family deletion effect. Historical label state and previous fitted predictions should have separate budgets. Reconstruct the delayed labels and historical out-of-fold forecasts at the correct timestamps. If that dependency is unavailable in a live runner, compare with the independent version. The 128-tree stacked challenge in [results](Feature-Selection-Results.md) is an additional, model-specific check.

[Family and source membership](assets/selection/ranks.csv) · [Every deletion and specialist](assets/selection/summary.csv) · [Historical target recipes](Target-Informed-Feature-Engineering.md) · [Synthetic index catalogue](Synthetic-Index-Catalog.md)

---

[Next · Reliability](Feature-Selection-Reliability.md) · [All 50 studies](Feature-Selection.md)
