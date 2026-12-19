# Feature selection for the Optiver closing auction

[Home](Home.md) · [Study design](Feature-Selection-Theory.md) · [Four-window results and data](Feature-Selection-Results.md) · [Reproduce](Feature-Selection-Results.md#reproduce-the-study)

**Keep the original 101 fields for S8.** The strongest standalone S8 was the three-seed average on those inputs at **6.106536** local MAE. When the ensemble held its allocation fixed at 45% CatBoost, 45% Huber A5 and 10% S8, the original seed-2026 forecast still led at **6.095948**. None of the tested replacements beat that blend.

**Use 40% CatBoost, 40% Huber A5 and 20% S8 for local experiments.** This allocation reached **6.093972** on the original four windows, winning 96 of 120 dates. In the [fixed comparison on later dates](Feature-Selection-Forward.md), it reduced MAE from **5.823233 to 5.821985** on dates 450–479 and won 22 of 30 dates. Earlier studies had used that month for component evaluation. The final labeled date, 480, gave mixed results across S8 seeds. Keep 45/45/10 as the control. Neither allocation has a leaderboard score.

![Local forward error as the S8 allocation changes across panels and seeds](assets/selection/allocation.png)

[Interactive figure](assets/selection/allocation.html)

## What the evidence changes

| Decision | Evidence | Recommendation |
|---|---|---|
| Replace the original 101 with statistically stable fields? | The stability ranking saved 0.009582 bp in the fast additive model and cost 0.010729 in S8. | Rank cheaply, then refit the intended learner. |
| Add 49 tree-selected fields? | Saved 0.001137 bp in 128-tree CatBoost. Cost 0.009469 in S8 and 0.008056 in A5. | Repeat the tree experiment at the full training budget. Preserve the current TCN panel. |
| Delete duplicates and incomplete fields? | Roughly 258 fields per origin matched training aliases. Fourteen discarded field-window instances later differed. Removing every partially observed field cost 0.010751 bp in the independent screen. | Deduplicate reversibly and keep informative missing states. |
| Use previous forecasts as inputs? | Permitting the prior-dependent panel helped the additive reader on 193 of 200 stocks. Those features can require another fitted model. | Track the prediction dependency and its out-of-fold construction separately. |
| Which relationships deserve another test? | Reference displacement × book pressure and signed auction share × time won all four windows at both shrinkages. | Test these two interactions against existing nonlinear features. The lookup gains alone do not justify promotion. |

## Fifty investigations

Each chapter gives the question, measurement, ablation or diagnostic, result and decision. The [protocol](Feature-Selection-Theory.md) distinguishes sampled screens from full-history refits. The [evidence directory](Feature-Selection-Results.md#evidence-directory) contains the data behind every figure.

| Studies | Research question | Experiments |
|---|---|---|
| [01–05 · Inventory](Feature-Selection-Inventory.md) | What can we actually select? | Lineage, equivalence, missingness, rare states, numeric and nominal inputs |
| [06–10 · Relevance](Feature-Selection-Relevance.md) | Which fields change the conditional median? | Correlations, single-field forecasts, MI, nonlinear dependence, interactions |
| [11–15 · Redundancy](Feature-Selection-Redundancy.md) | Which features can substitute for each other? | Pruning, groups, nonlinear identities, rank, mRMR |
| [16–20 · Model-based importance](Feature-Selection-Model-Based.md) | Whose notion of importance transfers? | Elastic net, tree importance, shuffles, SHAP, neural sensitivity |
| [21–25 · Subset search](Feature-Selection-Optimization.md) | Does tuning the subset pay? | Forward, backward, recursive, floating and random group selection |
| [26–30 · Dimensionality](Feature-Selection-Dimensionality.md) | How many features do we need? | Fourteen budgets, random controls, history length, regularization, projections |
| [31–35 · Stability](Feature-Selection-Stability.md) | What survives a change of month or stock? | Bootstrap frequency, signs, turnover, forward consistency, stock breadth |
| [36–40 · Economics](Feature-Selection-Economics.md) | Which auction mechanisms matter? | Raw state, book and auction, index, momentum and liquidity risk, target history |
| [41–45 · Reliability](Feature-Selection-Reliability.md) | How easily can we fool ourselves? | Noise, shuffles, multiplicity, target tails and corrupted inputs |
| [46–50 · Ensembles](Feature-Selection-Ensembles.md) | Which subset helps the deployed forecast? | Consensus, residuals, transfer and regimes, sequential policy, seeds and weights |

## How much evidence went into the original search?

Four rolling 120-day histories, each followed by 30 forward dates starting at 330, 360, 390 and 420. All forecasts use the same 1,319,944 finite forward targets. The broad screen sampled four complete clock positions per day from each training history. The 104 new CatBoost and TCN fits used all available training labels. The 333 reported recipes include controls, cheap screens and averages. The comparison is local and exploratory.

**Start with the [full-history comparison](Feature-Selection-Results.md#full-history-refits)** for a model decision, the [feature table](assets/selection/ranks.csv) to inspect a named field or the [panel lookup example](Feature-Selection-Results.md#retrieve-a-panel) to reconstruct a specific subset.

[Original feature deep dive](Feature-EDA-DeepDive.md) · [Target-derived features](Target-Informed-Feature-Engineering.md) · [Synthetic index](Synthetic-Index-Catalog.md) · [Robust learning](Outliers-and-Robust-Learning.md) · [Origin of S8](JEPA-Experiments.md)
