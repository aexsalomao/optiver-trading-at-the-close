# 16–20 · Which model is assigning importance?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

Each ranking below is fitted on the historical sample. Compare its selected **99 independent representatives plus stock and clock** in the same additive reader. This separates the act of finding columns from the model that ultimately consumes them. The [full refits](Feature-Selection-Results.md) test transfer.

![Forward gain and the count of nonmandatory columns retained by each selector in all four folds](assets/selection/rankings.png)

[Interactive figure](assets/selection/rankings.html)

## 16 · Elastic net and exact conditional loss

For the linear score, standardize and cap numeric values and log-frequency representations of nominal fields. Use clipped targets, an L2 curvature of 0.1, and 300 accelerated proximal steps. The L1 penalty of 0.01 left 553–588 nonzero coefficients across all fields. Raising it to 0.05 left 120–133. Ranking by coefficient magnitude gave **6.172559** and **6.170354**, respectively. Some strong-penalty scores tie at zero after the eligibility filter, making manifest order relevant.

A different test uses the full additive ridge solution. Set $P=(Z^\top Z/n+0.5I)^{-1}$. Excluding field $j$ and reoptimizing increases the penalized training criterion by $\hat\beta_j^2/P_{jj}$. The top-101 panel under this score reached 6.174970, with only four nonmandatory fields common across all four origins. This exact training identity concerns a penalized squared objective. A forward absolute-error benefit still needs measurement.

## 17 · Tree split and loss importance

At each training origin, fit 80 depth-five MAE trees to a random half of sampled historical rows with binned predictors. Compare prediction-value change and CatBoost's estimated loss-function change. The former assigned positive mass to 292–299 fields and selected a panel scoring **6.174444**. The latter assigned positive mass to 185–250 and reached **6.177150**. Respectively three and one of the nonmandatory fields were common to all four selections.

Many variable choices are interchangeable in a shallow model. The sampled fit includes prior predictions, then eligibility removes them for independent selection. That is a transfer test, with limited power to identify new weak fields. Avoid turning a single importance cutoff into a production rule.

## 18 · Permutation and conditional shuffles

Refit on its top 100 fields. Within the held-out historical half of each sampled timestamp, move each of the top 18 fields between stocks. Repeat within the same timestamp and a bin of the strongest other predictor. Also move entire economic groups together using a common permutation. These samples share dates with the fitting half. They measure model reliance, with a weaker time separation than the forward refits.

![Changes in historical held-out MAE after one-column and conditional within-snapshot shuffles](assets/selection/importance.png)

[Interactive figure](assets/selection/importance.html)

`f15_main_scaled` cost **0.011802** bp to shuffle, falling to **0.001993** when conditioning. Moving the prediction family together cost 0.174149 on average, well above the 0.012075 for other history fields. Joint movement prevents a correlated copy inside that group from remaining intact. Small bins also leave more rows unmoved. This single-bin approximation is narrower than a full conditional sampler. See [Strobl et al.](https://pubmed.ncbi.nlm.nih.gov/18620558/).

## 19 · SHAP attribution

Compute mean absolute tree SHAP values and loss change on every 40th fitting row. The independent SHAP selection reached **6.172978**, won three windows against the original additive control and retained only two nonmandatory fields throughout. On a different universe that accepts prior forecasts it reached **6.138084** at 101 fields.

[SHAP](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html) allocates a fitted prediction. It is sensitive to model structure, reference distribution and treatment of substitutes. Prioritize expensive fields for deletion tests by group. Use forward loss after refitting to decide removal.

## 20 · Gradients, integrated gradients and learned gates

Train a small 48-unit GELU network for five epochs with Huber 6 and sigmoid gates penalized by 0.05 times their mean. Compare mean absolute endpoint gradients and [integrated gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) using eight steps from the standardized zero reference on every twelfth training row.

| Ranking | Forward MAE | Wins vs 6.176041 |
|---|---:|---:|
| Absolute gradients | 6.172803 | 2/4 |
| Integrated gradients | 6.175448 | 1/4 |
| Gate magnitude | 6.199126 | 0/4 |

The full S8 refit using the integrated-gradient selector scored **6.146171** versus **6.111752** with its original inputs. Gates can trade scale with downstream weights. The zero path can traverse implausible combinations. Neither is persuasive evidence for retaining a particular field in the temporal model.

[Permutation experiments](assets/selection/permutation.csv) · [Attribution columns](assets/selection/ranks.csv) · [Membership stability](assets/selection/stability.csv)

---

[Next · Optimization](Feature-Selection-Optimization.md) · [All 50 studies](Feature-Selection.md)
