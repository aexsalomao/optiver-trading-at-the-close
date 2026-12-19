# 46–50 · Does the subset improve the forecast we will use?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

The existing ensemble gives 45% to the archived full CatBoost forecast, 45% to the three-seed **Huber A5** forecast on the independent 1,252 and 10% to **S8**, a supervised temporal convolutional network trained for eight epochs on 101 original fields. A5 is configuration A after five epochs. S8 is a separate network and training schedule. Neither requires JEPA pretraining.

## 46 · Consensus selection

Take percentile ranks within the unique independent universe for mutual information, stability, tree importance, SHAP, integrated gradients, strong elastic net and historical median gain. Try mean, median and votes in the top decile, breaking vote ties by mean score. These rules rank fields before any forward label is used. They are supplementary experiments motivated by disagreement between selectors.

| Fixed lookup reader | Fields | Forward MAE |
|---|---:|---:|
| Original | 101 | 6.176041 |
| Mean rank | 101 | 6.170157 |
| Top-decile voting | 101 | 6.170040 |
| Median rank | 101 | 6.168883 |
| Stability alone | 101 | 6.166458 |
| Original plus 49 by mean rank | 150 | 6.161595 |
| All independent | 1,252 | 6.157657 |

Voting helped against the original lookup baseline. Stability alone did better at fixed width. These rankings share both observations and related estimators. Seven votes do not amount to independent replications. The full 150-field model refits below used **tree priority**, a different rule from the 150-field consensus row.

## 47 · Residual relevance and specialist diversity

For a historical out-of-fold forecast $b_i$, rank by $|\sum x_{ij}\operatorname{sign}(y_i-b_i)|/n$. This estimates the magnitude of a local absolute-loss slope for a linear adjustment when residuals have no atom at zero. It does not optimize a free-standing network.

The residual panel scored **6.178653** in the additive reader and **6.149804** in S8. Its 10% ensemble replacement scored **6.099099**. Equally averaging six additive specialists for order book, auction, market/relative, temporal, historical and risk/coverage fields scored 6.182950 alone and 6.099485 in the blend. Both failed the existing 6.095948 threshold.

The raw additive model had a lower error cosine with the anchor (0.985634) than S8 on 101 (0.994381) and a worse blend (6.099720). Shared target variation dominates this uncentered cosine. Prefer paired mixture errors over a diversity score. A future residual correction should learn the adjustment on historical predictions from the exact deployed model.

## 48 · Transfer, regimes and the cost of extra inputs

Fix model, training duration and seed. Replace the original 101 by the first 101 tree-selected independent fields, or keep all 101 and append the first 49 new eligible names. The latter helped 128-tree CatBoost by **0.001137** bp but worsened S8 by 0.009469 and the A5 tabular swap by 0.008056. The original 101-field A5 control retains its seven-channel causal context. It is separate from the archived 1,252-field A5 in the ensemble.

Only `f18_main_pressure` entered the 49 additions in every history. This [historical target-factor projection](Target-Informed-Feature-Engineering.md) is an interesting one-field follow-up. Its recurring selection alone does not establish incremental value. CatBoost fit and forecast times here averaged 13.4 seconds on 101 and 26.5 seconds on 150, with concurrent work and unequal category costs. No live latency claim follows.

![S8 performance differences by clock, spread, noise, large constituents and target tails](assets/selection/slices.png)

[Interactive figure](assets/selection/slices.html)

The extra 49 improved S8 on major constituents (4.339753 vs 4.346265) and absolute target tails (43.400804 vs 43.499037). The latter subset contains 13,327 scored rows above the training 99th percentile. It is unavailable at prediction time. Wider spreads, recent noise and auction clock are observable. Validate any gate on a fresh interval. The 240–290 s slice covers forecasts approaching the 300 s publication event.

## 49 · Chasing the last winner

Start at 330 with the original 101. Thereafter choose among that control and seven seed-2026 S8 variants using only completed earlier windows, weighted by their finite label counts. Test both standalone MAE and fixed 10% blend MAE as decision objectives.

Both policies chose the same sequence, **original → +49 → original → original**. Both scored **6.096261**. The switch at 360 cost 0.001252 bp there. One apparent win was too weak a reason to switch. Keep the control as the default when a small first-month lead is the only evidence.

## 50 · Matched seeds and allocation

![Standalone and ensemble performance of three S8 panels across three seeds and their mean forecasts](assets/selection/seeds.png)

[Interactive figure](assets/selection/seeds.html)

Three-seed averaging on the original 101 improved standalone S8 by **0.005216** bp versus seed 2026, winning every window. It slightly worsened the 10% blend, from 6.095948 to 6.096120. At the same three-seed budget the extra 49 lost 0.003338 bp standalone, with gain interval [−0.008616, +0.002271]. The tree-selected 101 lost 0.029054, interval [−0.033776, −0.023931]. Compare equal seed counts before crediting a change to feature selection.

![Forecast MAE at three allocations for original S8 seeds and alternative three-seed panels](assets/selection/allocation.png)

[Interactive figure](assets/selection/allocation.html)

Let $B$ be the equal CatBoost/Huber A5 anchor. Score $(1-a)B+aS$ for $a\in\{0.05,0.10,0.20\}$. Changing **only** the allocation to 20% put the original 101 at **6.093972**, versus 6.095948 at 10%. Pooled MAE fell by 0.001976 bp. The new allocation won 96 of 120 days, with gains of 0.001786, 0.001485, 0.002580 and 0.002053 by window. The paired five-day interval for the pooled gain was [0.001561, 0.002399].

Seeds 2027 and 2028 scored 6.094668 and 6.094750 at 20%, compared with 6.096295 and 6.096343 at 10%. Their mean with seed 2026 scored 6.094168 at 20%. The 20% weight is the **end of the tested grid**. The conservative simultaneous comparison covering 36 allocations and eight matched standalone contrasts includes zero for this gain. These comparisons share observations, and the wider band is dominated by high-variance standalone effects. No subset change earned a promotion.

The [follow-up on dates 450–480](Feature-Selection-Forward.md) kept the original features and compared the two fixed allocations. The original S8 seed saved 0.001248 bp on 450–479. The final date was nearly tied.

[Adaptive replay](assets/selection/policy.csv) · [Allocation by window](assets/selection/allocation.csv) · [Seed-matched comparisons and bands](assets/selection/matched.csv) · [Training measurements](assets/selection/fits.csv)

---

[Next · Results](Feature-Selection-Results.md) · [All 50 studies](Feature-Selection.md)
