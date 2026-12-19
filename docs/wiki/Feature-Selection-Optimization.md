# 21–25 · Is it worth searching over subsets?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

**The 85-field static control scored 6.165888. No search rule improved pooled MAE.** All five searches use the same eleven economic groups and a mandatory clock group. They change the method of arriving at a subset. Large fitted panels would require rebuilding target-derived features for every inner date, so the nested experiment deliberately uses static, causal snapshot variables from the original wide pipeline.

The [three inner splits](Feature-Selection-Theory.md#search-and-deployment) govern both membership and stopping. The outer ridge uses all available labels, clipped to ±12 bp for fitting, with a penalty of 0.1. The scores are absolute errors on the untouched target. A cache avoids scoring identical proposals twice. Across methods and group ablations the four histories required 252, 238, 227 and 231 distinct inner evaluations.

![Inner selection gain versus each of the four outer window gains for five search strategies](assets/selection/wrappers.png)

[Interactive figure](assets/selection/wrappers.html)

| Search | Counts in date order | Mean inner MAE | Forward MAE | Days won vs static |
|---|---|---:|---:|---:|
| Static | 85 / 85 / 85 / 85 | 6.265884 | 6.165888 | — |
| Add groups | 76 / 81 / 81 / 84 | 6.265624 | 6.166185 | 53 |
| Remove groups | 72 / 81 / 81 / 84 | 6.265602 | 6.166236 | 52 |
| Recursive | 85 / 85 / 81 / 84 | 6.265690 | 6.165889 | 29 |
| Floating | 72 / 81 / 81 / 84 | 6.265602 | 6.166236 | 52 |
| Random | 75 / 77 / 77 / 77 | 6.266005 | 6.166334 | 37 |

Compare gains within a column. The historical inner periods and forward periods have different market conditions. Tied days count for neither rule.

## 21 · Forward selection

Start with the clock. At each step add the group giving the lowest average inner MAE. Evaluate the entire path including its start. Inner savings of 0.000260 bp turned into a **loss of 0.000297**. A group whose value depends on a second group can enter late. Use the path to identify cheap baselines, especially when group costs differ sharply.

## 22 · Backward elimination and deletion checks

Start with every group and remove the least costly one at each step. The chosen set lost **0.000348** bp. Single removals were more informative. Dropping order-book fields cost **0.022671**, liquidity 0.004688 and price dislocations 0.003874. Removing the risk group cost 0.000044. Protect the book inputs in the next reduced static model. Recheck this conclusion when prior model outputs are available.

## 23 · Recursive elimination

Eliminate the group with the smallest joint coefficient norm across inner fits and choose the stopping point by inner MAE. Two origins kept every field. Pooled loss increased by **0.000001** with a paired five-day interval for gain of approximately [−0.000046, +0.000046]. A tiny pruning benefit is unresolved. Group norm also tends to favor larger sets of coefficients.

## 24 · Floating selection

After each addition allow a removal if it strictly improves the inner score. Avoid repeats and cap the addition loop at twice the group count. The chosen panels scored exactly the same as backward elimination. Treat this as a duplicate outcome when assessing the weight of evidence. There is little case for extra search complexity on this group partition.

## 25 · Random group search

Draw 128 proposals at inclusion probability 0.55 with seed 2041 and keep the best inner score. Even that score trailed the all-fields control on average. The forward loss rose **0.000446** bp. This search can miss the full set entirely. Include the incumbent explicitly when using stochastic search operationally. Contrast this with the [random field budgets](Feature-Selection-Dimensionality.md), which measure a different null.

[All inner scores and chosen groups](assets/selection/wrappers.csv) · [Window outcomes](assets/selection/windows.csv) · [Search code](../../analysis/selection_wrappers.py)

---

[Next · Dimensionality](Feature-Selection-Dimensionality.md) · [All 50 studies](Feature-Selection.md)
