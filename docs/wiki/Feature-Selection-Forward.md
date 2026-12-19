# Does doubling S8’s weight help on later dates?

[Feature selection](Feature-Selection.md) · [Original allocation study](Feature-Selection-Ensembles.md#50--matched-seeds-and-allocation) · [Four-window results](Feature-Selection-Results.md)

**Use 40% CatBoost, 40% Huber A5 and 20% S8 as the local research default.** With the original S8 seed, the change saved **0.001248 bp** of MAE on dates 450–479, about **0.021%**. It won on 22 of 30 dates and in all six five-date blocks. Both blends run exactly the same models, so the change adds no inference work.

| Evaluation period | Scored rows | 45/45/10 MAE | 40/40/20 MAE | MAE saved (bp) | Dates won |
|---|---:|---:|---:|---:|---:|
| 330–449 · original search | 1,319,944 | 6.095948 | 6.093972 | +0.001976 | 96/120 |
| **450–479 · fixed comparison** | **330,000** | **5.823233** | **5.821985** | **+0.001248** | **22/30** |
| 480 · last labeled date | 11,000 | 4.774162 | 4.774003 | +0.000159 | 1/1 |
| 450–480 · combined check | 341,000 | 5.789392 | 5.788179 | +0.001213 | 23/31 |

**How fresh are these dates?** The allocation search ended at 449. The next 30 dates were new to this comparison, though [neural tuning](Neural-Configuration-Study.md) and the [outlier study](Outliers-and-Robust-Learning.md) had already evaluated component models there. Date 480 falls beyond those comparisons. It appeared in the [example API replay](Kaggle-Inference.md#verification-on-kaggle), so we show it separately. The public labels end there. All scores are local, and a fully blind test remains outstanding.

## What changed between the blends?

For each row, let $C$ be CatBoost, $A$ the average Huber A5 forecast and $S$ the supervised S8 forecast. Each component has its synthetic-index-weighted mean removed at each timestamp. With $B=(C+A)/2$, the two predictions are

$$
\hat y_{10}=0.9B+0.1S,\qquad
\hat y_{20}=0.8B+0.2S,\qquad
\hat y_{20}-\hat y_{10}=0.1(S-B).
$$

The blends differ only when S8 disagrees with the other models. We score both against the same unmodified targets. A positive gain means the extra step toward S8 reduced average absolute error. This tests S8’s contribution to the blend even if another model has better standalone MAE.

| Component | Frozen configuration at date 450 | Training rows from dates 330–449 |
|---|---|---:|
| CatBoost | Archived 1,384-field model, depth 7, 2,400 trees | 250,000 sampled |
| Huber A5 | 1,252-field causal TCN, five epochs, Huber threshold 6, average of seeds 2026–2028 | 1,319,944 per seed |
| S8 | Original 101-field supervised causal TCN, eight epochs, Huber threshold 6, seed 2026 | 1,319,944 |

We retained the original tree budget to isolate the weight change. We fitted S8 at the new origin and used the archived CatBoost and A5 predictions. Network weights and fitted preprocessing stayed fixed. History-based features could use labels released on earlier dates. No model or allocation was tuned on the later scores in this comparison.

## Was the improvement consistent?

![Daily MAE savings on 450–479 with six positive five-date averages](assets/selection/forward.png)

[Interactive daily results](assets/selection/forward.html) · [Daily scores for every seed](assets/selection/forward_days.csv) · [Paired intervals](assets/selection/forward_summary.csv)

The gain was **37% smaller** than in the original search. The median date saved 0.001352 bp. The best date was 450 (+0.005153) and the worst was 475 (−0.003479). Removing any one five-date block left a gain between 0.001028 and 0.001429 bp.

We resampled paired daily losses in contiguous, non-overlapping five-date blocks, with replacement, for 5,000 draws (seed 5527). The middle 95% of gains spanned **+0.000777 to +0.001780 bp**. All dates contain 11,000 rows, so equal date weights recover the row-level MAE. The interval describes variation within six observed blocks. It cannot account for prior model selection or an unseen market regime. The CSV includes one- and ten-date alternatives. The latter has only three blocks.

## Does the seed or auction phase change the decision?

| S8 forecast | 45/45/10 on 450–479 | 40/40/20 on 450–479 | Gain (bp) | Wins | Gain on 480 (bp) |
|---|---:|---:|---:|---:|---:|
| **2026 · original** | **5.823233** | **5.821985** | **+0.001248** | **22/30** | **+0.000159** |
| 2027 | 5.823171 | 5.821792 | +0.001379 | 22/30 | −0.000823 |
| 2028 | 5.822988 | 5.821519 | +0.001469 | 24/30 | −0.000994 |
| Mean of three S8 forecasts | 5.823044 | 5.821419 | +0.001625 | 24/30 | −0.000315 |

All three S8 initializations favored 20% over the month. Only the original seed favored it on the final date. Averaging predictions before scoring produced the lowest monthly MAE here, but the original seed did better in the four-window search. Keep seed 2026 for the next comparison. The alternatives share the same target rows and the same CatBoost and A5 forecasts.

![Gains by auction phase and S8 initialization with a reversal in seconds 240–290 on date 480](assets/selection/forward_clock.png)

[Interactive auction phases](assets/selection/forward_clock.html) · [Phase counts and errors](assets/selection/forward_clock.csv)

The original seed improved all four auction phases on 450–479. Seconds **240–290** accounted for **10.9% of rows and 39.6% of the gain**. That slice saved 0.004526 bp on average, then cost 0.009273 bp on date 480. The other three phases just offset that loss. Keep the weight fixed across the clock. A phase-specific rule would need its own forward test.

**Next decision.** Retain 45/45/10 as the benchmark when new labels become available. Compare both frozen allocations on identical rows before changing the seed, increasing the tree budget or searching beyond 20%. The effect is small enough that each of those changes could alter the ranking. This experiment establishes a preference between two choices and leaves the optimum open.

## Verification and reproduction

Each day has 55 snapshots of 200 stocks. We checked row keys, finite labels, index centering and the archived 50/50 CatBoost–A5 MAE of 5.825402. To evaluate date 480, we replayed 479 and 480 in order, withholding 479’s label history until 480. The 479 neural inputs matched the archive exactly. Rebuilding A5 reproduced its three archived monthly forecasts. The replay kept the original tensor layout and final minibatch size for mixed-precision inference.

All seven component forecasts matched on all 11,000 overlapping rows with **zero maximum absolute difference**. We appended only date 480. See the [overlap and centering checks](assets/selection/forward_checks.csv).

From the repository root, use the [selection environment](Feature-Selection-Results.md#reproduce-the-study), [date-450 neural archive](Neural-Configuration-Study.md#reproduce-the-study), [wide tables and A5 outputs](Outliers-and-Robust-Learning.md#reproduce-the-study) and [private inference bundle](Kaggle-Inference.md#reproduce-the-private-bundle). Use fresh `artifacts/selection/forward` and `artifacts/jepa/450` output directories if inputs or recipes change. The scripts reuse completed fits and preprocessing. The final two commands use only public tables and code.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
uv run --locked --no-sync --with $torch python -m analysis.selection_forward --fit
foreach ($step in "prepare","stream","encode","predict") {
    uv run --locked --no-sync --with $torch python -m analysis.selection_replay $step
}
uv run --locked --no-sync --with $torch python -m analysis.selection_forward
uv run --locked --no-sync python -m analysis.selection_charts forward forward_clock
uv run --locked --no-sync python -m pytest -q tests/test_selection_forward.py --no-cov
~~~

[Fit and score](../../analysis/selection_forward.py) · [Final-date replay](../../analysis/selection_replay.py) · [Charts](../../analysis/selection_charts.py) · [Verification tests](../../tests/test_selection_forward.py)
