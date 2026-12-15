# Learning features from the Optiver target

[Prediction target](Prediction-Target.md) · [Feature deep dive](Feature-EDA-DeepDive.md) · [Synthetic index](Synthetic-Index-Weights.md) · [Results and code](#results-and-reproduction)

**The best candidate for another test is a CatBoost refit with eight inputs from two auxiliary model families, direction and size (20) and conditional quantiles (21).** Its centered MAE fell from **6.122190 to 6.117410 bps** on 1,319,944 labeled rows. That saves 0.004780 bps, or about 0.078%. It won three of four forward windows. The last window lost 0.000995 bps.

**Keep the existing baseline until an independent test.** The eight inputs were selected after examining these dates. They improved large-move forecasts enough to outweigh slightly worse performance on the other 95.13% of rows. Rebuilding with all 100 primary inputs yielded a smaller gain and a larger last-window loss.

[01–04 Stock history](#stock-and-auction-history) · [05–08 States](#encoding-market-states) · [09–15 Forecast errors](#learning-from-forecasts-already-issued) · [16–19 Stock relationships](#relationships-between-stocks) · [20–25 Supervised features](#supervised-representations-and-daily-updates) · [Follow-ups](#what-the-eight-inputs-contribute)

## What changed MAE?

Positive gains mean lower absolute error. **Wide** is the 101-input CatBoost. For centered predictions, subtract the current batch's weighted mean forecast from every stock, using the [fold's recovered weights](Synthetic-Index-Weights.md). This uses all 200 visible stocks before filtering missing outcomes. Raw and centered MAEs both use the original target in basis points.

| Model | Raw MAE | Centered MAE | Gain vs centered wide | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Wide | 6.124087 | 6.122190 | 0 | — |
| Matched correction | 6.123311 | 6.120525 | +0.001664 | [+0.001333, +0.002008] |
| Correction with all 100 | 6.122748 | 6.120245 | +0.001945 | [+0.001433, +0.002409] |
| Correction with 20 + 21 | 6.123050 | 6.120102 | +0.002088 | [+0.001736, +0.002470] |
| CatBoost with all 100 | 6.122853 | 6.118532 | +0.003658 | [+0.001738, +0.005660] |
| CatBoost with 20 + 21 | 6.123715 | 6.117410 | +0.004780 | [+0.003176, +0.006507] |

The matched correction already saves 0.001664 bps without any new feature family. The 25 individual tests below measure **additional** gain over that correction. The two CatBoost refits train from scratch on wide plus the selected features. Their gains depend on centering. The eight-input refit improved raw MAE by only 0.000372 bps. Its centered advantage over the 100-input refit was 0.001121 bps, with a paired interval of [−0.000541, +0.002758].

### Where the improvement came from

The last two columns split the **eight-input** gain by realized target magnitude. Each reports MAE gain within that group. A large move exceeds the training sample's 95th percentile of absolute target, ranging from 18.11 to 18.75 bps across windows.

| Days | Wide centered MAE | All 100 gain | Eight gain | Large moves | Other rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| 330–359 | 6.172012 | +0.009099 | +0.004420 | +0.110558 | -0.001525 |
| 360–389 | 6.403580 | +0.006523 | +0.008424 | +0.133933 | +0.001133 |
| 390–419 | 6.328245 | +0.004431 | +0.007270 | +0.194031 | -0.002750 |
| 420–449 | 5.584966 | -0.005420 | -0.000995 | +0.145653 | -0.006436 |
| Pooled | 6.122190 | +0.003658 | +0.004780 | +0.145441 | −0.002415 |

![Large moves improved all four windows. On other rows the eight-input refit lost in three windows.](assets/target/features/contributions.png)

[Interactive chart](assets/target/features/contributions.html) · [Group counts and errors](assets/target/features/tails.csv)

Large moves accounted for **64,228 rows (4.87%)**. The chart multiplies each group's gain by its share of rows. In the final window, large moves contributed +0.00521 bps and other rows contributed −0.00621. The ten largest index constituents also lost 0.000952 bps pooled. Selecting rows by realized magnitude is an after-the-fact diagnostic. It cannot tell us when to switch models live. A valid follow-up would freeze both forecasts and test a blend based on **predicted** uncertainty on new dates.

## What can actually enter X?

| Source | Earliest use | Safeguard |
| --- | --- | --- |
| Official labels | Previous day, once released | The local example feed released all 33,000 finite labels for days 477–479 at second zero of the next date. Join on stock, revealed date and original second. |
| Observable completed move | Second 60 of the same auction | Use WAP at the current and exact earlier tick. Preserve missing ticks and reset each day. |
| Older prediction | Once the model has issued it | Reuse chronological out-of-sample forecasts. Never compute historical errors from a model trained on that outcome. |
| Learned maps, networks and probabilities | After fitting on earlier dates | Generate each training block with its own earlier history. Fit the outer model only after constructing those blocks. |

The example schedule is simulated in this study. A live implementation must check actual release keys and retain the last valid state if delayed. Only 03 and 25 update from newly released outcomes within a validation window. The compact model needs neither daily update. It still needs the original wide predictor at inference because its auxiliary models use that forecast.

**Two leakage checks passed on the block starting at day 330.** Replacing all held-out labels changed none of the 235 fields on the first day and changed only 03 and 25 on subsequent days. Replacing observations and wide predictions after second 300 of the first day left the first 31 snapshots unchanged. The checks exercise the feature code with saved upstream predictions. They do not certify a live API implementation.

## Reading the 25 studies

![Four-window gains over the same six-input correction with primary and alternate configurations.](assets/target/features/stability.png)

[Interactive heatmap](assets/target/features/stability.html) · [All 75 designs](assets/target/features/scores.csv) · [300 window scores](assets/target/features/windows.csv) · [46 direct comparisons](assets/target/features/contrasts.csv)

Every table below gives **pooled MAE gain in bps versus the matched correction**. Wins count strict improvements over that control in four windows. Each row compares a primary recipe with one alternative. Intervals here are pointwise for the primary. The plots use thousandths of a basis point so small differences stay legible.

![Pooled gains with individual and simultaneous 95 percent intervals for the 25 primary tests.](assets/target/features/uncertainty.png)

[Interactive intervals](assets/target/features/uncertainty.html)

Four primary families had positive lower bounds after accounting for the 25 comparisons. The largest were **21 and 20**. Completed forecast errors (14) were less stable and nearest states (24) offered little gain for the lookup cost. Estimated risk (15) won every window, yet its interval includes zero. These are development estimates on repeatedly examined dates.

## Stock and auction history

Historical volatility can identify a risky auction even when the conditional median stays near zero. A forecast correction needs evidence about where that median will move.

| Study | Primary / alternative | Primary gain | 95% interval | Wins | Alt. gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 01 · Stock profile | 60 / 20 days | -0.000140 | [-0.000243, -0.000042] | 1/4 | -0.000149 |
| 02 · Auction clock | Phase / second | -0.000128 | [-0.000190, -0.000061] | 0/4 | -0.000059 |
| 03 · Recent scale | 5 / 20 days | -0.000236 | [-0.000409, -0.000064] | 0/4 | -0.000341 |
| 04 · Directional drift | 10 / 60 days | -0.000012 | [-0.000059, +0.000034] | 1/4 | -0.000104 |

**01 · Stock profile.** Over 60 completed days estimate each stock's target median, median absolute deviation, mean sign, fraction beyond ±20 bps and $Q_{.9}+Q_{.1}-2Q_{.5}$. Both lookbacks hurt. Keep the profiles for monitoring stock heterogeneity.

**02 · Auction clock.** Estimate median, mean absolute move, positive fraction and tail rate by stock and phase. Compare exact stock × second cells, requiring 30 observed labels. Finer timing reduced the loss but left fewer independent days per cell. Skip both as correction inputs.

**03 · Recent scale.** Each morning divide the stock's five-day mean absolute target by its fixed 60-day reference at block start. Include the ratio and recent level. Extending to 20 days hurt further. Updating daily lost 0.000028 bps relative to freezing the five-day features on the first morning. Use for volatility monitoring.

**04 · Directional drift.** Subtract the stock's 120-day target median from its previous 10-day median. Add the short median and mean sign. A 60-day alternative was worse. Neither supports an unconditional drift correction.

## Encoding market states

Let $u$ denote signed imbalance divided by matched plus imbalance size, $q$ denote bid size minus ask size divided by their sum, and $g=10^4(\mathrm{reference}/\mathrm{WAP}-1)$. Does the same visible pressure imply different future moves for different stocks?

| Study | Primary / alternative | Primary gain | 95% interval | Wins | Alt. gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 05 · Signal bins | 10 / 5 bins | -0.000384 | [-0.000529, -0.000240] | 1/4 | -0.000474 |
| 06 · Stock shrinkage | 500 / 50 prior rows | -0.000192 | [-0.000346, -0.000024] | 1/4 | -0.000035 |
| 07 · Joint states | Spread / stock | -0.000109 | [-0.000214, -0.000004] | 2/4 | -0.000075 |
| 08 · Stock response | 120 / 30 days | -0.000053 | [-0.000290, +0.000204] | 2/4 | -0.000098 |

**05 · Signal bins.** Cut each of $q,u,g$ separately into historical deciles. Attach the four target summaries from 02. Quintiles also lost. These step functions can drift at each refit and largely re-express inputs already available to the trees. Drop them.

**06 · Stock shrinkage.** For stock × phase × sign of $u$, estimate mean target, positive rate and mean magnitude as $(n\bar z+\alpha\bar z_{\mathrm{phase,side}})/(n+\alpha)$. Include support and the signed deviation from the parent mean. Reducing $\alpha$ from 500 to 50 recovered 0.000157 bps. Neither version beat the control overall. Avoid a universal shrinkage strength.

**07 · Joint states.** Combine phase, signs of $q,u$ and spread above its historical median. Compare replacing the spread flag with stock ID. Use the summaries from 02. The primary improved in the last two windows but lost heavily on days 360–389. The stock version lost in all four. Defer finer partitions.

**08 · Stock response.** Fit each stock's $y$ on centered $u,q,g$ with ridge penalty 100 over 120 or 30 days, requiring more than 100 finite rows. Feed each current signal times its slope and their sum. The model used these inputs often but gained in only two windows. The penalty depends on units. Revisit with scaled, partially pooled responses.

## Learning from forecasts already issued

A prior prediction can be compared with a completed or partly completed move. The current forecast still covers a fresh 60 seconds. Within an auction, for elapsed seconds $h$ define

$$
r_{i,t}^{(h)}=10^4\left(\frac{\mathrm{WAP}_{i,t}}{\mathrm{WAP}_{i,t-h}}-1\right),\qquad
z_{i,t}^{(h)}=r_{i,t}^{(h)}-\frac{\sum_{j\in A}w_jr_{j,t}^{(h)}}{\sum_{j\in A}w_j}.
$$

$A$ contains stocks observed at both endpoints. Write $z_t=z_t^{(60)}$, $p_t$ for the original wide forecast and $e_t=y_t-p_t$ for the error observed after release. At time $t$ we can form $\tilde e_t=z_t-p_{t-60}$. It approximates the error on the forecast issued **one minute earlier**.

Across 1,175,902 finite aligned pairs, $z_t$ reproduced the earlier label with MAE **0.004234 bps**, versus **0.847044** for equal weights. The [proxy audit](assets/target/features/proxy.csv) uses an exact 60-second join within each stock and day. The predictive test in 09 asks a different question.

| Study | Primary / alternative | Primary gain | 95% interval | Wins | Alt. gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 09 · Prior minute | 60 / 10 s spacing | -0.000022 | [-0.000118, +0.000072] | 2/4 | -0.000067 |
| 10 · Reversal | Auction / book | -0.000023 | [-0.000067, +0.000014] | 1/4 | -0.000005 |
| 11 · Unfinished forecast | 30 / 10 s elapsed | -0.000029 | [-0.000067, +0.000012] | 1/4 | +0.000108 |
| 12 · Historical errors | 10 / 60 days | -0.000165 | [-0.000245, -0.000085] | 0/4 | -0.000049 |
| 13 · Error direction | Spread / stock | -0.000341 | [-0.000445, -0.000230] | 3/4 | -0.000004 |
| 14 · Completed error | 60 / 10 s spacing | +0.000146 | [+0.000062, +0.000231] | 2/4 | +0.000080 |
| 15 · Predicted risk | Magnitude / flags | +0.000080 | [-0.000007, +0.000167] | 4/4 | +0.000032 |

**09 · Prior minute.** Use $z_t,z_{t-60}$, their difference and average. A 10-second separation overlaps the underlying returns for 50 seconds. Neither full recipe helped. With only the two non-overlapping levels, weighting saved 0.000060 bps versus control and equal weights saved 0.000066. Reconstruction accuracy alone gives little reason to favor weighting here.

**10 · Reversal.** When $z_t u_t<0$, use $-z_t$ as a potential reversal, otherwise zero. Add $z_t$, $z_t u_t$ and $z_t$ times absolute pressure. Compare replacing auction pressure with $q_t$. Skip both. A conflicting book gave no reliable reversal rule in this test.

**11 · Unfinished forecast.** At $h=30$ seconds, use the prior prediction, $p_{t-h}-z_t^{(h)}$, its product with $p_t$ and the surprise $z_t^{(h)}-(h/60)p_{t-h}$. The proportional path is a heuristic. The **10-second** version gained 0.000108 bps in aggregate and won all four windows. At 50 seconds the gain was 0.000021. Retest 10 seconds against its own lagged prediction alone. The 30-second version lost to that simpler comparator at 30 seconds in every window.

**12 · Historical errors.** Compute stock median error and mean absolute error over 10 days, adding corresponding 120-day stock × phase summaries. A 60-day lookback softened the loss. Skip the correction. An older model's error profile may be stale.

**13 · Error direction.** In 07's cells estimate mean $\operatorname{sign}(e)$, its magnitude and $P(e>0)$. A positive mean sign indicates more underpredictions than overpredictions, with ties assigned zero. Three wins were overwhelmed by a 0.001617 bps loss in the second window. Reject the pooled rule.

**14 · Completed error.** Use $\tilde e_t$, its absolute value, cross-sectional percentile, six-tick mean and value 60 seconds ago. Compare a 10-second lag. The primary beat an identically summarized return proxy by 0.000120 bps in aggregate with three wins. One error versus one return gained only 0.000008. Retest the whole summary cautiously. Tail MAE rose 0.003591 bps versus control.

**15 · Predicted risk.** Predict median absolute error and supply it together with $p$ divided by that estimate. Compare two classifiers for errors above 15 bps in magnitude and wrong direction. The primary improved all four windows but its pointwise interval includes zero. Keep as a secondary confidence signal.

## Relationships between stocks

Fit all relationships on the previous 120 days. Standardize each history column and fill unavailable standardized observations with zero. This attenuates relationships with poor overlap. An edge from one stock to another carries observable signals. For signed peer averages divide the weighted sum by the available absolute weight. Set self-edges to zero except in the explicitly defined projection in 18.

| Study | Primary / alternative | Primary gain | 95% interval | Wins | Alt. gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 16 · Peer network | Signed / absolute y | -0.000046 | [-0.000368, +0.000274] | 2/4 | -0.000152 |
| 17 · Directed response | 10 / 30 links | -0.000058 | [-0.000101, -0.000015] | 1/4 | -0.000082 |
| 18 · Target factors | 3 / 8 axes | +0.000196 | [-0.000392, +0.000761] | 2/4 | +0.000136 |
| 19 · Peer errors | Error / target links | -0.000048 | [-0.000082, -0.000012] | 0/4 | -0.000017 |

**16 · Peer network.** Keep the ten largest absolute off-diagonal associations per stock from standardized target cross-products. Propagate current 10-second return, $u$ and $q$. Compare networks trained on absolute targets, earlier model errors and trailing returns. The latter two gained −0.000041 and −0.000283 bps versus control. The target network beat the return network but still lost overall. Defer.

**17 · Directed response.** Regress each stock's future target on the synchronized vector of trailing 10-second standardized returns with ridge penalty 1,000 and own coefficient constrained to zero. Keep the top 10 by absolute slope. Use the projected return, signed pressure aggregate and coefficient mass. Three and 30 edges also lost. Skip. Historical predictive coefficients do not establish causal propagation.

**18 · Target factors.** Let $V$ contain the top three eigenvectors of historical standardized target cross-products. Project live standardized returns and pressure through $VV^\top$. Add return residual and diagonal leverage. Eight axes gave a smaller gain. Both lost in the last two windows and uncertainty was the largest of any family. Compare a return-only projection of equal size before attributing the gain to supervision.

**19 · Peer errors.** Use 16's network on historical $e$ to aggregate current $\tilde e$, its magnitude and sign. Include own error times peer error. Rebuilding links from $y$ or returns also failed. The residual graph lost in every window. Favor the own-stock test in 14.

## Supervised representations and daily updates

For 15 and 20–24, draw 80,000 labeled rows without replacement from the preceding 120 days. Use $q,u,g$, trailing 10-second return, $p$, spread, log depth, 10-second pressure revision and clock. Normalize using this sample, impute missing standardized values with zero and clip at ±8. Nearest-neighbor search uses only the first four fields. Auxiliary boosting uses 32 trees, 15 leaves and at least 400 samples per leaf.

| Study | Primary / alternative | Primary gain | 95% interval | Wins | Alt. gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 20 · Direction and size | Full / direction | +0.000282 | [+0.000149, +0.000429] | 3/4 | +0.000278 |
| 21 · Quantiles | 10–90 / 25–75 | +0.000310 | [+0.000192, +0.000438] | 3/4 | +0.000367 |
| 22 · PLS | 2 / 5 scores | +0.000094 | [+0.000017, +0.000170] | 2/4 | +0.000082 |
| 23 · Tree regions | Depth 3 / 6 | -0.000132 | [-0.000270, -0.000001] | 3/4 | +0.000242 |
| 24 · Nearest states | 32 / 8 neighbors | +0.000056 | [+0.000022, +0.000091] | 3/4 | -0.000031 |
| 25 · Daily calibration | 20 / 5 days | -0.000023 | [-0.000092, +0.000042] | 1/4 | -0.000007 |

**20 · Direction and size.** Learn $\pi=P(y>0)$, median absolute movement $m$ and probability of a move beyond ±20 bps. Include $(2\pi-1)m$ as an interaction. Direction alone earned 0.000278 bps. Size and tail together lost 0.000014. Prefer the single probability for a lightweight model. The product has no general interpretation as a conditional median.

**21 · Quantiles.** Supply estimated median, median minus $p$, $Q_{.90}-Q_{.10}$ and $Q_{.90}+Q_{.10}-2Q_{.50}$. Using quartiles beat the outer quantiles in all four windows, with a small pooled advantage of 0.000057 bps and a paired interval spanning zero. Separately estimated quantiles can cross. Width measures fitted spread and lacks a coverage guarantee.

**22 · Partial least squares.** Extract two or five successive scores using their covariance with $y$. Two improved only in the later windows. The simultaneous interval includes zero. Defer until component orientation and stability across refits are checked.

**23 · Tree regions.** Fit a depth-three regression tree on the sign of $y$ with at least 700 samples per leaf. Encode each leaf using its target median, positive fraction, mean absolute target and median error. Depth six reversed the pooled result and gained 0.000242 bps. Retest deeper partitions on fresh dates. Leaf summaries and splits share historical rows, so small leaves can exaggerate separation.

**24 · Nearest states.** Find 32 historical neighbors in standardized $(q,u,g,r^{(10)})$ by Euclidean distance. Use target median, mean sign, mean magnitude and distance to the last neighbor. Eight neighbors lost. The 32-neighbor gain was tiny and one window tied. Require a latency check before keeping the search.

**25 · Daily calibration.** Estimate two separate corrections from the previous 20 released days per stock. On finite prediction–outcome pairs use

$$
b=\frac{\sum e}{n+500},\qquad
k=\operatorname{clip}\left(\frac{\sum pe}{\sum p^2+2000},-0.5,0.5\right),\qquad
a_t=b+kp_t.
$$

Supply $b,k,a_t$ as inputs. Five days also lost. Sixty days gained 0.000083 bps and beat 20 days in every window. Daily refreshing versus freezing 20-day estimates gained just 0.000032, with an interval spanning zero. **Avoid adding $a_t$ directly to the forecast.** Doing so cost 0.007580 bps versus centered wide. Half-size addition gained 0.000407 against wide but trailed the matched correction by 0.001258.

## What the eight inputs contribute

These follow-ups use the same small correction model as the primary screen. They help distinguish a second forecast from useful information about its distribution.

| Inputs beyond the matched correction | Gain in bps | Wins |
| --- | ---: | ---: |
| Median and difference from wide | +0.000156 | 2/4 |
| Width and asymmetry | +0.000117 | 4/4 |
| Median, difference and positive probability | +0.000307 | 2/4 |
| All four quantile features | +0.000310 | 3/4 |
| All eight inputs from 20 and 21 | +0.000424 | 3/4 |

Adding shape to the median features saved **0.000155 bps** with a paired interval of [+0.000094, +0.000214]. Adding positive probability to the median features saved **0.000151** and won every comparison with that smaller model. Adding the entire direction and size block to 21 saved 0.000113 with an interval spanning zero. On these dates, the simplest useful alternative is the median pair plus positive probability. Only the full eight and all 100 received new CatBoost refits.

## Research protocol

1. **Build chronological histories.** The [wide baseline](Synthetic-Index-Catalog.md#e-research-protocol) supplies out-of-sample predictions in 30-day blocks from day 90 through 449. Each uses up to 120 earlier days. Blocks starting at 210 produce the new features using 120 earlier days of predictions and outcomes. The four evaluation blocks start at days 330, 360, 390 and 420. Dates overlap across training histories. The 120 evaluation dates are distinct.
2. **Preserve availability.** Historical cells and learned models stay fixed within each block apart from the daily updates in 03 and 25. Phase boundaries here are seconds 240, 300 and 490, so second 480 stays in the last group with an observable 60-second endpoint. Cell estimates require 100 finite observations unless stated otherwise. Study 06 uses individual counts with a pooled parent. Side, missing and neutral states are distinct for the sign codes. Before day 330 the return proxy uses equal weights. From 330 it uses training-only recovered weights. This changes the proxy between training and validation, especially in the first fold. The direct weighting comparison in 09 addresses only that recipe.
3. **Match the correction.** In each window use the saved 250,000-row sample from the preceding 120 days, stock–phase balancing exponent 0.25, and the uncentered error $y-p$ as the response. Fit a 12-tree LightGBM absolute-loss correction with depth three, seven leaves and learning rate 0.05. The control sees $p$, clock, $u,q,g$ and trailing 10-second WAP return. Each primary and alternative adds only the designated fields. The joint correction adds all 100 primary fields. Refit CatBoost separately with 2,400 trees at depth seven. All gains use unweighted evaluation rows.
4. **Score uncertainty.** For forecasts $a$ and $b$, gain is $\mathrm{MAE}(a)-\mathrm{MAE}(b)$ with $a$ the reference. Resample paired daily error sums and row counts together in circular five-day blocks within each window, 1,999 draws. Use percentile intervals. For simultaneous bands take the 95th percentile of the maximum absolute centered bootstrap deviation divided by each estimate's bootstrap standard deviation across the 25 primary contrasts. This accounts for those 25 comparisons only. Intervals condition on fitted models and omit seed variation, exploratory choices and future regime changes.
5. **Keep the decision separate.** These repeated development windows do not provide a final holdout. Freeze the eight-input specification, forecast centering and comparison before testing on fresh dates. Track large moves, other rows, heavy constituents and inference time. Do not use a future return, current label, sibling stock's future target or a fitted-in-sample error as a live input.

## Results and reproduction

[Model scores and subgroup gains](assets/target/features/scores.csv) · [Window scores](assets/target/features/windows.csv) · [Paired comparisons](assets/target/features/contrasts.csv) · [Tail contributions](assets/target/features/tails.csv) · [Proxy reconstruction](assets/target/features/proxy.csv)

In the files, **vs_control** uses the centered six-input correction as reference. **vs_wide** uses centered wide. **raw_gain_vs_wide** uses uncentered forecasts. The contrast file always subtracts candidate MAE from reference MAE. Each row in the window file refers to 30 consecutive dates starting at the listed date. A design can be a fitted model, a frozen-state check or a direct adjustment.

Start from the [synthetic index study](Synthetic-Index-Weights.md#reproduce-the-study) through the baseline predictions and fold weights. Reuse its saved chronological history if available. Then run the following from the repository root.

~~~powershell
uv run --locked --group eda --group catboost python -m analysis.index_history --device GPU --resume
uv run --locked --group eda --group catboost python -m analysis.target_history --device GPU
uv run --locked --group eda --group catboost python -m analysis.target_features
uv run --locked --group eda --group catboost python -m analysis.target_audit
uv run --locked --group eda --group catboost python -m analysis.target_screen
uv run --locked --group eda --group catboost python -m analysis.target_refit --device GPU
uv run --locked --group eda --group catboost python -m analysis.target_report
uv run --locked --group eda --group catboost python -m analysis.target_charts
~~~

Use the same device throughout. GPU refits can vary slightly. The release audit also requires the original local competition zip. Local checkpoints in **artifacts/target-features/** contain predictions, feature blocks and daily loss sums. Only aggregates and charts are published here. Use the resume flag only when the inputs and recipes are unchanged. Refresh the narrative and tables after a rerun.

[Forecast history](../../analysis/target_history.py) · [Feature definitions](../../analysis/target_features.py) · [Networks and auxiliary models](../../analysis/target_supervision.py) · [Leakage checks](../../analysis/target_audit.py) · [Corrections](../../analysis/target_screen.py) · [Refits](../../analysis/target_refit.py) · [Metrics](../../analysis/target_report.py) · [Charts](../../analysis/target_charts.py)
