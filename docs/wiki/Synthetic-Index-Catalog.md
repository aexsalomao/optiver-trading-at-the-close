# Synthetic index weights · Feature research catalogue

[Main study](Synthetic-Index-Weights.md) · [A. Foundations](#a-benchmark-aware-foundations) · [B. Price and liquidity](#b-price-auction-and-liquidity) · [C. Market structure](#c-cross-sectional-and-temporal-structure) · [D. Learned features](#d-advanced-and-learned-structure) · [E. Protocol](#e-research-protocol)

**Which features help predict a stock's next minute relative to the benchmark?** A stock can rise while underperforming the index. It can also show a large buy imbalance on a day when almost every auction is buy-heavy. The first problem gives us a precise historical return calculation. The second motivates testing whether a local signal means something different once we know who else is moving.

[Pims's discussion and comments](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/442851) supply the weight hypothesis. Pims reports $R^2\approx0.999999996$ for the mean implied benchmark. Our [independent recovery](Synthetic-Index-Weights.md#what-the-data-support) matched all 200 rounded weights in each training fold. The **25 directions** below extend that finding. The design tables lay out the hypotheses. Each numbered study below them shows the variants actually run, the resulting MAE and a recommendation.

## Evidence and priorities

**Keep the centered wide CatBoost as the reference.** On 1,319,944 scored rows, a separate correction based on other stocks’ recent moves showed the most promise. Putting the same three inputs inside CatBoost raised pooled MAE. No individual correction improved every window, and the final 30 days reversed several apparent gains.

We ran **113 feature designs** in both numerical (N) and categorical (C) form, plus N+C for each primary design. That gives 251 correction models per window and 1,004 fits across four windows. We also ran 12 joint CatBoost refits, four isolated lead–lag refits and a matched comparison of direct and decomposed forecasts. The [protocol](#e-research-protocol) separates corrections to an existing model from joint training. All results are development estimates.

| Priority | Finding | Decision |
| --- | --- | --- |
| **First** · [20](#20-lead-lag-and-propagation) | The numerical lead–lag correction saved **0.000671 bps**. Its simultaneous 95% band was [+0.000061, +0.001281], the only wholly positive band among 50 primary tests. | Retest as a separate correction on fresh dates. All four centered CatBoost refits lost when given those inputs directly. |
| **Next** · [07](#07-auction-price-dislocations) | Combining gap magnitudes with categorical agreement beat the numerical version by 0.000692 bps in 4/4 windows. | Isolate publication status and near/far order. The N+C comparison is exploratory. |
| **Conditional** · [16](#16-acceleration-persistence-and-reversal) and [17](#17-auction-clock-and-events) | Centered gains were about 0.001 bps for 120-second persistence and minute interactions. | Recheck those settings against centered wide. The uncentered variants were unstable. |
| **Diagnostic** · [13](#13-breadth-and-agreement) and [19](#19-missing-constituents-and-coverage) | Categorical breadth beat equal weighting in 4/4 windows, but the entire gain disappeared on centering. | Market-only features can inform stock interactions and coverage checks. An identical adjustment for every stock cancels. |
| **Defer** · [23](#23-conditional-benchmark-weights) and [25](#25-target-aligned-auxiliary-predictions) | Phase-specific weights reconstructed the benchmark less accurately. Raw-return decomposition lost to a capacity-matched direct model in all four windows. | Keep the recovered fixed map and original target. |

### Full CatBoost refits

Append 121 numerical features, 71 categorical features or all 192 to the 101-feature control. Uncentered wide scored **6.124087 bps**. Centered wide scored **6.122190 bps**. Positive gains mean lower MAE. The last column measures gain after centering both sides. The second table gives uncentered gains by date.

<!-- index joint start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123122 | +0.000965 | [-0.001026, +0.003114] | 3/4 | -0.000040 |
| C | 6.124432 | -0.000345 | [-0.001620, +0.000937] | 2/4 | -0.001688 |
| N+C | 6.123524 | +0.000563 | [-0.001474, +0.002707] | 3/4 | -0.000491 |

| Full refit | 330-359 | 360-389 | 390-419 | 420-449 |
| --- | ---: | ---: | ---: | ---: |
| N | +0.007145 | +0.003450 | +0.000612 | -0.007345 |
| C | +0.001428 | +0.003588 | -0.001349 | -0.005046 |
| N+C | +0.006395 | +0.003660 | +0.000331 | -0.008132 |

<!-- index joint end -->

**The full numerical set helped in three windows but lost 0.007345 bps in the last.** It saved 0.002032 bps through second 480 and cost 0.007748 over the last six snapshots. After centering, it scored **6.122230 bps**, effectively tied with the simpler reference. Adding the categorical set to the numerical set increased pooled MAE by 0.000402. None of the three refits had a positive lower confidence bound against wide.

### Which families improve the existing forecast?

![Paired MAE gains and uncertainty for each numerical and categorical family across four forward windows.](assets/synthetic-index/catalog/overview.png)

[Interactive overview](assets/synthetic-index/catalog/overview.html) · [All MAEs and gains](assets/synthetic-index/catalog/scores.csv) · [Matched ablations](assets/synthetic-index/catalog/contrasts.csv) · [Original single-lag refit](Synthetic-Index-Weights.md#does-the-previous-return-help-on-its-own)

Each dot is a pooled reduction in MAE in **thousandths of a basis point** for a family-specific correction. The darker bars show individual 95% intervals. The wider bars account for the 50 primary comparisons. Use the linked direction names to jump to the actual test. Expand each plot to see all four windows and alternatives. The design tables also retain candidate extensions beyond the measured recipes.

## Shared definitions

Group by **date_id and seconds_in_bucket**. For each signal $x$, let $A$ contain its finite observations with known weights. Use weights estimated on earlier training dates. Let $S=\sum_{j\in A}w_j$, $a_j=w_j/S$ and $U(x)$ denote the simple average over exactly the same names.

$$
M(x)=\sum_{j\in A}a_j x_j,\qquad D_i(x)=x_i-M(x),\qquad
L_i(x)=\frac{M(x)-a_i x_i}{1-a_i}\quad(i\in A,\ a_i<1).
$$

- The benchmark includes the current stock. Its peer average $L_i$ excludes it. For a finite local value, $x_i-L_i(x)=D_i(x)/(1-a_i)$. With full coverage, even a 4% name changes the scale by only 4.17%. A change in sign between these **two deviations** indicates an implementation error, except at rounding ties.
- Let $Q_p(x)$ be the smallest value at which cumulative eligible weight reaches $p$. For percentiles, count half the weight tied at the observed value. Let $\sigma_w(x)=\sqrt{M((x-M(x))^2)}$. For the weighted MAD use the weighted median of absolute distances from $Q_{0.5}(x)$.
- **N** is a numerical input. **C** is a categorical alternative. Preserve zero, unavailable, and not-yet-published states separately. For a first screen, use training P20/P80 as low/high cuts, P05/P95 for tails, and explicit economic thresholds where specified. Fit cuts on the appropriate unit, one record per snapshot for market regimes. Current cross-sectional quantiles use only the visible batch.
- Use exact same-stock, same-day lags. $\Delta_h$ means current minus $h$ seconds earlier. For a positive price $P$, $r_h(P)=10^4(P_t/P_{t-h}-1)$ is a **trailing** simple return in bps. Do not divide by zero or a near-zero signed signal. Retain available count and mass for every aggregation.

## A. Benchmark-aware foundations

| Direction | N · Numerical construction | C · Categorical construction | Question and control |
| --- | --- | --- | --- |
| **[01 · Constituent identity and importance](#01-constituent-identity-and-importance)** · Basic | Weight, log weight, midrank, observed share $a_i$ and weight × relative depth. | Seven exact tiers, heavy flag at 2%, or top five / next five / other. Cross tier with liquidity. | Does pooling across identities help sparse stock states? Keep `stock_id` in the control. Monotone recodings give trees nearly the same splits. |
| **[02 · Weighted cross-sectional statistics](#02-weighted-cross-sectional-statistics)** · Basic | $M$, weighted median, quantiles, standard deviation, MAD, standardized third moment, weighted percentile and $M-U$. | Weighted quintile, dispersion regime, sign agreement of $M$ and $U$. | Can a few heavy names shift the center? Compare the same statistic with equal weights and the same eligibility mask. |
| **[03 · Market-relative normalization](#03-market-relative-normalization)** · Basic | $D_i$, $D_i/\sigma_w$, weighted midrank, median-centered MAD score, $x_i/M(x)$ for stable positive scales. | Above / at / below benchmark, direction and extreme-deviation buckets. | Does common scale mask a local shock? Compare raw, raw plus center, and explicit residual. Skip zero-spread standardization. |
| **[04 · Leave-one-out peer benchmark](#04-leave-one-out-peer-benchmark)** · Basic | $L_i$, $x_i-L_i$, contribution $w_ix_i$, fraction of total absolute contribution. | Dominant contributor, peer outlier, stock and peers aligned / opposed / flat. | Can a large name make the market appear to confirm its own direction? Compare sign agreement with and without self-inclusion. |
| **[05 · Weight-group peers](#05-weight-group-peers)** · Basic | Within-tier peer center, dispersion, relative rank and residual. Top-ten mean minus rest, plus other-tier averages. | Within-tier quantile, leading group and group divergence. | Do similarly weighted names behave alike? Compare with liquidity-matched groups. The two smallest tiers have just four peers per name. |

The seven weights in percent are **0.1, 0.2, 0.4, 0.6, 0.8, 2 and 4**, with **20, 60, 60, 40, 10, 5 and 5** stocks respectively. The last ten names represent 30% of benchmark weight and only 5% of rows in a complete snapshot. This asymmetry is the motivation for 04, 05, 13 and 14.

### 01. Constituent identity and importance

The numerical set contains weight, current weight share and weight × depth relative to that stock’s training median at the same second. Compare with depth alone, weight alone and a 1/2/3 size code (other, 2%, 4%). The categorical set crosses tier with low/middle/high depth and includes a heavy-name flag.

<!-- index 01 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124433 | -0.000346 | [-0.000648, -0.000070] | 1/4 | +0.000031 |
| C | 6.124430 | -0.000343 | [-0.000582, -0.000124] | 1/4 | +0.000087 |
| N+C | 6.124394 | -0.000307 | [-0.000598, -0.000043] | 1/4 | +0.000095 |

<!-- index 01 end -->

**Keep the mapping for aggregation.** The seven-tier and depth interaction corrections each lost in the pooled sample. Coarsening the grouping to three tiers lost all four windows. The static code adds little to an existing stock ID.

<details>
<summary>View 01 ablations across all four windows</summary>

![MAE gain for Constituent identity and importance by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/01.png)

[Interactive plot](assets/synthetic-index/catalog/01.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 02. Weighted cross-sectional statistics

Use queue pressure $q$. Compare the weighted mean, SD, P20, median, P80, MAD, skew and tie-adjusted rank with a mean-and-SD pair. Categories use quintile, dispersion band and market sign. The contrast variant isolates $M(q)-U(q)$ or sign agreement.

<!-- index 02 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124494 | -0.000407 | [-0.000622, -0.000201] | 1/4 | +0.000007 |
| C | 6.124487 | -0.000400 | [-0.000589, -0.000209] | 2/4 | -0.000003 |
| N+C | 6.124470 | -0.000383 | [-0.000608, -0.000173] | 1/4 | +0.000007 |

<!-- index 02 end -->

**Drop the standalone distribution correction.** Neither robust statistics nor the low-cost mean/SD pair helped. The mean-difference correction is constant across each snapshot, so full centering removes it exactly. Use dispersion as an interaction candidate only.

<details>
<summary>View 02 ablations across all four windows</summary>

![MAE gain for Weighted cross-sectional statistics by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/02.png)

[Interactive plot](assets/synthetic-index/catalog/02.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 03. Market-relative normalization

Center the reference gap about $M$, then add its z-score, rank and relative depth divided by market relative depth. Categories use deviation sign and cutoffs at ±1.5 SD. Compare with median/MAD, the local gap alone, and the local gap plus market center.

<!-- index 03 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124451 | -0.000364 | [-0.000607, -0.000140] | 1/4 | +0.000072 |
| C | 6.124365 | -0.000278 | [-0.000522, -0.000037] | 2/4 | +0.000144 |
| N+C | 6.124451 | -0.000364 | [-0.000607, -0.000140] | 1/4 | +0.000072 |

<!-- index 03 end -->

**Keep the raw gap.** The joint sign of raw gap and market center won three windows, yet its last-window loss erased nearly the entire gain. Neither z-scores nor median/MAD normalization fixed the reversal.

<details>
<summary>View 03 ablations across all four windows</summary>

![MAE gain for Market-relative normalization by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/03.png)

[Interactive plot](assets/synthetic-index/catalog/03.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 04. Leave-one-out peer benchmark

For normalized signed pressure $u$, test the peer mean, local deviation, own contribution and absolute contribution share. Categories pair local and peer signs, mark P05/P95 residual tails and flag shares above 5%. The inclusive variant restores the stock to its own benchmark.

<!-- index 04 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123837 | +0.000250 | [-0.000275, +0.000821] | 2/4 | +0.000297 |
| C | 6.124302 | -0.000214 | [-0.000529, +0.000110] | 2/4 | -0.000034 |
| N+C | 6.123779 | +0.000308 | [-0.000183, +0.000865] | 2/4 | +0.000376 |

<!-- index 04 end -->

**Prefer the simpler inclusive comparator.** Numerical peer pressure helped in two windows and lost about 0.00204 bps in the last. Including the stock, excluding it and using equal weights gave similar pooled results. The extra self-exclusion arithmetic has no demonstrated edge here.

<details>
<summary>View 04 ablations across all four windows</summary>

![MAE gain for Leave-one-out peer benchmark by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/04.png)

[Interactive plot](assets/synthetic-index/catalog/04.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 05. Weight-group peers

Use same-tier peers for the center of $q$, excluding self. Compute inclusive tier SD, midrank, residual and the top-ten minus rest spread. Pair quintile-tail membership with the sign of tier leadership and divergence. Compare three tiers and seven groups split by training median depth.

<!-- index 05 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124647 | -0.000560 | [-0.000762, -0.000368] | 0/4 | -0.000086 |
| C | 6.124553 | -0.000466 | [-0.000667, -0.000273] | 0/4 | -0.000034 |
| N+C | 6.124655 | -0.000568 | [-0.000773, -0.000381] | 0/4 | -0.000083 |

<!-- index 05 end -->

**Reject tier peers for queue pressure.** Both primary representations lost every window. Only four other stocks support each name in the heaviest tier. Grouping by depth or pooling into three tiers reduced some losses without establishing a positive pooled result.

<details>
<summary>View 05 ablations across all four windows</summary>

![MAE gain for Weight-group peers by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/05.png)

[Interactive plot](assets/synthetic-index/catalog/05.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

## B. Price, auction and liquidity

Write $W$ for WAP, $m$ for quote midpoint, $R$ for reference price, $N,F$ for near and far prices, $I,H$ for imbalance and matched size, $s$ for the signed side flag, and $B,A_s$ for bid and ask sizes. Express price gaps in bps. Aggregate dimensionless signals first. If raw notionals are relevant, test their totals separately from stock-normalized sizes.

| Direction | N · Numerical construction | C · Categorical construction | Question and control |
| --- | --- | --- | --- |
| **[06 · Momentum and relative strength](#06-momentum-and-relative-strength)** · Basic | $r_h$ of WAP, mid and reference, $M(r_h)$, $D_i(r_h)$ and ranks for $h=10,20,30,60,120,180$ seconds. | Up / flat / down, stock versus index direction, short versus long agreement. | Does recent outperformance reverse? Start at 60 s, compare with the local return and an equal-weight residual. Only this horizon corresponds to a past target. |
| **[07 · Auction price dislocations](#07-auction-price-dislocations)** · Basic | $10^4$ times $(N-F)/R$, $(R-W)/W$ or $(N-m)/m$, their market deviations and weighted dispersion. | Near/far order, price above / below WAP, local versus market gap sign and missing-price state. | Does a local auction dislocation differ from a common repricing? Compare within publication phase and retain a no-quote fallback. |
| **[08 · Signed auction imbalance](#08-signed-auction-imbalance)** · Basic | Signed notional $sI$, normalized pressure $u=sI/(H+I)$, $M(u)$, $D_i(u)$ and opposing market pressure. | Buy / sell / neutral, alignment with benchmark, extreme signed pressure. | Does a contrarian auction face different competition for liquidity? Compare direction alone and normalize before aggregating. |
| **[09 · Matching and resolution](#09-matching-and-resolution)** · Intermediate | Matched growth, imbalance decay, $H/(H+I)$, $\Delta_h u$, weighted matching velocity and relative resolution. | Resolved / building / flipped, matched growth bands, synchronized versus local resolution. | Does pressure subside through matching or a side flip? Compare at fixed initial pressure and handle zero starting sizes explicitly. |
| **[10 · Order book pressure](#10-order-book-pressure)** · Basic | $q=(B-A_s)/(B+A_s)$, $M(q)$, $D_i(q)$ and $(W-m)/(\mathrm{ask}-\mathrm{bid})$. | Bid / ask / balanced, auction versus book agreement and local versus index conflict. | Does an unusual queue predict relative repricing? Under the standard two-queue microprice formula the last ratio equals $q/2$. Check rounding before adding both. |
| **[11 · Liquidity and trading friction](#11-liquidity-and-trading-friction)** · Intermediate | Spread divided by mid, depth $B+A_s$ relative to its stock-clock training median, spread over normalized depth and weighted changes. | Wide / tight, deep / thin, common stress versus an isolated liquidity shock. | Is the same pressure stronger when a stock alone loses depth? Control for spread and phase, cap unstable ratios using training data. |
| **[12 · Pressure-to-price response](#12-pressure-to-price-response)** · Intermediate | Recent return per unit of material pressure or normalized depth. Fit a rolling slope of completed returns on earlier $u$ and compare across tiers. | High / low sensitivity, price agreement, absorption versus continuation. | Does price resist repeated pressure? Lag the predictor before measuring response. Compare the slope with a simple sign interaction and record the number of completed pairs. |

### 06. Momentum and relative strength

For trailing WAP returns, add the market mean, deviation and rank. Categories compare local and market direction, deviation sign and agreement with the 30-second return. Vary the horizon from 10 to 180 seconds. Swap WAP for mid or reference at 60 seconds. The 30-second self-comparison contains no extra horizon information.

<!-- index 06 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124498 | -0.000411 | [-0.000791, -0.000080] | 0/4 | +0.000112 |
| C | 6.124646 | -0.000559 | [-0.000840, -0.000291] | 0/4 | -0.000132 |
| N+C | 6.124399 | -0.000312 | [-0.000680, +0.000015] | 0/4 | +0.000150 |

<!-- index 06 end -->

**Prioritize the 10-second numerical horizon for a second test.** It helped in three windows, but its interval crosses zero. The 60-second correction lost all four windows with WAP, midpoint and reference. The earlier [single-column CatBoost test](Synthetic-Index-Weights.md#does-the-previous-return-help-on-its-own) also found little incremental value at 60 seconds.

<details>
<summary>View 06 ablations across all four windows</summary>

![MAE gain for Momentum and relative strength by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/06.png)

[Interactive plot](assets/synthetic-index/catalog/06.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 07. Auction price dislocations

Compare $(N-F)/R$, $(N-m)/m$ and $(R-W)/W$ in bps, using each gap’s deviation and market SD. Pair local and market signs and flag which indicative prices have arrived. Compare with the three local gaps alone and a reference-only pair.

<!-- index 07 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124246 | -0.000159 | [-0.000769, +0.000395] | 3/4 | +0.000439 |
| C | 6.124041 | +0.000046 | [-0.000478, +0.000589] | 2/4 | +0.000021 |
| N+C | 6.123554 | +0.000533 | [+0.000048, +0.001075] | 3/4 | +0.000552 |

<!-- index 07 end -->

**Retest the mixed representation.** N+C gained about 0.00053 bps and helped in three windows. It lost about 0.00147 in the last. The local-only version and the reference-only numerical variant both lost overall. Compare the joint result with publication flags alone before adding the full block.

<details>
<summary>View 07 ablations across all four windows</summary>

![MAE gain for Auction price dislocations by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/07.png)

[Interactive plot](assets/synthetic-index/catalog/07.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 08. Signed auction imbalance

Use $u$, $M(u)$, the deviation and their local × market product. Pair directions and mark the training P05/P95 tails. Substitute the signed side flag or signed dollar imbalance before aggregation. The local control omits the market.

<!-- index 08 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123882 | +0.000205 | [-0.000259, +0.000743] | 2/4 | +0.000175 |
| C | 6.124193 | -0.000106 | [-0.000486, +0.000275] | 2/4 | +0.000059 |
| N+C | 6.123837 | +0.000250 | [-0.000207, +0.000780] | 2/4 | +0.000220 |

<!-- index 08 end -->

**Start with equal-weight normalized pressure.** Its numerical version won three windows. Aggregating signed dollars increased pooled error and the weighted numerical variant lost about 0.00217 bps in the final window. Test phase dependence before adopting a default.

<details>
<summary>View 08 ablations across all four windows</summary>

![MAE gain for Signed auction imbalance by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/08.png)

[Interactive plot](assets/synthetic-index/catalog/08.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 09. Matching and resolution

At 10, 30 and 60 seconds compare changes in $u$, log-one-plus matched growth and log-one-plus imbalance decline. Include market and relative revisions, market and relative matching velocity, relative decline and matched fraction. Distinguish a flip, resolution to zero, build, decay and unchanged magnitude. Pair local and market revision signs.

<!-- index 09 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124072 | +0.000015 | [-0.000209, +0.000238] | 3/4 | +0.000322 |
| C | 6.124393 | -0.000306 | [-0.000500, -0.000125] | 1/4 | +0.000085 |
| N+C | 6.124112 | -0.000025 | [-0.000266, +0.000202] | 3/4 | +0.000332 |

<!-- index 09 end -->

**Favor the 10-second numerical revision as a control.** Its three wins amounted to nearly zero pooled MAE improvement. Increasing the horizon to 30 seconds lost every window numerically. The equal-weight version had a slightly better pooled result. Revisit only alongside centering.

<details>
<summary>View 09 ablations across all four windows</summary>

![MAE gain for Matching and resolution by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/09.png)

[Interactive plot](assets/synthetic-index/catalog/09.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 10. Order book pressure

Combine the market and relative queue pressure with $uq$. Compare side, book–auction agreement and local–market agreement. Substitute twice the WAP displacement from midpoint in spread units. The local pair removes market context.

<!-- index 10 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124518 | -0.000431 | [-0.000646, -0.000206] | 1/4 | -0.000133 |
| C | 6.124576 | -0.000489 | [-0.000680, -0.000299] | 1/4 | -0.000118 |
| N+C | 6.124477 | -0.000390 | [-0.000604, -0.000173] | 1/4 | -0.000106 |

<!-- index 10 end -->

**Keep the original queue input.** WAP location essentially reproduced the numerical pressure result. Both variants increased error, even after centering. Market agreement categories did not rescue the block.

<details>
<summary>View 10 ablations across all four windows</summary>

![MAE gain for Order book pressure by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/10.png)

[Interactive plot](assets/synthetic-index/catalog/10.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 11. Liquidity and trading friction

Let $d$ be depth divided by that stock’s training median at the same second. Use spread in bps, $d$, spread divided by $d$ capped at training P99, and the market and local components of its change. Compare 10 versus 60 seconds and no cap. Cross spread/depth bands and local/market shock bands.

<!-- index 11 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124661 | -0.000574 | [-0.000818, -0.000335] | 0/4 | -0.000092 |
| C | 6.124648 | -0.000561 | [-0.000769, -0.000339] | 0/4 | -0.000070 |
| N+C | 6.124686 | -0.000599 | [-0.000857, -0.000347] | 0/4 | -0.000121 |

<!-- index 11 end -->

**Reject this correction.** Every configuration lost all four windows. The 60-second shock was worse than the short numerical version. Removing the cap did little. Keep liquidity as context for other signals.

<details>
<summary>View 11 ablations across all four windows</summary>

![MAE gain for Liquidity and trading friction by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/11.png)

[Interactive plot](assets/synthetic-index/catalog/11.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 12. Pressure-to-price response

Regress completed 10-second WAP returns on $u$ at the previous tick over six or twelve consecutive pairs. Use covariance divided by pressure variance plus $10^{-4}$, its deviation, return per signed pressure when magnitude is at least 0.05, and return per lagged depth ratio. Compare sensitivity bands, sign agreement and pressure magnitude × return magnitude with a simple sign product.

<!-- index 12 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124548 | -0.000461 | [-0.000658, -0.000262] | 1/4 | +0.000005 |
| C | 6.123941 | +0.000146 | [-0.000109, +0.000430] | 2/4 | +0.000495 |
| N+C | 6.124058 | +0.000029 | [-0.000258, +0.000357] | 2/4 | +0.000460 |

<!-- index 12 end -->

**Prefer a small categorical experiment.** Six-pair sensitivity and absorption states beat the numerical slope correction. Their interval still includes zero. The categorical inputs use only local data here, so equal and index weighting give exactly the same categorical test. Twelve pairs cost more in the last window.

<details>
<summary>View 12 ablations across all four windows</summary>

![MAE gain for Pressure-to-price response by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/12.png)

[Interactive plot](assets/synthetic-index/catalog/12.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

## C. Cross-sectional and temporal structure

For a recent stock return $r_i$, define the actual contribution $c_i=w_i r_i$ and the absolute contribution share $v_i=\lvert c_i\rvert/\sum_j\lvert c_j\rvert$. If all contributions are zero, keep a separate quiet state. A top contributor by movement can be a small constituent.

| Direction | N · Numerical construction | C · Categorical construction | Question and control |
| --- | --- | --- | --- |
| **[13 · Breadth and agreement](#13-breadth-and-agreement)** · Basic | $M(\mathbf1_{r>0})$ and its negative counterpart, weighted buy/sell shares, breadth minus equal breadth, sign entropy including flat names. | Broad rally / sell-off, narrow move, mixed auction pressure and breadth extremes. | Does a positive index with few rising names behave differently? Compare at similar market return and dispersion. Omit zero-mass terms in entropy. |
| **[14 · Concentration and contribution](#14-concentration-and-contribution)** · Intermediate | $c_i$, top-$k$ share of absolute moves, $\sum_i v_i^2$, signed contribution of the ten heaviest and of the rest. | Concentrated / diffuse, dominant name or tier, heavy versus other divergence. | Is a large index move carried by one stock? Compare $k=1,5,10$ with equal-weight concentration. Keep fixed heavy names separate from the largest movers. |
| **[15 · Volatility and comovement](#15-volatility-and-comovement)** · Intermediate | Trailing volatility of $M(r_{10})$, weighted mean stock volatility, $\sigma_w(r_{10})$, local/index volatility ratio and rolling correlations. | High / low volatility and dispersion, broad comovement versus isolated moves. | Are common shocks reducing relative risk? Compare with simple dispersion. Use nonoverlapping increments and flag short histories. |
| **[16 · Acceleration, persistence and reversal](#16-acceleration-persistence-and-reversal)** · Intermediate | Changes, sums, slopes and exponential averages of $M(x)$ and $D_i(x)$, sign-run lengths, short minus long momentum. | Accelerating / decelerating, reversal / continuation, persistent / transient pressure, direction transitions. | Does sustained local flow matter beyond its latest level? Reset at day boundaries and missing ticks. Compare with one lag. |
| **[17 · Auction clock and events](#17-auction-clock-and-events)** · Intermediate | $540-t$ to the final observed input, $600-t$ to the end of the last forecast horizon. Interact relative pressure, return, spread and weight with phase or a same-second training profile. | Early / middle / late, clock × side, release-crossing horizon and late pressure regime. | Does the effect change around second 300? Separate endpoint equality from crossing. Control for clock alone and changing feature availability. |
| **[18 · Asymmetry and tails](#18-asymmetry-and-tails)** · Intermediate | Weighted upper and lower quantiles, positive and negative semidispersion about $M$, weight beyond historical cutoffs, skewness and distance to tails. | Upside / downside dominance, extreme stock, local tail during market stress. | Does one-sided dispersion predict reversal? Compare with symmetric dispersion. Tail mass defined using a current weighted quantile is nearly fixed, so use historical cuts for that statistic. |
| **[19 · Missing constituents and coverage](#19-missing-constituents-and-coverage)** · Basic | Observed mass $S$, missing heavy weight, missing count and eligible near/far mass. Compare $M(x)$ with $S M(x)$. | Full / partial basket, heavy name absent, publication pattern and membership regime. | Is apparent movement driven by changing eligibility? Track unknown IDs separately. Simulate dropping a 4% name and test the fallback before deployment. |

**A useful stress case for 13 and 14.** Suppose all ten heavy names rose 10 bps over the last minute and the other 190 fell 1 bp. The benchmark rose **2.3 bps** while the simple average fell **0.45 bps**. Weighted positive breadth is 30% and count breadth is 5%. A stock down 1 bp underperformed the benchmark by 3.3 bps. This example motivates testing agreement and concentration at fixed index return. It makes no prediction about the next minute.

### 13. Breadth and agreement

Compute weighted rising, falling, buying and selling shares. Include three-way return-sign entropy and the weighted minus simple rising share. Categorize return and auction net breadth at ±0.30 and compare market and breadth signs. Change the trailing horizon from 60 to 10 seconds.

<!-- index 13 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124062 | +0.000025 | [-0.000407, +0.000478] | 1/4 | -0.000000 |
| C | 6.123483 | +0.000604 | [+0.000025, +0.001238] | 3/4 | -0.000000 |
| N+C | 6.124064 | +0.000023 | [-0.000408, +0.000475] | 1/4 | -0.000000 |

<!-- index 13 end -->

**Use breadth as context.** The categorical state gained about 0.00060 bps uncentered. It assigns the same correction to every name at a given second, so full centering cancels that gain exactly. Any incremental centered benefit would need a stock-specific interaction.

<details>
<summary>View 13 ablations across all four windows</summary>

![MAE gain for Breadth and agreement by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/13.png)

[Interactive plot](assets/synthetic-index/catalog/13.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 14. Concentration and contribution

At 60 seconds include own contribution, absolute top-$k$ share, HHI, and signed totals of the ten heaviest versus the rest. Test $k=1,5,10$. Categorize top share, individual shares at 1% and 5%, and the two groups’ directions. A zero total absolute move has no concentration estimate.

<!-- index 14 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124640 | -0.000553 | [-0.000877, -0.000234] | 0/4 | -0.000092 |
| C | 6.124752 | -0.000665 | [-0.000908, -0.000419] | 0/4 | -0.000085 |
| N+C | 6.124634 | -0.000547 | [-0.000868, -0.000224] | 0/4 | -0.000103 |

<!-- index 14 end -->

**Reject a standalone concentration correction.** Top-1, top-5 and top-10 shares all lost every window in both forms. Heavy-group concentration remains useful for explaining benchmark moves. A descriptive explanation alone does not justify shifting forecasts.

<details>
<summary>View 14 ablations across all four windows</summary>

![MAE gain for Concentration and contribution by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/14.png)

[Interactive plot](assets/synthetic-index/catalog/14.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 15. Volatility and comovement

Use six consecutive 10-second increments, then twelve and eighteen. Include market volatility, mean stock volatility, current dispersion, local/market volatility ratio and correlation. Pair volatility and dispersion bands and categorize local correlation. Every statistic uses observations through the current second.

<!-- index 15 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124766 | -0.000679 | [-0.001039, -0.000350] | 0/4 | -0.000032 |
| C | 6.124555 | -0.000468 | [-0.000738, -0.000179] | 1/4 | +0.000022 |
| N+C | 6.124724 | -0.000637 | [-0.001000, -0.000315] | 0/4 | -0.000012 |

<!-- index 15 end -->

**Retain as a risk diagnostic.** None of the numerical lookbacks won a window. The shortest categorical version won only once. Centering removed most of the loss. Short intraday correlations offer limited evidence for a location correction under MAE.

<details>
<summary>View 15 ablations across all four windows</summary>

![MAE gain for Volatility and comovement by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/15.png)

[Interactive plot](assets/synthetic-index/catalog/15.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 16. Acceleration, persistence and reversal

Track the change in relative pressure, its second difference, average, slope over six ticks, market change, signed run length and the 10-second return minus one sixth of the 60-second return. Test three and twelve ticks too. Encode sign transitions, 1/2–3/4+ runs and short-versus-long changes. A flat reading starts a new run.

<!-- index 16 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124054 | +0.000033 | [-0.000543, +0.000624] | 3/4 | +0.000621 |
| C | 6.124168 | -0.000081 | [-0.000376, +0.000209] | 3/4 | +0.000331 |
| N+C | 6.123999 | +0.000088 | [-0.000483, +0.000664] | 3/4 | +0.000686 |

<!-- index 16 end -->

**Retest 120-second persistence with centering.** This numerical variant saved about 0.00109 bps against centered wide and 0.00040 uncentered. All numerical horizons improved the first three windows but reversed in the last. The longer lookback also removes early-auction support.

<details>
<summary>View 16 ablations across all four windows</summary>

![MAE gain for Acceleration, persistence and reversal by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/16.png)

[Interactive plot](assets/synthetic-index/catalog/16.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 17. Auction clock and events

Compare five phases (before 240, exactly 240, 250–290, 300–480, after 480), minute bins and a single 300-second split. Multiply the phase code by relative pressure, relative 60-second return, spread and weight. Add seconds to the last snapshot. Categories pair phase with local relative signs and heavy membership. Use time alone as a control.

<!-- index 17 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124258 | -0.000171 | [-0.000646, +0.000291] | 3/4 | +0.000404 |
| C | 6.124495 | -0.000408 | [-0.000884, +0.000009] | 2/4 | +0.000209 |
| N+C | 6.124097 | -0.000010 | [-0.000534, +0.000481] | 3/4 | +0.000647 |

<!-- index 17 end -->

**Keep time interactions experimental.** Minute-scaled numerical inputs gained about 0.00042 bps pooled and lost 0.00335 in the last window. Clock alone lost all four. Check whether the gain survives a new date block before fitting more time partitions.

<details>
<summary>View 17 ablations across all four windows</summary>

![MAE gain for Auction clock and events by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/17.png)

[Interactive plot](assets/synthetic-index/catalog/17.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 18. Asymmetry and tails

On 60-second returns combine current weighted P05/P95, upper/lower mass beyond fixed training cuts, signed second moment about the market and distance to the nearer tail boundary (positive outside). Cross local tail membership with total tail mass band. Test 1%, 5% and 10% tails.

<!-- index 18 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124411 | -0.000323 | [-0.000688, +0.000022] | 2/4 | +0.000005 |
| C | 6.124582 | -0.000495 | [-0.000772, -0.000239] | 0/4 | -0.000046 |
| N+C | 6.124416 | -0.000329 | [-0.000701, +0.000018] | 1/4 | +0.000027 |

<!-- index 18 end -->

**Skip these tail buckets.** No categorical cutoff won a window. The numerical variants lost on average at all three cutoffs. After centering, the 5% numerical correction was nearly neutral. Retain the historical tails for evaluating error severity.

<details>
<summary>View 18 ablations across all four windows</summary>

![MAE gain for Asymmetry and tails by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/18.png)

[Interactive plot](assets/synthetic-index/catalog/18.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 19. Missing constituents and coverage

Track observed mass, missing count, missing heavy mass and near/far/joint coverage. Compare a renormalized near–far wedge in bps with the observed sum and coverage alone. Categories distinguish publication, joint mass at 95% and full coverage, missing heavy names and wedge direction outside ±0.1 bps.

<!-- index 19 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124060 | +0.000027 | [-0.000723, +0.000940] | 2/4 | -0.000000 |
| C | 6.124167 | -0.000080 | [-0.000833, +0.000777] | 2/4 | -0.000000 |
| N+C | 6.124050 | +0.000037 | [-0.000723, +0.000942] | 2/4 | -0.000000 |

<!-- index 19 end -->

**Monitor coverage even though it adds little predictive value.** All validation batches contained 200 rows. Coverage alone lost every window. In a separate stress test, remove each 4% stock in turn from a complete trailing-return basket. Renormalizing reduced benchmark MAE from 0.27003 to 0.18197 bps. Removing a 0.1% name gave 0.00804 versus 0.00756. These are reconstruction errors under simulated outages. Predictive behavior with missing heavy stocks remains unknown.

<details>
<summary>View 19 ablations across all four windows</summary>

![MAE gain for Missing constituents and coverage by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/19.png)

[Interactive plot](assets/synthetic-index/catalog/19.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

## D. Advanced and learned structure

Only pursue a learned variant if its simpler comparator leaves a repeatable error pattern. Train on completed historical examples. Freeze learned groups, coefficients and calibration for each outer validation window.

| Direction | N · Numerical construction | C · Categorical construction | Question and control |
| --- | --- | --- | --- |
| **[20 · Lead-lag and propagation](#20-lead-lag-and-propagation)** · Advanced | Lagged heavy-group factors, cross-correlations at positive lags, stock responses from regularized distributed-lag regressions. | Leader / follower, stable lag band, propagation versus decoupling. | Does yesterday's estimated lag predict later responses? Use self-excluded factors, control for own momentum, and repeat with disjoint return intervals. |
| **[21 · Market beta and factor residuals](#21-market-beta-and-factor-residuals)** · Advanced | Estimate $\beta_i$ from completed stock and market increments, shrink toward a shared slope. Test $r_i-\beta_iM(r)$, pressure residuals and phase-specific slopes. | High / low beta, residual sign, stable versus unstable exposure. | Is the fitted response better than unit loading? Compare self-excluded and full factors. Benchmark composition $w_i$ measures a different quantity from sensitivity $\beta_i$. |
| **[22 · Peer networks and latent factors](#22-peer-networks-and-latent-factors)** · Advanced | Cluster historical synchronized returns or pressure. Compute weighted peer signals, training PCA scores and reconstruction residuals. | Peer ID, loading bands, cluster-relative direction and dispersion. | Do learned peers beat tier or liquidity groups? Compare cluster stability across dates. Freeze scaling, factor axes and missing-value policy within each fit. |
| **[23 · Conditional benchmark weights](#23-conditional-benchmark-weights)** · Advanced | Fit historical regime, coverage or horizon proxies and shrink toward the recovered vector. Use $M_{\rm alt}(x)-M(x)$ as a feature. | Stable / unstable fit, high / low proxy divergence and coverage regime. | Is any drift reproducible beyond rounding and missingness? Require adequate rank and later reconstruction improvement. A different horizon lacks a directly observed competition benchmark. |
| **[24 · Nonlinear interactions and regimes](#24-nonlinear-interactions-and-regimes)** · Advanced | Weight × pressure × liquidity, relative momentum × breadth, stress × clock. Test soft cluster probabilities from training snapshots. | Heavy + buy + wide, cluster state and transitions. | Does an explicit joint state beat the same raw inputs in a tree? Report distinct days per state, pool rare levels and include an unknown code. |
| **[25 · Target-aligned auxiliary predictions](#25-target-aligned-auxiliary-predictions)** · Advanced | Predict raw stock returns in inner forward folds. Construct $M(\hat r)$, $\hat r_i-M(\hat r)$, direct-versus-decomposed spread and partial centering. | Predicted direction, disagreement, predicted relative-return quantile. | Do the auxiliary models beat direct target prediction with identical centering? Use strictly out-of-fold predictions for every training row of the second stage. Report both common support and the full period with a direct fallback after 480 s. |

### 20. Lead-lag and propagation

Fit each stock’s next 10-second WAP increment on its current increment and the latest three completed increments of the self-excluded heavy group. Center training data and use ridge penalty 500 on the summed squares scale. Pass the current peer return, peer contribution and fitted move. Encode response direction, strongest lag and coefficient magnitude band. Compare one lag, all peers and own return alone.

Let $H$ be the ten stocks with at least 2% index weight and $r_{i,t}$ the simple WAP return from $t-10$ to $t$. The three numerical inputs are $h_{i,t}$, $a_{i,t}$ and $a_{i,t}+\hat\beta_i r_{i,t}$, where

$$
h_{i,t}=\frac{\sum_{j\in H\setminus\{i\}}w_jr_{j,t}}{\sum_{j\in H\setminus\{i\}}w_j},
\qquad a_{i,t}=\sum_{k=0}^{2}\hat\gamma_{i,k}h_{i,t-10k}.
$$

Restrict both sums for $h$ to peers with a valid return. Estimate the slopes using $r_{i,t+10}$ only as the response in the historical fit. The live inputs end at $t$. The one-lag comparison keeps $k=0$ and refits both slopes. A useful lag need not imply that large stocks cause later moves.

<!-- index 20 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123416 | +0.000671 | [+0.000300, +0.001051] | 3/4 | +0.000939 |
| C | 6.124133 | -0.000046 | [-0.000320, +0.000209] | 2/4 | +0.000249 |
| N+C | 6.123468 | +0.000619 | [+0.000261, +0.001001] | 3/4 | +0.000880 |

<!-- index 20 end -->

**Retest the short numerical lag as a separate correction.** One completed heavy-group increment saved 0.000987 bps, beating the three-increment correction in every window. Both lost to wide in the last window. With three increments, index weighting beat equal weighting by just 0.000006 bps [−0.000067, +0.000078]. The numerical own-return control lost all four windows. The evidence favors testing peer timing. It gives little reason to insist on exact constituent weights for this signal.

**Follow-up inside CatBoost.** Add only the three primary numerical inputs to the 101-feature model. Use the same 2,400 trees, training rows and four date windows. All entries are in bps. The centered comparison applies full index centering to both sides. This is a selected follow-up on the same dates. Its intervals do not account for selection.

<!-- lead refit start -->

| Refit | MAE | Gain | Paired 95% interval | 330-359 | 360-389 | 390-419 | 420-449 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 6.124227 | -0.000140 | [-0.000577, +0.000370] | +0.000245 | +0.000248 | -0.000434 | -0.000617 |
| Centered | 6.122519 | -0.000329 | [-0.000720, +0.000082] | -0.000166 | -0.000157 | -0.000099 | -0.000895 |

<!-- lead refit end -->

The direct refit increased pooled error by 0.000140 bps. With full centering it lost all four windows. Keep these inputs out of the default CatBoost feature set. The separate correction can use a peer forecast to adjust the existing errors, whereas a joint refit also changes the trees learned from the original inputs. This comparison cannot identify why the two approaches diverge.

[Centered refit results](assets/synthetic-index/catalog/centered-refits.csv) · [Uncentered results under `lead_N`](assets/synthetic-index/catalog/scores.csv)

<details>
<summary>View 20 ablations across all four windows</summary>

![MAE gain for Lead-lag and propagation by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/20.png)

[Interactive plot](assets/synthetic-index/catalog/20.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 21. Market beta and factor residuals

Estimate a stock’s sensitivity from training 10-second returns and separately from normalized imbalance. Shrink each slope halfway toward one. Pass the return slope, beta-adjusted 60-second momentum and pressure residual. Categorize the slope at 0.8/1.2 and pair residual signs. Compare unit, unshrunk and self-excluded loadings.

<!-- index 21 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124426 | -0.000339 | [-0.000810, +0.000131] | 2/4 | +0.000035 |
| C | 6.124580 | -0.000493 | [-0.000877, -0.000115] | 2/4 | -0.000055 |
| N+C | 6.124388 | -0.000301 | [-0.000725, +0.000124] | 2/4 | +0.000149 |

<!-- index 21 end -->

**Use unit exposure as the comparator.** Unshrunk, half-shrunk and self-excluded variants all increased pooled error. The lighter unit-loading recipe also lost. Avoid maintaining fitted slopes for this correction.

<details>
<summary>View 21 ablations across all four windows</summary>

![MAE gain for Market beta and factor residuals by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/21.png)

[Interactive plot](assets/synthetic-index/catalog/21.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 22. Peer networks and latent factors

Standardize 10-second returns on training history and replace missing standardized values with zero. Cluster stocks on their first eight training eigenvector coordinates. Use the peer mean, rank, SD, first factor score and residual after three components. Test 4/8/12 clusters and 1/3/6 components. Categories include cluster, direction agreement, group dispersion and residual sign.

<!-- index 22 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123878 | +0.000209 | [-0.000097, +0.000526] | 3/4 | +0.000255 |
| C | 6.123960 | +0.000127 | [-0.000170, +0.000425] | 3/4 | +0.000360 |
| N+C | 6.123801 | +0.000286 | [-0.000039, +0.000607] | 3/4 | +0.000428 |

<!-- index 22 end -->

**Keep as a secondary experiment.** Numerical and categorical inputs each helped in three windows. The joint pointwise interval still includes zero. Increasing the factor count from one to six barely changed the numerical result. Try a simple peer average before maintaining a factor model.

<details>
<summary>View 22 ablations across all four windows</summary>

![MAE gain for Peer networks and latent factors by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/22.png)

[Interactive plot](assets/synthetic-index/catalog/22.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 23. Conditional benchmark weights

Fit separate return weights before and after second 300. Require at least 300 complete baskets, full rank and nonnegative coefficients, then normalize to unit mass. Refresh every ten training days using only preceding dates in the fold and freeze at validation. Pass the change in weight and shifts in trailing 60-second return and book pressure. Bucket the return shift at ±0.001 bps and weight shift at ±0.00001. Compare a pooled fit and 50% shrinkage toward the fixed vector.

<!-- index 23 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.124200 | -0.000113 | [-0.000547, +0.000311] | 1/4 | +0.000009 |
| C | 6.124105 | -0.000018 | [-0.000506, +0.000436] | 1/4 | +0.000033 |
| N+C | 6.124197 | -0.000110 | [-0.000544, +0.000318] | 1/4 | +0.000004 |

<!-- index 23 end -->

**Keep the fixed map.** Phase-specific fits raised later benchmark MAE from 0.000340 to 0.000393 bps. A halfway blend scored 0.000355. Scaling the tilt by half preserved the numerical tree result, as expected for a split-preserving rescaling. The alternative categorical thresholds did not recover the loss. Early folds also have little identified training history.

<details>
<summary>View 23 ablations across all four windows</summary>

![MAE gain for Conditional benchmark weights by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/23.png)

[Interactive plot](assets/synthetic-index/catalog/23.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 24. Nonlinear interactions and regimes

Fit 3/5/8 training clusters to standardized snapshots of 10-second upward breadth, spread, return dispersion, pressure and queue dispersion. Replace missing standardized values with zero. Add soft memberships proportional to $\exp(-d^2/2)$ to the three interaction products. Compare separate inputs and products alone. Categories use heavy × side × spread, hard cluster and the last transition.

<!-- index 24 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123937 | +0.000150 | [-0.000229, +0.000537] | 2/4 | +0.000208 |
| C | 6.124777 | -0.000690 | [-0.001064, -0.000333] | 0/4 | -0.000214 |
| N+C | 6.124059 | +0.000028 | [-0.000350, +0.000394] | 2/4 | +0.000277 |

<!-- index 24 end -->

**Avoid hard regime IDs.** The 3-, 5- and 8-cluster categorical corrections lost every window. The five-cluster numerical variant improved two windows. With centering, the individual numerical inputs outperformed that variant. Keep the ingredients available to the tree.

<details>
<summary>View 24 ablations across all four windows</summary>

![MAE gain for Nonlinear interactions and regimes by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/24.png)

[Interactive plot](assets/synthetic-index/catalog/24.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

### 25. Target-aligned auxiliary predictions

Build matched 900-tree CatBoost forecasts of raw and relative returns on the same visible endpoints. For raw forecasts subtract all, half or none of the predicted market move. Feed the forecast, its components and disagreement with the direct model to the correction. Categories encode direction, rank tails and sign disagreement. Each training forecast comes from an earlier model. For the isolated experiment use the original wide forecast after second 480.

<!-- index 25 start -->

| Inputs | MAE (bps) | Gain (bps) | Paired 95% interval | Wins | Centered gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| N | 6.123842 | +0.000245 | [-0.000010, +0.000509] | 2/4 | +0.000650 |
| C | 6.124316 | -0.000229 | [-0.000439, -0.000006] | 2/4 | +0.000154 |
| N+C | 6.123845 | +0.000242 | [-0.000015, +0.000519] | 2/4 | +0.000663 |

<!-- index 25 end -->

**Keep direct prediction.** As a replacement, full decomposition cost 0.032434 bps against wide, compared with 0.016519 for the matched 900-tree direct model. Removing the market move helped relative to unadjusted raw forecasts, which cost 0.047573. As an extra input, the numerical correction was much closer to break-even. Equal-weight forecasts gave virtually the same benefit. The additional model cost needs stronger evidence.

**Replacement experiment.** The table above tests the predictions as features. Here we use them as the forecast itself. Compare the two 900-tree models on the same 1,175,950 labeled rows through second 480. The full-period column adds 143,994 rows with identical wide-model fallback.

| Forecast | Gain vs wide through 480 (bps) | Full-period MAE (bps) |
| --- | ---: | ---: |
| Direct relative return | −0.018542 | 6.140606 |
| Raw return minus index forecast | −0.036406 | 6.156521 |
| Raw return minus equal average | −0.036582 | 6.156678 |
| Raw return minus half the index forecast | −0.040718 | 6.160363 |
| Raw return alone | −0.053398 | 6.171660 |

The cleanest comparison is between the first two rows. Full decomposition increased full-period MAE by 0.015915 bps [0.014588, 0.017238] relative to the matched direct model. Both auxiliary fits have fewer trees and less training support than wide.

<details>
<summary>View 25 ablations across all four windows</summary>

![MAE gain for Target-aligned auxiliary predictions by recipe, input type, date window and output adjustment.](assets/synthetic-index/catalog/25.png)

[Interactive plot](assets/synthetic-index/catalog/25.html) · [All scores](assets/synthetic-index/catalog/scores.csv) · [How to read the plot](#reading-the-evidence)

</details>

## E. Research protocol

**What the results measure.** Each family gets a small model that predicts the wide model's remaining error. A separate experiment retrains CatBoost with all primary inputs. The first experiment asks whether the new information can correct an existing forecast. The second allows the model to learn interactions with all 101 old features. Neither experiment identifies an individual column's effect inside the combined model.

### The four forward windows

| Train the correction on dates | Score dates | CatBoost training rows per fit | Scored rows |
| --- | --- | ---: | ---: |
| 210–329 | 330–359 | 250,000 | 330,000 |
| 240–359 | 360–389 | 250,000 | 329,945 |
| 270–389 | 390–419 | 250,000 | 330,000 |
| 300–419 | 420–449 | 250,000 | 329,999 |

1. **Freeze the control.** Use the 101-feature wide CatBoost, MAE loss, depth 7, 2,400 trees, seed 2026 and stock–phase training weight exponent 0.25. Score unweighted absolute error in original bps. Reuse all four control forecast files. To obtain honest earlier errors, also predict dates 210–329 in successive 30-day blocks. Every direct forecast is trained on its own preceding 120 dates. The earliest base fit therefore uses dates 90–209.
2. **Keep the time boundary.** Build synchronized, 10-second stock grids before row sampling. All 200 rows of every validation batch participate, including 56 unlabeled rows across the four windows. Exclude missing labels only at scoring. Obtain the fixed rounded weight map anew from each outer training interval. Historical thresholds, stock profiles, factor fits and unsupervised groups use that interval only. Learned alternative weights in 23 and supervised model predictions in 25 have additional chronological splits. No future WAP enters an input.
3. **Fit the correction.** On the original 250,000 sampled training rows fit $e_i=y_i-\hat y_i^{\rm wide}$ with a 12-tree LightGBM MAE model, depth 3, at most 7 leaves, minimum 2,000 rows per leaf, 63 histogram bins, learning rate 0.05 and the same sample weights. Start at zero. Each model sees just one recipe. Its numerical version uses continuous columns, its categorical version uses native nominal codes. The primary recipe also gets a combined refit. For 25 train only on rows through second 480 and use zero correction afterward.
4. **Use paired controls.** The main comparison adds the fitted correction to the frozen forecast. Half step multiplies the correction by 0.5. Centered compares both forecasts after subtracting their respective full index-weighted batch means. Equal weights replaces the aggregation weights wherever the recipe uses a market statistic. Constituent groups, static weights and membership flags remain fixed where they define the hypothesis. For 01 use the weight-only and depth-only controls. A win against wide can come from the underlying signal even if weighting has no advantage.
5. **Refit jointly.** Append all 25 primary families to the wide inputs, using N, C or N+C in separate CatBoost runs with the original capacity and samples. Missing numerical inputs stay missing. Missing categories have code zero. For 25 the unavailable final-six auxiliary values remain missing in these joint refits. Compare only predictions scored on the same rows with the same output adjustment.

### Reading the evidence

$$
G=\frac{1}{n}\sum_i\left(\lvert y_i-p_i\rvert-\lvert y_i-p_i^{\rm candidate}\rvert\right).
$$

Positive $G$ means lower MAE. A gain of +1.00 **on a heatmap** is +0.001 bps in a table. Colors rescale within each family. Read the numbers when comparing families. The first four columns are dates, followed by pooled gain, half step and centered gain. The overview uses one common scale.

- **Uncertainty.** Resample paired error differences in circular five-day blocks within each 30-day window, 1,999 draws. Use the same draw for every model. Tables show pointwise percentile intervals. The overview also gives approximate simultaneous 95% bands for the 50 primary N and C comparisons, using the 95th percentile of the largest absolute centered bootstrap deviation divided by each comparison's bootstrap SD. N+C, recipe variants, segments and refits remain exploratory. Intervals condition on the fitted models and omit seed variation and adaptive research choices.
- **Support.** Numerical coverage and nominal frequencies count all visible rows. Category medians and errors use labeled rows. Training quantiles for categories use finite values on the full training grid, with one observation per timestamp for market-only series. Ties at the lower cut stay low and ties at the upper cut stay in the middle. Unless specified, codes distinguish missing from observed values, sign uses negative / zero / positive, and bands use training P20/P80. Pair codes preserve both components when observed. Cutoffs in the numerical support file summarize sampled values and are descriptive.
- **Risk.** Check the ten heaviest names, all others, before/from second 300, through/after 480 and the tail above training P95 of absolute target. These slices overlap. The target tail is for evaluation only. Timing in the score file covers the correction model's prediction call per equivalent 200 rows, excluding data preparation and joins. It does not measure end-to-end inference latency.
- **Decision rule.** Prefer a stable gain with useful magnitude, evidence against the closest control and acceptable segment costs. When a simpler equal-weight version performs similarly, keep that comparator. A negative correction result rules against this implementation at this capacity. Other learning architectures or interactions could still benefit. All windows have been used repeatedly for development. Confirm on untouched dates before deployment.

### Results and reproduction

[Scores and segment gains](assets/synthetic-index/catalog/scores.csv) · [Matched contrasts](assets/synthetic-index/catalog/contrasts.csv) · [Windows and cutoffs](assets/synthetic-index/catalog/windows.csv) · [Input lists](assets/synthetic-index/catalog/designs.csv) · [Numerical support](assets/synthetic-index/catalog/numerical.csv) · [Category counts and conditional targets](assets/synthetic-index/catalog/categories.csv) · [Missing-stock stress](assets/synthetic-index/catalog/stress.csv) · [Weight drift](assets/synthetic-index/catalog/proxy.csv)

For example, `20_main_N` is the primary numerical correction for 20, `20_one_C` is its one-lag categorical alternative, `joint_NC` is the full combined CatBoost refit and `aux_main` is the return-decomposition forecast itself. The matched file subtracts the named model's MAE from the reference MAE. The column `centered_gain` always uses centered wide as its comparator.

Run the [main study](Synthetic-Index-Weights.md#reproduce-the-study) through `analysis.synthetic_index` first. Then run these commands from the repository root. Keep the same device for the baseline and historical forecasts. GPU fits may vary slightly across runs.

```powershell
uv run --locked --group eda --group catboost python -m analysis.index_history --device GPU
uv run --locked --group eda --group catboost python -m analysis.index_families
uv run --locked --group eda --group catboost python -m analysis.index_learned
uv run --locked --group eda --group catboost python -m analysis.index_screen
uv run --locked --group eda --group catboost python -m analysis.index_refits --device GPU
uv run --locked --group eda --group catboost python -m analysis.index_support
uv run --locked --group eda --group catboost python -m analysis.index_metrics
uv run --locked --group eda --group catboost python -m analysis.index_catalog_plots
uv run --locked --group eda --group catboost python -m analysis.index_catalog_tables
```

[Grid and weighted operators](../../analysis/index_grid.py) · [Families 01–19](../../analysis/index_families.py) · [Families 20–25](../../analysis/index_learned.py) · [Forecast history](../../analysis/index_history.py) · [Corrections](../../analysis/index_screen.py) · [Joint refits](../../analysis/index_refits.py) · [Statistical comparisons](../../analysis/index_metrics.py)

The local folder `artifacts/synthetic-index/catalog/` contains the historical predictions, sampled feature blocks, per-day loss sums and joint forecasts. The metrics and plot commands use those files. After rerunning, refresh the tables and review the recommendations against the new numbers. The published files contain aggregate results only.
