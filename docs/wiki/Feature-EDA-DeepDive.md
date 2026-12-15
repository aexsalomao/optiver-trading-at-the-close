# Feature EDA (X) - Deep Dive

[← Feature EDA (X) - Overview](Feature-EDA.md) · [Prediction target](Prediction-Target.md) · [Validation and baselines](Validation-and-Baselines.md) · [Transforms](#transform-explorations) · [Ablations](#how-to-read-the-ablations) · [Joint model discoveries](#joint-model-discoveries) · [Second-pass ablations](#how-to-read-the-second-pass-ablations) · [Interactions](#column-and-feature-interactions) · [Categorical features](#categorical-feature-discovery-construction-and-evaluation)

In the one-input screen of **5,237,892 labeled Optiver snapshots**, bid and ask sizes gave the largest consistent gains when predicting the next 60-second return relative to the synthetic index. Each improved all four forward windows, by **0.0136 and 0.0148 bps** overall against **6.2468 bps** MAE for auction time alone. Once the model had all current inputs, the most useful second-pass blocks described how auction imbalance size and side had changed.

- **Direction and move size tell different stories.** Bid and ask sizes had opposite signed relationships. Matched size, stock identity, and auction time separated quieter from larger moves, but their signed median lookups did not improve the pooled comparison.
- **Second 300 changes the inputs.** Near and far prices are unavailable before the release and only helped late in this comparison. The signed relationship of earlier-available price levels also changes by phase. Reference price, for example, went from rank correlation **+0.012** before second 300 to **−0.031** afterward.
- **Extreme far-price gaps often persist.** Of **6,139** paired observations with a far-to-WAP gap greater than 1,000 bps, **87%** had another extreme gap in at least one adjacent 10-second snapshot of the same stock-day. Their mean absolute target was **8.78 bps**, compared with **5.70 bps** for other paired rows. Even in this tail, the input gaps were far larger than typical target moves.

## Feature index

Rank correlations are Spearman's rho on finite pairs. In the forward column, positive values reduce MAE and the count shows how many of four windows improved.

| Input | Rank ρ with target | Main finding | Forward gain (bps) |
| --- | ---: | --- | ---: |
| [stock_id](#stock_id) | — | Across 200 stocks, mean absolute target ranged from 3.48 to 13.31 bps. A stock-by-second signed median worsened MAE in every window. | −0.0419 (0/4) |
| [seconds_in_bucket](#seconds_in_bucket) | — | Mean absolute target peaked at 9.49 bps at second 270 and reached 4.95 bps at second 490. | −0.0008* (1/4) |
| [imbalance_size](#imbalance_size) | −0.002 | Unsigned size adds little direction on its own. The smallest and largest nonzero quintiles had 5.31% and 4.06% of moves above 20 bps. | −0.0015 (0/4) |
| [imbalance_buy_sell_flag](#imbalance_buy_sell_flag) | — | Median target was −0.18 bps for sell, −0.05 for none, and +0.06 for buy. The lift was larger late. | +0.0057 (4/4) |
| [reference_price](#reference_price) | −0.009 | The two outer quintiles had larger moves than the middle. This had the largest gain among the raw price levels. | +0.0081 (4/4) |
| [matched_size](#matched_size) | −0.003 | Mean absolute target fell from 8.34 to 5.39 bps between the lowest and highest quintiles. Rank ρ with move size was −0.140. | −0.0015 (0/4) |
| [far_price](#far_price) | −0.005 | From second 300 onward, mean absolute target was 9.07 bps when far price was missing and 5.71 when present. Late-only gain was +0.0063 bps. | +0.0029 (4/4) |
| [near_price](#near_price) | −0.005 | Mean absolute target was 4.96 bps in the middle quintile versus 6.28 and 6.78 in the outer quintiles. Late-only gain was +0.0059 bps. | +0.0027 (4/4) |
| [bid_price](#bid_price) | −0.014 | Median target went from +0.09 to −0.21 bps between the lowest and highest quintiles. The negative rank association was concentrated late. | +0.0051 (4/4) |
| [bid_size](#bid_size) | −0.068 | Median target went from +1.01 to −0.36 bps between the lowest and highest quintiles. | +0.0136 (4/4) |
| [ask_price](#ask_price) | −0.014 | Like the bid, the signed rank association was more negative late. Highest-quintile median was −0.20 bps; 6.90% of moves exceeded 20 bps in magnitude. | +0.0054 (4/4) |
| [ask_size](#ask_size) | +0.067 | Median target went from −1.14 to +0.24 bps between the lowest and highest quintiles. | +0.0148 (4/4) |
| [wap](#wap) | −0.029 | Median target went from +0.22 to −0.34 bps between the outer quintiles. Current WAP is also the starting price in the target formula. | +0.0046 (4/4) |

## Forward comparison

![One-input Optiver MAE gains across four later date windows. Bid and ask sizes improve in each; stock identity worsens in each.](assets/features/deep-dive-forward.png)

[Interactive chart](assets/features/deep-dive-forward.html). Each comparison used 120 earlier trading days to fit a median for auction second and the input's category or quintile, then scored the next 30 days. Missing inputs had a separate bucket; groups with fewer than 50 training rows fell back to the time median. All models used the same **1,319,944** finite evaluation labels. *Auction time compares with the global training median; other gains are measured against auction time.*

These are one-input development results from full-day splits with overlapping training windows. They do not show what a feature adds to a model that already has the other inputs.

## Transform explorations

**At the original settings**, book pressure improved MAE by **0.0394 bps** over auction time alone, and the reference-to-WAP gap by **0.0354 bps**. Shrinking the stock-by-second median improved the raw stock lookup but still lost to auction time. The ablations below compare alternative settings on the same rows.

[Interactive transform plot gallery](assets/features/transforms/index.html)

### How to read the plots

The **left panel** uses date IDs **420–449**. It shows median signed target by each input's own training-defined quintiles or categories. These are separate partitions of the same labeled cohort. Q1 is the lowest quintile; zeros are separate where marked. Missing buckets are omitted from the curves and included in scoring. The stock panel shows how much the predictor moves away from the clock median; the time panel shows observed and predicted medians by second. The **right panel** shows paired MAE reductions against the relevant raw input over four forward windows. Positive bars favor the transform. Compare their numeric scales before comparing bar heights across plots.

Both sides use the [same forward protocol](#forward-comparison) and evaluation rows. The time candidates replace the exact-second lookup. Other candidates refine it. Cuts, median-based size references and shrinkage inputs use training data only. Transforms with extra fields or earlier snapshots test a different information set from the raw single column. These are paired development comparisons on the Optiver archive, without evidence of incremental lift in the full model. Price-gap calculations use relative bps; input meanings follow the [Optiver data dictionary](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data) and [Nasdaq Closing Cross definitions](https://www.nasdaqtrader.com/content/ProductsServices/Trading/Crosses/ccfactsheet.pdf#page=2).

### How to read the ablations

Each sweep changes one setting at a time. All cells use the [same four forward windows](#forward-comparison), training-only cuts and the same labeled evaluation rows. For a configuration $c$ and its original setting $c_0$, positive values favor $c$:

$$
\Delta(c)=\frac{1}{N}\sum_{j=1}^{N}
\left(\lvert y_j-\widehat y_{j,c_0}\rvert-\lvert y_j-\widehat y_{j,c}\rvert\right).
$$

The clock column instead uses the exact-second training median as its reference. A window counts as ahead if its unrounded gain exceeds 0.00005 bps, half the display precision. For fixed price gaps, $K$ is the lookup's resolution, not a parameter of the price formula. These are 65 development configurations, including the original settings, examined on the same archive. Small differences and the best values in the grid need fresh confirmation.

**What changed.** The reference-to-WAP gap gained from finer bins in all four windows. Regularizing the book-pressure denominator consistently hurt, and 30 seconds remained the best WAP lag on both the full and common clock samples.

### Joint model discoveries

**Imbalance history led.** The best single transform was the **10-second change in signed auction imbalance share**, gaining **0.0077 bps** in the follow-up and improving all four windows. The original 27-transform set, which used a 30-second imbalance revision, lowered MAE from **6.1448 to 6.1313 bps**, a **0.0135 bps** gain (about **0.22%**) across four improved windows. A paired 95% interval from resampling circular five-day blocks within each evaluation window was **[0.0122, 0.0149] bps**. It describes these fitted forecasts and reflects day-level dependence. It omits refit uncertainty and adjustment for screening multiple candidates on the same development dates.

**History-matched check.** Giving the benchmark the direct lagged inputs, the training stock profiles and the current batch's median 30-second return reduced MAE to **6.1358 bps**. Adding the engineered formulas on top reduced it to **6.1306 bps**, another **0.0051 bps** in all four windows ([0.0041, 0.0062] by the same block procedure). The formulas helped this fixed-capacity model process a matched information set. The largest formula gain came before second 300 (**0.0080 bps** versus **0.0018 bps** afterward).

Each new block was added separately to a single benchmark containing all 13 inputs, spread, the first-pass auction and WAP gaps, stock-relative sizes, and the trailing 30-second WAP return. A 64-tree LightGBM MAE model used 250,000 sampled labeled rows from each preceding 120-day window and scored every finite label on the next 30 days (**1,319,944** across all four windows). Model settings and transform parameters were fixed across windows. Historical size references and stock profiles used only the training period. All lags match the exact earlier second within the same stock and day, including prior snapshots without labels. Missing inputs and histories stay missing.

The heatmap shows paired MAE gains in bps. Positive values improve the benchmark, and window counts use unrounded gains. The two clock columns pool rows before and from second 300. The column notes also show what happens when candidate features enter individually. Shared inputs and interactions can make gains overlap. In the formulas, $\Delta_\ell$ is the current value minus its value $\ell$ seconds earlier.

![Paired forward MAE gains in basis points for each new Optiver transform block by date window and auction phase.](assets/features/transforms/joint-gains.png)

[Interactive joint comparison](assets/features/transforms/joint-gains.html).

### How to read the second-pass ablations

Each candidate is added individually to the same joint benchmark, changing one setting at a time. The study preserves the four test windows, the 120 preceding training days, the same 250,000 labeled training rows sampled per window, and the fixed 64-tree model. Release at $t=300$ and the 60-second forecast horizon are dataset definitions. All profile statistics use prior training dates.

Each table lists settings and paired MAE gains $\Delta=\mathrm{MAE}_{\rm original}-\mathrm{MAE}_{\rm candidate}$ in bps, in matching order. **Bold** marks the original setting used for comparison. The plot also shows $\Delta$ on common support, the subset of test rows where every setting in that sweep has a finite value. For example, far-price revisions at the longest lag only appear late in the auction, and same-price growth requires quotes to agree at every tested endpoint. The models use the same training rows for both comparisons. Whiskers show paired 95% five-day block intervals for the full-row comparison. These intervals are conditional on the fitted models and the development dates. The interactive plots include availability and absolute gain against the joint benchmark.

**What changed.** Across 40 sweeps and 131 distinct configurations, shortening signed-share revision and sign memory to **10 seconds** gave the clearest improvements over the original settings. Both gains survived the common-support check. The quote and queue sweeps offered smaller, more conditional improvements.

### stock_id

**Shrink the stock-by-second median toward the clock median.** Stock ID encodes persistent differences in liquidity and volatility, but an ID has no numeric order. Weight the stock-specific adjustment by `n / (n + 200)`, where `n` is the number of training observations in that stock-second. The left panel shows the magnitude of the resulting forecast adjustment.

**Result:** +0.0373 bps vs. raw (4/4 windows); −0.0046 bps vs. time only. Shrinkage removed most of the raw lookup's penalty. It did not make the stock-specific signed forecast worth retaining under this protocol.

![Shrinking stock-specific adjustments reduces their magnitude and beats the unpooled lookup in each window.](assets/features/transforms/stock_id.png)

**Ablation — pooling strength.** With training count $n_{i,t}$, stock-second median $m_{i,t}$ and clock median $m_t$, vary the prior count $\lambda$:

$$
\widehat y_{i,t}(\lambda)=m_t+\frac{n_{i,t}}{n_{i,t}+\lambda}(m_{i,t}-m_t).
$$

Cells below the support threshold use $m_t$ throughout. Zero is the unpooled lookup; $\lambda=\infty$ uses the clock alone.

| Prior rows λ | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 0 | −0.0373 | −0.0419 | 0/4 |
| 50 | −0.0151 | −0.0197 | 0/4 |
| 200 (original) | 0.0000 | −0.0046 | 0/4 |
| 500 | +0.0039 | −0.0007 | 4/4 |
| 1,000 | +0.0046 | 0.0000 | 4/4 |
| $\infty$ | +0.0046 | 0.0000 | 4/4 |

Going from 200 to 1,000 prior rows improved all four windows against the original. Its unrounded clock-relative gain was only **0.000015 bps**. The sweep supports stronger pooling, with little evidence for a useful stock-specific adjustment.

**Joint test — stock liquidity and noise profiles.** Estimate each stock's usual $\operatorname{median}(|r_{10}|)$ and $\operatorname{median}(\log(1+B+A))$ in each auction phase using prior training dates. Here $B,A$ are displayed bid and ask notional and $r_{10}$ is the trailing 10-second log WAP move in bps. With fewer than 50 finite training observations for a profile, use the pooled phase median. This gives the model a liquidity and volatility scale shared across economically similar names, while avoiding a target mean fitted by stock.

**Forward gain:** +0.0010 bps (3/4 windows). Individually, typical depth gained **+0.0012 bps** in 4/4 and typical WAP noise **+0.0014 bps** in 3/4. The profiles weakly improved the signed forecast as model context, with little reason to keep both based on this comparison.

**Second-pass ablation — historical stock profiles.** Vary the prior trading-day lookback, the minimum count before falling back to the pooled clock profile, and the clock grouping. The two-phase grouping splits at second 300. The noise profile also varies the lag in $\operatorname{median}(|r_\ell|)$.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| WAP noise lookback (days) | 30 / 60 / **120** | −0.0006 / −0.0010 / 0.0000 | 1,319,944 |
| WAP noise minimum rows | **50** / 250 / 1000 | 0.0000 / −0.0003 / −0.0017 | 1,319,944 |
| WAP noise clock grouping | 2 phases / **4 phases** / Exact second | +0.0001 / 0.0000 / −0.0020 | 1,295,946 |
| Displayed depth lookback (days) | 30 / 60 / **120** | −0.0019 / −0.0011 / 0.0000 | 1,319,944 |
| Displayed depth minimum rows | **50** / 250 / 1000 | 0.0000 / −0.0001 / −0.0019 | 1,319,944 |
| Displayed depth clock grouping | 2 phases / **4 phases** / Exact second | −0.0010 / 0.0000 / −0.0009 | 1,319,944 |
| WAP noise lag (s) | **10** / 30 / 60 | 0.0000 / −0.0015 / −0.0023 | 1,319,944 |

The **120-day** lookback and **50-row** fallback threshold led for both profiles. The noise profile also favored measuring 10-second WAP moves. Two-phase and four-phase noise estimates were effectively tied, while exact-second noise lost **0.0020 bps**.

![stock_id ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/stock_id.png)

[Interactive stock_id ablation plot](assets/features/second-pass-ablations/stock_id.html).

### seconds_in_bucket

**Pool the clock.** Compare minute buckets and four auction phases with the exact second. The phase boundaries are 240 (the 60-second horizon first reaches the indicative-price release), 300 (release), and 480 (the final two minutes of the session). Pooling uses more observations per median while retaining these changes in auction context.

**Result:** Minute pooling +0.0005 bps vs. raw (3/4 windows); phase pooling +0.0007 bps vs. raw (3/4 windows). Both were nearly tied with the global median and improved three windows. The clock is more valuable for conditioning the other comparisons than for shifting a signed forecast by itself.

![Exact-second and minute medians against the observed target curve, with gains by forward window for minute and phase pooling.](assets/features/transforms/seconds_in_bucket.png)

**Ablation — clock granularity.** A width-$w$ clock uses $b_w(t)=\lfloor t/w\rfloor$. The phase lookup uses $b_{\mathcal C}(t)=\sum_{c\in\mathcal C}\mathbf{1}\{t\ge c\}$, with the release boundary fixed at 300. Each family is compared with its own original setting.

| Clock family | Width or boundaries (seconds) | Δ vs original (bps) | Gain vs exact second (bps) | Windows ahead |
| --- | --- | ---: | ---: | ---: |
| Width | 10 | −0.0005 | 0.0000 | 0/4 |
| Width | 30 | −0.0004 | +0.0001 | 1/4 |
| Width | 60 (original) | 0.0000 | +0.0005 | 0/4 |
| Width | 120 | +0.0001 | +0.0006 | 1/4 |
| Phase | 300 | +0.0002 | +0.0009 | 3/4 |
| Phase | 240, 300 | 0.0000 | +0.0007 | 2/4 |
| Phase | 240, 300, 420 | +0.0001 | +0.0007 | 3/4 |
| Phase | 240, 300, 480 (original) | 0.0000 | +0.0007 | 0/4 |
| Phase | 240, 300, 540 | 0.0000 | +0.0007 | 1/4 |

Splitting only at second 300 beat the exact second by **0.0009 bps** overall. That is just **0.0001 bps** better than the global median, rounded. Finer phase boundaries did not establish a useful signed forecast.

**Joint test — release overlap and time to cross.** For $t<300$, let $u_t=\max(0,(t+60-300)/60)$, the fraction of the forecast interval after the indicative-price release. Set $u_t=0$ at and after release, then test $u_t$ times current book pressure. Also test signed auction share divided by $\sqrt{(600-t)/60}$, a fixed stress scaling as the cross approaches. The first term localizes forecasts that straddle the release. The second tests whether the same imbalance matters more with less time to offset it.

**Forward gain:** −0.0003 bps (2/4). The release interaction and urgency scale each lost **0.0004 bps** individually. Exact time and phase already let the model learn clock interactions from the inputs.

**Second-pass ablation — clock weighting.** Test $u_t^p$ on forecasts that straddle the release, with $p=0$ giving a binary crossing flag. Sweep urgency as $S_t((600-t)/60)^{-\gamma}$. At $\gamma=0$ the input reduces to signed share, already present in the benchmark.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Release weight exponent | 0 / 0.5 / **1** / 2 | −0.0003 / −0.0005 / 0.0000 / −0.0005 | 1,319,944 |
| Urgency exponent | 0 (benchmark) / 0.25 / **0.5** / 1 | +0.0004 / +0.0005 / 0.0000 / +0.0004 | 1,319,890 |

The original linear release weight led the release sweep. A shallower urgency exponent recovered **0.0005 bps** versus the square root, leaving about **0.0001 bps** of gain against the existing benchmark.

![seconds_in_bucket ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/seconds_in_bucket.png)

[Interactive seconds_in_bucket ablation plot](assets/features/second-pass-ablations/seconds_in_bucket.html).

### imbalance_size

**Scale unmatched interest by auction activity, then add its side.** Divide imbalance notional by imbalance plus matched notional, when the denominator is positive. Compare the unsigned share with that same share multiplied by the buy/sell flag. This asks whether an imbalance is large relative to the auction and whether it is on the bid or offer side.

**Result:** Unsigned share +0.0003 bps vs. raw (2/4 windows); signed share +0.0107 bps vs. raw (4/4 windows) and +0.0092 bps vs. time only. The comparison favors adding the side. The signed bucket curve is not monotone in the last window.

![The signed auction share separates target buckets differently and improves on raw size more than the unsigned share.](assets/features/transforms/imbalance_size.png)

**Ablation — notional floor.** For unmatched notional $I$, matched notional $M$ and side $s\in\{-1,0,1\}$, add a USD floor $\tau$ while leaving rows with $I+M=0$ missing:

$$
u_\tau=\frac{I}{I+M+\tau},
\qquad
v_\tau=s\,u_\tau .
$$

| Variant | Floor τ (USD) | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | --- | ---: | ---: | ---: |
| Unsigned | 0 (original) | 0.0000 | −0.0012 | 0/4 |
| Unsigned | 100,000 | 0.0000 | −0.0012 | 2/4 |
| Unsigned | 1,000,000 | +0.0002 | −0.0010 | 4/4 |
| Unsigned | 10,000,000 | +0.0004 | −0.0008 | 3/4 |
| Signed | 0 (original) | 0.0000 | +0.0092 | 0/4 |
| Signed | 100,000 | 0.0000 | +0.0091 | 1/4 |
| Signed | 1,000,000 | +0.0001 | +0.0093 | 1/4 |
| Signed | 10,000,000 | −0.0007 | +0.0085 | 1/4 |

No unsigned setting beat the clock. A USD 1 million floor improved the signed score by **0.0001 bps** pooled and won only one window. The direction flag mattered much more than the floor.

**Joint test — contra-depth stress and imbalance revision.** With $I$ unmatched notional and $s$ its side, test $s\log(1+I/(D_{\rm opp}+1000))$, taking displayed ask depth for buys and bid depth otherwise. Also test the 30-second change in signed auction share. Together they measure whether unmatched interest is large relative to visible opposite-side liquidity and whether it is building or unwinding. The closing cross can draw on interest beyond the best displayed quotes.

**Forward gain:** +0.0046 bps (4/4), the largest single-block gain. The 30-second revision alone gained **+0.0048 bps**. Contra-depth stress alone was flat at the 1,000 floor (**−0.0001 bps**), lost **0.0006 bps** at 250, and was effectively flat at 5,000.

**Second-pass ablation — denominator and revision lag.** Change the contra-depth floor $\lambda$ in $s\log(1+I/(D_{\rm opp}+\lambda))$ and the lag $\ell$ in $\Delta_\ell S_t$ separately. The original revision used 30 seconds. The earlier 10-second check gained **+0.0077 bps** against the benchmark overall and **+0.0060 bps** from second 300.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Contra depth floor | 0 / 250 / **1000** / 5000 / 25000 | 0.0000 / −0.0005 / 0.0000 / +0.0001 / −0.0006 | 1,319,890 |
| Signed share revision lag (s) | 10 / 20 / **30** / 60 / 120 | +0.0029 / +0.0005 / 0.0000 / −0.0009 / +0.0009 | 1,031,914 |

The **10-second revision** improved on 30 seconds by **0.0029 bps** in all four windows and by the same amount on common support. The 120-second revision gained **0.0021 bps** on common support, while 10 seconds still led. None of the depth floors produced comparable gains.

![imbalance_size ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/imbalance_size.png)

[Interactive imbalance_size ablation plot](assets/features/second-pass-ablations/imbalance_size.html).

### imbalance_buy_sell_flag

**Let the side carry a strength.** Compare the three-state flag with `flag × log1p(imbalance_size)`. This preserves zero and separates a small directional imbalance from a large one, while compressing the size tail.

**Result:** +0.0014 bps vs. raw (3/4 windows); the latest window worsened and the pooled gain after second 300 was essentially zero versus the flag. The side itself did most of the work in this lookup.

![Sell, flat and buy categories versus signed log-notional buckets, with a small and uneven lift from adding size.](assets/features/transforms/imbalance_buy_sell_flag.png)

**Ablation — log scale.** Sweep the scale $c$ in $s\log(1+I/c)$, with $c$ measured in USD.

| Scale c (USD) | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 1 (original) | 0.0000 | +0.0071 | 0/4 |
| 1,000 | 0.0000 | +0.0071 | 0/4 |
| 100,000 | 0.0000 | +0.0071 | 0/4 |
| 1,000,000 | 0.0000 | +0.0071 | 0/4 |

All scores tied at the reported precision. For nonnegative $I$, the mapping is strictly increasing in signed notional $sI$ for every $c>0$. The rank lookup is therefore largely insensitive to this choice. Changing $c$ can still affect a model that uses numerical distances or magnitudes.

**Joint test — persistent side versus a flip.** Test $(s_{t-10}+s_{t-20}+s_{t-30})/3$ and $s_t\mathbf{1}\{s_ts_{t-10}<0\}$. The first summarizes prior side, while the second marks a direct buy-to-sell or sell-to-buy reversal. A new imbalance against persistent prior interest can carry different information from the same current flag after several confirming prints.

**Forward gain:** +0.0038 bps (4/4). The trailing mean side alone gained **+0.0041 bps** in all four windows, compared with **+0.0007 bps** for the flip flag alone. A short record of prior side carried more signal than the isolated reversal marker.

**Second-pass ablation — sign memory.** Vary $k$ in $k^{-1}\sum_{j=1}^{k}s_{t-10j}$ and the lookback $\ell$ in $s_t\mathbf{1}\{s_ts_{t-\ell}<0\}$ separately. The trailing mean requires each contributing snapshot.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Trailing sign window (s) | 10 / 20 / **30** / 60 | +0.0014 / +0.0003 / 0.0000 / −0.0014 | 1,175,951 |
| Side flip lag (s) | **10** / 20 / 30 / 60 | 0.0000 / −0.0011 / −0.0006 / −0.0011 | 1,175,951 |

The **immediately prior sign** gained **0.0014 bps** over the three-snapshot mean and **0.0010 bps** on common support. Its absolute gain against the benchmark was **0.0054 bps**. The flip indicator also favored the 10-second lag.

![imbalance_buy_sell_flag ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/imbalance_buy_sell_flag.png)

[Interactive imbalance_buy_sell_flag ablation plot](assets/features/second-pass-ablations/imbalance_buy_sell_flag.html).

### reference_price

**Measure the reference against where the book is now.** Use `10,000 × (reference_price / wap − 1)`. Dividing two contemporaneous prices cancels their shared opening normalization and isolates their disagreement.

**Result:** +0.0272 bps vs. raw (4/4 windows) and +0.0354 bps vs. time only. In the latest window, median target went from **−1.00 to +1.01 bps** from the lowest to highest gap bucket. The raw reference-price buckets separated direction much less clearly. The baseline already has a related WAP/reference difference, so this result motivates comparing representations of that existing signal.

![The WAP-relative reference gap separates signed target more clearly than the raw reference level and improves each window.](assets/features/transforms/reference_price.png)

**Ablation — lookup resolution.** The price transform $g_t=10^4(P^{\mathrm{ref}}_t/W_t-1)$ has no tuning parameter of its own. Vary the number $K$ of training quantile buckets that map $g_t$ to a signed target median.

| Buckets K | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 3 | −0.0072 | +0.0282 | 0/4 |
| 5 (original) | 0.0000 | +0.0354 | 0/4 |
| 10 | +0.0047 | +0.0401 | 4/4 |
| 20 | +0.0053 | +0.0406 | 4/4 |

Ten and twenty buckets improved all four windows. Twenty added **0.0053 bps** over quintiles, with a **0.0406 bps** pooled gain over the clock. This is resolution evidence for the lookup rather than a new price formula.

**Joint test — reference dislocation and revision.** Express the reference relative to continuous midpoint $m=(a+b)/2$ in current spread units, $\operatorname{clip}((R-m)/(a-b),-20,20)$ for $a>b$. Also test the 30-second change in the reference-to-WAP gap. The level gauges how far auction reference sits from the midpoint. The revision distinguishes a recent reprice from a persistent gap.

**Forward gain:** +0.0011 bps (4/4, effectively flat in the first window). The effect was concentrated before indicative prices appeared (**+0.0027 bps early**, **−0.0007 bps late**). Alone, the spread-scaled level gained **+0.0007 bps** and the revision lost **0.0002 bps**. The contemporaneous gap in liquidity units is the stronger candidate here.

**Second-pass ablation — spread cap and revision lag.** Change the cap $c$ in $\operatorname{clip}((R-m)/(a-b),-c,c)$ and the lookback $\ell$ in $\Delta_\ell g_R$ separately.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Gap cap (spreads) | 5 / **20** / 100 / No cap | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 1,319,890 |
| Gap revision lag (s) | 10 / **30** / 60 / 120 | −0.0001 / 0.0000 / +0.0001 / −0.0005 | 1,031,914 |

Every cap setting yielded the same MAE. Only **0.10%** of finite reference gaps exceeded five spreads. Revision lag effects varied across windows, with a pooled gain of only **0.0001 bps** for 60 seconds over 30.

![reference_price ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/reference_price.png)

[Interactive reference_price ablation plot](assets/features/second-pass-ablations/reference_price.html).

### matched_size

**Measure unusual participation for this stock and second.** Subtract `log1p(typical_matched_size)` from `log1p(matched_size)`. Typical size is the training median for the same stock and second, with a second-only size fallback when fewer than 50 finite measurements exist.

**Result:** +0.0006 bps vs. raw (3/4 windows); −0.0009 bps vs. time only. The normalizer mildly reduced the raw lookup's error, without a useful signed improvement over the clock. The [raw profile](#feature-index) gives stronger evidence about the size of moves.

![Stock-relative matched size shows little separation in signed target and mixed, small gains over raw notional.](assets/features/transforms/matched_size.png)

**Ablation — history for typical size.** Set $z_t(L)=\log(1+M_t)-\log(1+\widetilde M_{i,t,L})$, where $\widetilde M_{i,t,L}$ is the stock-and-second median from the last $L$ training days. The prediction fit still uses 120 days. If fewer than 50 finite measurements exist, use the matching second-only median from that same reference window.

| Reference days L | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 60 | +0.0003 | −0.0006 | 3/4 |
| 90 | +0.0001 | −0.0008 | 3/4 |
| 120 (original) | 0.0000 | −0.0009 | 0/4 |

The 60-day reference slightly improved the transformed lookup, but all three settings still lost to the clock. A fresher denominator did not turn the observed move-size relationship into reliable signed lift.

**Joint test — matched growth and depth balance.** Test $\Delta_{30}\log(1+M)$ and $\log(1+M)-\log(1+B+A)$ using matched notional $M$. The first tracks growth in paired auction interest. The second relates paired interest to displayed depth. Matched size measures interest that could pair at the indication, and can rise alongside a rising, falling or steady residual imbalance.

**Forward gain:** +0.0012 bps (4/4), with a larger early gain (**+0.0018 bps**). Each component alone lost about **0.0001 bps**. The evidence favors keeping change and relative depth together if testing matched size again.

**Second-pass ablation — matched-size memory and smoothing.** Sweep the lag in $\Delta_\ell\log(1+M/c)$ at $c=1$ and the log offset $c$ at $\ell=30$. For matched versus displayed size, use $\log((M+c)/(B+A+c))$.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Matched growth lag (s) | 10 / **30** / 60 / 120 | +0.0011 / 0.0000 / −0.0005 / +0.0006 | 1,031,914 |
| Growth log offset | **1** / 1000 / 100000 | 0.0000 / +0.0003 / +0.0002 | 1,247,896 |
| Depth ratio log offset | **1** / 1000 / 100000 | 0.0000 / +0.0008 / −0.0005 | 1,319,890 |

The **10-second growth** setting improved on 30 seconds by **0.0011 bps** in all four windows and **0.0008 bps** on common support. A **1,000-unit offset** separately improved the matched-to-displayed ratio by **0.0008 bps** in all four windows.

![matched_size ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/matched_size.png)

[Interactive matched_size ablation plot](assets/features/second-pass-ablations/matched_size.html).

### far_price

**Anchor the auction-only indication to WAP and check its tail.** Compare `10,000 × (far_price / wap − 1)` with the same gap capped at ±1,000 bps. Before second 300, the unavailable far price stays missing. The cutoff is a sensitivity check for the persistent extreme gaps documented in the Deep Dive.

**Result:** The gap and its capped version both gave +0.0038 bps vs. raw (4/4 windows). From second 300 onward, the gain over raw far price was **+0.0083 bps**. Clipping left all four MAEs unchanged under this rank-bucket lookup. A model that uses the numerical gap directly would need its own tail check.

![The relative far-price gap improves each window; capped and uncapped gaps tie in this lookup.](assets/features/transforms/far_price.png)

**Ablation — cap in relative bps.** For $g_t=10^4(P^{\mathrm{far}}_t/W_t-1)$, use $g_{t,c}=\max(-c,\min(c,g_t))$ at fixed quintile resolution. The uncapped gap is $c=\infty$.

| Symmetric cap c (bps) | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 5 | −0.0011 | +0.0055 | 0/4 |
| 20 | −0.0009 | +0.0057 | 0/4 |
| 100 | 0.0000 | +0.0066 | 0/4 |
| 1,000 (original) | 0.0000 | +0.0066 | 0/4 |
| $\infty$ | 0.0000 | +0.0066 | 0/4 |

Caps of 100 and 1,000 bps and no cap gave the same scores. At 5 and 20 bps, clipping reduced useful separation and worsened every window. This result applies to the bucket lookup; a learner using the gap as a numerical value may respond differently.

**Joint test — auction-only wedge and revision.** Let $F$ and $N$ be far and near clearing indications. Test $\operatorname{asinh}([10^4(F/N-1)]/20)$ and $\operatorname{asinh}(\Delta_{30}g_F/20)$, where $g_F=10^4(F/W-1)$ and $W$ is WAP. The wedge measures how the indication changes when continuous interest is included. The compression preserves sign and limits the influence of the largest dislocations. The revision is unavailable until there are two observations 30 seconds apart. [Nasdaq Closing Cross definitions](https://www.nasdaqtrader.com/content/ProductsServices/Trading/Crosses/ccfactsheet.pdf#page=2).

**Forward gain:** +0.0004 bps (2/4), with **+0.0019 bps** late. The revision alone gained **+0.0023 bps** late, while the wedge alone lost **0.0006 bps** late. The revision was finite for **86.7%** of late rows. Early scores can change because the new features change how the shared model fits the full day, even when the far inputs are missing early.

**Second-pass ablation — compression and post-release history.** In $\operatorname{asinh}(z/c)$, vary the scale $c$ for the far–near wedge and the far-gap revision separately, including raw $z$. Then vary the lag of the far-gap revision at $c=20$.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Far-to-near wedge scale (bps) | 5 / **20** / 100 / Raw | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 592,327 |
| Far revision scale (bps) | 5 / **20** / 100 / Raw | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 520,344 |
| Far revision lag (s) | 10 / **30** / 60 / 120 | −0.0006 / 0.0000 / −0.0009 / 0.0000 | 305,391 |

Compression and raw units produced identical MAE for both inputs, consistent with preserved feature ordering for tree splits. The **30-second revision** beat 60 seconds across all four windows. The 120-second alternative was nearly tied overall.

![far_price ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/far_price.png)

[Interactive far_price ablation plot](assets/features/second-pass-ablations/far_price.html).

### near_price

**Compare the indication that includes continuous-book interest with WAP.** Use `10,000 × (near_price / wap − 1)`. This compares the two prices at the same late-auction snapshot while keeping pre-release values missing.

**Result:** +0.0047 bps vs. raw (4/4 windows), or **+0.0103 bps** versus raw near price from second 300 onward. The latest-window curve is nonmonotone. A bigger positive near gap did not always correspond to a bigger signed target.

![The near-to-WAP gap beats the raw level in four windows, with a nonmonotone target curve.](assets/features/transforms/near_price.png)

**Ablation — lookup resolution.** Hold $g_t=10^4(P^{\mathrm{near}}_t/W_t-1)$ and its late-session availability fixed. Vary only the number $K$ of training quantile buckets.

| Buckets K | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 3 | −0.0012 | +0.0061 | 0/4 |
| 5 (original) | 0.0000 | +0.0073 | 0/4 |
| 10 | +0.0001 | +0.0074 | 1/4 |
| 20 | +0.0002 | +0.0075 | 2/4 |

Three buckets lost to quintiles in all four windows. Twenty led on pooled MAE by **0.0002 bps**, with only two windows ahead. Finer near-price bins added little in this screen.

**Joint test — near dislocation and revision.** Test $\operatorname{clip}((N-m)/(a-b),-20,20)$ for a positive spread and the 30-second change in $10^4(N/W-1)$. A projected near clear outside the displayed spread and a newly widening gap describe different auction states. The level is available at release when present. The revision requires an earlier snapshot.

**Forward gain:** +0.0001 bps (3/4). The late gain (**+0.0024 bps**) was largely offset by an early loss (**−0.0019 bps**), where both new inputs are unavailable. Late revision alone gained **+0.0025 bps** and was finite on **88.0%** of late rows. The spread-scaled level alone was flat late. The revision is the better candidate for a separate late model.

**Second-pass ablation — spread cap and near-gap revision.** Change the clipping cap for the near dislocation and the exact lag of the near-gap revision separately. The common-support revision cohort starts only after the longest lag can reach the release.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Gap cap (spreads) | 5 / **20** / 100 / No cap | +0.0003 / 0.0000 / −0.0004 / +0.0002 | 599,950 |
| Gap revision lag (s) | 10 / **30** / 60 / 120 | 0.0000 / 0.0000 / −0.0004 / +0.0002 | 311,974 |

Cap changes had small, mixed effects. For the revision, **120 seconds** gained **0.0007 bps** over 30 on common support, which contains only **311,974** later snapshots. Its pooled advantage was **0.0002 bps**.

![near_price ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/near_price.png)

[Interactive near_price ablation plot](assets/features/second-pass-ablations/near_price.html).

### bid_price

**Measure where the bid is within the current book.** Use `10,000 × (bid_price / wap − 1)`. This compares the best bid with a depth-weighted book price and combines information about the spread and quote-side depth.

**Result:** +0.0186 bps vs. raw (4/4 windows) and +0.0237 bps vs. time only. The last-window median goes from **−1.07 to +0.64 bps** as the gap increases. Compare it jointly with the ask gap and book pressure before interpreting the gain as distinct bid-price information.

![The bid-to-WAP gap separates signed target much more strongly than the raw bid and improves all four windows.](assets/features/transforms/bid_price.png)

**Ablation — lookup resolution.** Hold the bid-to-WAP gap $g_t=10^4(P^{\mathrm{bid}}_t/W_t-1)$ fixed and vary the number $K$ of training quantile buckets.

| Buckets K | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 3 | −0.0033 | +0.0204 | 0/4 |
| 5 (original) | 0.0000 | +0.0237 | 0/4 |
| 10 | +0.0017 | +0.0254 | 4/4 |
| 20 | +0.0009 | +0.0246 | 3/4 |

Ten buckets improved all four windows and added **0.0017 bps** pooled over quintiles. Twenty gave back part of that gain. More resolution helped this side up to a point.

**Joint test — bid repricing.** Compare $10^4\log(b_t/b_{t-10})$ and $(b_t-b_{t-10})/(a_{t-10}-b_{t-10})$, capped at $\pm20$ in spread units. A bid rising by one old spread conveys more about how aggressively buyers have repriced than the same normalized price change in a wide book. The symmetric ask test shows whether the model benefits from treating the two sides separately.

**Forward gain:** −0.0002 bps (2/4). Individually, the bid log move gained **+0.0002 bps** and the spread-scaled move lost **0.0003 bps**. Neither was consistently useful after current quote geometry and WAP momentum entered the model.

**Second-pass ablation — bid repricing horizon and clipping.** Change the lag of the log bid move and the lag of the bid move scaled by the earlier spread. Separately vary the clipping cap at the original 10-second lag.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Quote log move lag (s) | **10** / 30 / 60 | 0.0000 / −0.0003 / −0.0011 | 1,175,902 |
| Scaled quote lag (s) | **10** / 30 / 60 | 0.0000 / +0.0002 / −0.0013 | 1,175,902 |
| Scaled move cap (spreads) | 5 / **20** / 100 / No cap | 0.0000 / 0.0000 / 0.0000 / 0.0000 | 1,295,892 |

The **10-second log move** led. For the spread-scaled bid, 30 seconds was slightly better pooled but won only two windows. Clipping at 20, 100, or leaving the value uncapped yielded identical scores.

![bid_price ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/bid_price.png)

[Interactive bid_price ablation plot](assets/features/second-pass-ablations/bid_price.html).

### bid_size

**Compare relative depth across the book and within the stock.** First test `(bid_size − ask_size) / (bid_size + ask_size)` with a positive denominator. Then compare log bid size with its historical stock-and-second median as in the matched-size transform. A simple log of raw bid size compresses the units while preserving order; it introduces no new rank signal. Queue imbalance has a [short-horizon market-microstructure precedent](https://arxiv.org/abs/1512.03492), whose one-tick target differs from the Optiver target.

**Result:** Book pressure +0.0258 bps vs. raw (4/4 windows) and +0.0394 bps vs. time only; historical normalization +0.0023 bps vs. raw (4/4 windows). In this archive's latest window, median target fell from **+1.09 to −1.07 bps** as displayed pressure moved toward the bid. That sign is specific to the comparison. Book pressure is already in the repository baseline.

![Queue pressure gives stronger target separation and larger gains than rebasing bid size on historical depth.](assets/features/transforms/bid_size.png)

**Ablation — pressure floor and historical reference.** Separately vary the USD denominator floor $\tau$ in book pressure and the lookback $L$ for the relative bid-size median:

$$
p_\tau=\frac{B_t-A_t}{B_t+A_t+\tau},
\qquad
z_t(L)=\log(1+B_t)-\log(1+\widetilde B_{i,t,L}).
$$

The pressure is missing when $B_t+A_t=0$. The size median uses the same 50-measurement fallback as matched size.

| Variant | Setting | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | --- | ---: | ---: | ---: |
| Book pressure | USD 0 floor (original) | 0.0000 | +0.0394 | 0/4 |
| Book pressure | USD 5,000 floor | −0.0040 | +0.0354 | 0/4 |
| Book pressure | USD 25,000 floor | −0.0091 | +0.0303 | 0/4 |
| Book pressure | USD 100,000 floor | −0.0131 | +0.0263 | 0/4 |
| Relative bid size | 60 days | −0.0001 | +0.0158 | 1/4 |
| Relative bid size | 90 days | −0.0001 | +0.0158 | 1/4 |
| Relative bid size | 120 days (original) | 0.0000 | +0.0159 | 0/4 |

Every positive pressure floor worsened every window. The floor damped the pressure signal most when total depth was low. Changing the history of the relative-size alternative barely moved its score.

**Joint test — bid queue update and same-price growth.** With $q^b=B/b$ as a within-stock-day queue proxy, test $[q^b_t\mathbf{1}\{b_t\ge b_{t-10}\}-q^b_{t-10}\mathbf{1}\{b_t\le b_{t-10}\}]/\bar Q$, where $\bar Q$ is the mean combined bid and ask queue proxy at the two endpoints. Also test $\Delta_{10}\log(1+q^b)$ when the bid price is unchanged. The first distinguishes a change of best bid from size changing at the old price. Both use 10-second endpoints, which can hide intervening fills, cancellations and replacements. [Cont, Kukanov and Stoikov, *The Price Impact of Order Book Events*](https://arxiv.org/abs/1011.6402).

**Forward gain:** +0.0006 bps (3/4). Most lift came early (**+0.0011 bps**). The queue update alone lost **0.0002 bps** and same-price growth lost **0.0003 bps**. The pair adds little after current depth and book pressure.

**Second-pass ablation — bid update and growth.** Vary the queue horizon and the weight $w$ in the normalizer $wQ_t+(1-w)Q_{t-\ell}$, where $Q$ sums both queue proxies. For same-price growth, vary the lag and the offset $c$ in $\Delta_\ell\log(1+q^b/c)$.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Queue update lag (s) | **10** / 20 / 30 / 60 | 0.0000 / −0.0001 / −0.0003 / −0.0008 | 1,175,902 |
| Current depth weight | 0 / **0.5** / 1 | −0.0001 / 0.0000 / +0.0002 | 1,295,892 |
| Same-quote growth lag (s) | **10** / 20 / 30 / 60 | 0.0000 / +0.0005 / −0.0005 / −0.0004 | 69,990 |
| Same-quote log offset | **1** / 1000 / 100000 | 0.0000 / −0.0007 / −0.0001 | 450,005 |

The queue update favored the **10-second** lag. For same-price growth, **20 seconds** gained **0.0005 bps** overall and **0.0018 bps** on the 69,990 common-support rows, which have especially stable quotes.

![bid_size ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/bid_size.png)

[Interactive bid_size ablation plot](assets/features/second-pass-ablations/bid_size.html).

### ask_price

**Measure the offer's distance from WAP.** Use `10,000 × (ask_price / wap − 1)`. The same raw ask level can represent different quote distances as WAP moves with the displayed queues.

**Result:** +0.0137 bps vs. raw (4/4 windows) and +0.0191 bps vs. time only. The late-only gain over raw ask was **+0.0035 bps**, smaller than the pooled gain. The bid and ask gaps share WAP and book conditions, so their standalone gains should not be added.

![The ask-to-WAP gap gives clearer signed separation and improves all four windows; the paired effect is smaller late.](assets/features/transforms/ask_price.png)

**Ablation — lookup resolution.** Hold the ask-to-WAP gap $g_t=10^4(P^{\mathrm{ask}}_t/W_t-1)$ fixed and vary the number $K$ of training quantile buckets.

| Buckets K | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 3 | −0.0026 | +0.0165 | 0/4 |
| 5 (original) | 0.0000 | +0.0191 | 0/4 |
| 10 | +0.0008 | +0.0199 | 2/4 |
| 20 | −0.0003 | +0.0188 | 2/4 |

Ten buckets gained **0.0008 bps** pooled but improved only two windows. Twenty scored slightly below quintiles. The ask side gave weaker evidence for changing resolution than the bid side.

**Joint test — offer repricing.** Compare $10^4\log(a_t/a_{t-10})$ and $(a_t-a_{t-10})/(a_{t-10}-b_{t-10})$, capped at $\pm20$ in spread units. A falling offer can signal more aggressive sellers or a common midpoint reprice. The spread-scaled move helps the model distinguish a large change in a tight book from similar movement within a wide one.

**Forward gain:** +0.0003 bps (3/4). The spread-scaled offer move alone did better (**+0.0007 bps**, 4/4), while the offer log move was flat. The spread-scaled result is small and its interval still includes zero.

**Second-pass ablation — offer repricing horizon and clipping.** Repeat the bid-side design with offer prices. The log move and the scaled move receive separate lag fits. The scaled-move cap is swept at 10 seconds.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Quote log move lag (s) | **10** / 30 / 60 | 0.0000 / −0.0004 / −0.0007 | 1,175,902 |
| Scaled quote lag (s) | **10** / 30 / 60 | 0.0000 / −0.0016 / −0.0009 | 1,175,902 |
| Scaled move cap (spreads) | 5 / **20** / 100 / No cap | −0.0007 / 0.0000 / 0.0000 / 0.0000 | 1,295,892 |

The **10-second** lag led for both features. For the spread-scaled offer, caps of 20, 100 and no cap yielded identical scores. Tightening to five spreads lost about **0.0008 bps**.

![ask_price ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/ask_price.png)

[Interactive ask_price ablation plot](assets/features/second-pass-ablations/ask_price.html).

### ask_size

**Measure how unusually heavy the offer is for this stock and second.** Rebase log ask size against its trailing stock-and-second median, falling back to the second median. Comparing bid and ask directly is the book pressure already tested under [bid size](#bid_size). A plain log of ask size keeps the raw ordering.

**Result:** +0.0021 bps vs. raw (4/4 windows) and +0.0169 bps vs. time only. The latest-window rebased buckets move from **−0.86 to +0.52 bps** in median target. The incremental gain is small relative to the value already present in raw ask size.

![Rebasing ask depth keeps the directional pattern and modestly beats the raw offer size in all four windows.](assets/features/transforms/ask_size.png)

**Ablation — history for typical offer depth.** Vary the last $L$ training days in $z_t(L)=\log(1+A_t)-\log(1+\widetilde A_{i,t,L})$, keeping the stock-and-second grouping and the second-only fallback fixed.

| Reference days L | Δ vs original (bps) | Gain vs clock (bps) | Windows ahead |
| --- | ---: | ---: | ---: |
| 60 | −0.0001 | +0.0169 | 1/4 |
| 90 | −0.0002 | +0.0168 | 1/4 |
| 120 (original) | 0.0000 | +0.0169 | 0/4 |

The 60- and 90-day references each lost to 120 days on pooled MAE by less than **0.0002 bps**. This gives little basis for preferring a more reactive reference.

**Joint test — ask queue update and same-price growth.** With $q^a=A/a$, test $[q^a_t\mathbf{1}\{a_t\le a_{t-10}\}-q^a_{t-10}\mathbf{1}\{a_t\ge a_{t-10}\}]/\bar Q$ and $\Delta_{10}\log(1+q^a)$ when the offer is unchanged. Positive updates denote displayed sell-side additions under this convention. The endpoint method can miss replenishment and depletion within the interval, and queue proxy units are comparable within stock-day.

**Forward gain:** +0.0005 bps (3/4), with **+0.0017 bps** early and **−0.0010 bps** late. Alone, the queue update gained **+0.0002 bps** and same-price growth lost **0.0003 bps**. Ten-second snapshots provided weak incremental evidence for ask-side flow.

**Second-pass ablation — ask update and growth.** Sweep the lag and current-depth weight of the ask queue update, and the lag and log offset of same-price growth. Each change is scored against its ask-side original setting.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| Queue update lag (s) | **10** / 20 / 30 / 60 | 0.0000 / −0.0007 / −0.0014 / −0.0012 | 1,175,902 |
| Current depth weight | 0 / **0.5** / 1 | −0.0001 / 0.0000 / −0.0012 | 1,295,892 |
| Same-quote growth lag (s) | **10** / 20 / 30 / 60 | 0.0000 / 0.0000 / +0.0009 / −0.0003 | 70,908 |
| Same-quote log offset | **1** / 1000 / 100000 | 0.0000 / +0.0001 / −0.0006 | 461,316 |

The queue update favored **10 seconds** with depth averaged at the two endpoints. Same-price growth peaked at **30 seconds**, gaining **0.0009 bps** overall and **0.0022 bps** on the 70,908 common-support rows.

![ask_size ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/ask_size.png)

[Interactive ask_size ablation plot](assets/features/second-pass-ablations/ask_size.html).

### wap

**Use recent movement instead of just the opening-relative level.** Compute `10,000 × (wap_now / wap_30_seconds_ago − 1)`, matching the exact earlier second within the same stock and day. The first 30 seconds have no matching history and stay missing.

**Result:** +0.0019 bps vs. raw (3/4 windows) and +0.0066 bps vs. time only. The latest-window median runs from **+0.69 to −0.54 bps** across the trailing-return buckets. The negative relationship is consistent with recent moves reversing in that window. The forward gains are small and one window worsened.

![The trailing same-session WAP return separates signed target, with small gains in three of four windows.](assets/features/transforms/wap.png)

**Ablation — lag length.** For lag $\ell$ seconds, use $r_t(\ell)=10^4(W_t/W_{t-\ell}-1)$ only when the exact earlier snapshot exists for the same stock and day. Score on all rows and separately on the common clock range $t\ge120$ (1,031,957 outcomes). Coverage is the share of all evaluation rows with a finite lag return.

| Lag ℓ (seconds) | Coverage | Δ vs 30s (bps) | Δ vs 30s at t ≥ 120 (bps) | Gain vs clock (bps) | Windows ahead |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 98.18% | −0.0006 | −0.0013 | +0.0059 | 1/4 |
| 30 (original) | 94.54% | 0.0000 | 0.0000 | +0.0066 | 0/4 |
| 60 | 89.09% | −0.0028 | −0.0035 | +0.0038 | 0/4 |
| 120 | 78.18% | −0.0043 | −0.0055 | +0.0023 | 0/4 |

Thirty seconds led both comparisons. The 60- and 120-second lags still underperformed on the common clock range, so the loss was not explained solely by having fewer early snapshots.

**Joint test — short and long returns plus market-relative momentum.** Test trailing 10- and 60-second log WAP moves in bps alongside $r_{30,i,t}-\operatorname{median}_j(r_{30,j,t})$, using the original 30-second simple returns across stocks at the current timestamp. The relative term separates a name-specific move from shared repricing, analogous to the index-relative target. The median includes the focal stock. Computing it in a live or replay pipeline requires synchronized snapshot access.

**Forward gain:** +0.0005 bps (3/4). The batch-relative return alone gained **+0.0010 bps** in all four windows. Adding the 10- or 60-second raw WAP returns alone lost **0.0003** and **0.0007 bps**, respectively. The cross-stock reference was more useful than adding another absolute return horizon to the existing 30-second return.

**Second-pass ablation — WAP horizons and batch center.** The log-return sweep includes both originally tested horizons, 10 and 60 seconds, and uses 10 seconds as the comparison setting. For $r_{\ell,i,t}-C_t(r_{\ell,j,t})$, vary $\ell$ at the median center and compare the median with the mean and the mean winsorized at the cross-sectional 10th and 90th percentiles at $\ell=30$.

| Parameter | Settings | Δ MAE (bps) | Common test rows |
| --- | --- | --- | ---: |
| WAP log return lag (s) | **10** / 20 / 30 / 60 / 120 | 0.0000 / −0.0002 / +0.0003 / −0.0004 / −0.0004 | 1,031,914 |
| Batch-relative return lag (s) | 10 / **30** / 60 / 120 | −0.0009 / 0.0000 / −0.0020 / −0.0018 | 1,031,914 |
| Batch center | **median** / mean / Winsorized mean | 0.0000 / −0.0006 / +0.0001 | 1,247,896 |

The **30-second batch-relative** return led every other relative horizon and retained its advantage on common support. Median and winsorized-mean centers were effectively tied. The 30-second absolute log return matched the benchmark, which already contains the 30-second simple return.

![wap ablations. Paired MAE gain on all evaluation rows and common support.](assets/features/second-pass-ablations/wap.png)

[Interactive wap ablation plot](assets/features/second-pass-ablations/wap.html).

## Reproduce

### Raw input analysis

The [analysis module](../../analysis/feature_eda_deepdive.py) writes full bin, stock, second, and fold summaries to `artifacts/feature_eda_deepdive.json`.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_deepdive --data data/raw/train.csv --chart docs/wiki/assets/features/deep-dive-forward.png
```

### Transform analysis

Run the [transform analysis](../../analysis/feature_eda_transforms.py) from the repository root. It writes aggregate curves and per-fold errors to `artifacts/feature_eda_transforms.json` and exports the 13 plots and interactive gallery.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_transforms --data data/raw/train.csv --plots docs/wiki/assets/features/transforms
```

### Transform ablations

The [ablation runner](../../analysis/feature_eda_transform_ablations.py) writes fold-level losses, coverage and configurations to `artifacts/feature_eda_transform_ablations.json`.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_transform_ablations --data data/raw/train.csv
```

### Joint model runs

The [joint experiment runner](../../analysis/feature_eda_discoveries.py) exports daily paired losses, phase results, feature availability and block intervals. Run from the repository root.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_discoveries --data data/raw/train.csv --chart docs/wiki/assets/features/transforms/joint-gains.png
uv run --locked --group eda python -m analysis.feature_eda_discoveries --matched-history --output artifacts/feature_eda_discovery_history.json
uv run --locked --group eda python -m analysis.feature_eda_discoveries --components --output artifacts/feature_eda_discovery_components.json
```

### Second-pass ablations

The [parameter sweep runner](../../analysis/feature_eda_discovery_ablations.py) writes the daily losses, common-support totals and paired comparisons to `artifacts/feature_eda_discovery_ablations.json`. Use `--plot-only` with `--plots` to redraw from the saved results.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_discovery_ablations --plots docs/wiki/assets/features/second-pass-ablations
```

## Column and Feature Interactions

**The simpler shared model held up.** Adding the three earlier signals to the joint benchmark lowered MAE from **6.1448 to 6.1337 bps**. Across 50 configurations in 12 studies, the lowest MAE was **6.1328 bps** for the conditional-residual model, a **0.0008 bps** gain over the shared model in three of four windows. Its gain over the matched component control was **0.0004 bps** in two windows. Global-state interactions improved all four windows against their own control and finished essentially level with the shared model.

The shared model contains the previous joint benchmark, the 10-second signed imbalance revision, the immediately prior imbalance side, and the 30-second batch-relative WAP return. Each study also supplies the inputs needed for its particular comparison. The four held-out date ranges are **330–359, 360–389, 390–419 and 420–449**. Each fit uses the same 250,000 labeled training rows from the preceding 120-day window and the same 64-tree LightGBM configuration as before. The evaluation uses all **1,319,944** finite labels across the four windows.

Positive entries mean a reduction in paired MAE in bps against the comparator named in the row. **Common** restricts scoring to observations with every study input finite for all its settings. It uses the same fitted models. Window counts use unrounded gains. The [overview plot](assets/features/interactions/overview.html) uses the primary setting specified before fitting each study. The per-study whiskers are 95% paired intervals from circular five-day blocks within each evaluation window. The intervals describe the fitted forecasts on these development dates and are unadjusted for screening multiple candidates.

Historical profiles, factor coefficients, and peer groups use only preceding training dates. Live batch features use every available stock at the current timestamp, including snapshots without labels. Batch distribution summaries include the focal stock. Factor and peer-group means exclude it. Lagged joins match the exact earlier timestamp within the same trading day. A synchronized stock batch is required for the cross-sectional results to carry over to a replay or inference pipeline.

![Primary interactions, showing paired MAE gains by forward window, auction phase and common support.](assets/features/interactions/overview.png)

### 1. Auction pressure and displayed book

Let $S_t=s_t I_t/(I_t+M_t)$, $R=\Delta_{10}S_t$, and $Q=(B-A)/(B+A)$. The control already sees $R$ and $Q$. Compare $RQ$ with signed channels $R[\operatorname{sign}(R)Q]_+$ and $R[-\operatorname{sign}(R)Q]_+$. The channels preserve the direction of the auction revision while letting the model respond differently to confirmation and opposition.

**Component control MAE:** 6.1337 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signed product | Components only | −0.0002 | −0.0001 | 0.0000 | −0.0004 | 1/4 |
| Agreement and opposition | Components only | 0.0000 | +0.0001 | +0.0002 | −0.0002 | 2/4 |

The split into agreement and opposition was effectively flat overall. A small early gain was offset by a late loss. The simple product lost ground once both components were already available.

![Auction pressure and displayed book. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/confirmation.png)

[Interactive plot](assets/features/interactions/confirmation.html).

### 2. Imbalance absorption and matched growth

With $D=-\Delta_{10}\log(1+I)$ and $G=\Delta_{10}\log(1+M)$, the control sees both changes and the current imbalance side $s$. Compare the signed product $sDG$ with $s[D]_+[G]_+$ and $s[D]_+\mathbf{1}\{G\le0\}$. A declining imbalance alongside rising matched interest is consistent with pairing. The two snapshots cannot identify the mix of added, amended or cancelled orders.

**Component control MAE:** 6.1335 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Signed change product | Components only | −0.0007 | −0.0006 | −0.0008 | −0.0004 | 1/4 |
| Matched rise vs no rise | Components only | +0.0001 | +0.0003 | +0.0001 | +0.0002 | 3/4 |

The two-channel split gained **0.0001 bps** overall and **0.0003 bps** on common support. The signed product lost **0.0007 bps**, suggesting that combining both changes without distinguishing their direction was less useful here.

![Imbalance absorption and matched growth. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/absorption.png)

[Interactive plot](assets/features/interactions/absorption.html).

### 3. Indicative prices and continuous quotes

Let $g_N$ and $g_F$ be the near and far gaps to WAP. Compare $\Delta_{30}(g_F-g_N)$ against the component revisions. Also split signed near-gap contraction, $\operatorname{sign}(g_{N,t-30})(|g_{N,t-30}|-|g_{N,t}|)$, by whether the preceding 30-second WAP move aligns with the old near gap. The indicative inputs are available only from second 300. Changes in early scores reflect changes to fitting the shared model.

**Component control MAE:** 6.1332 bps. **Common support:** 520,344 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Far–near revision | Components only | −0.0002 | −0.0002 | −0.0003 | −0.0002 | 2/4 |
| Convergence × WAP | Components only | −0.0004 | +0.0004 | −0.0009 | +0.0001 | 0/4 |
| Both interactions | Components only | −0.0001 | −0.0006 | +0.0006 | −0.0009 | 1/4 |

The indicative components alone gained **0.0020 bps** late against the shared model. The convergence feature added **0.0004 bps** on common support but lost **0.0004 bps** across the full day. Combining both engineered features also lost ground on the late and common cohorts.

![Indicative prices and continuous quotes. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/indicative.png)

[Interactive plot](assets/features/interactions/indicative.html).

### 4. Order-book flow and liquidity

Start with the bid and ask endpoint queue updates, current displayed depth and spread. Combine the updates as $F=e_b-e_a$, then test $F\log(1+\mathrm{spread}_{\rm bps})$ and $F/\log(1+B+A)$ on top of $F$. The queue updates summarize changes between visible snapshots.

**Component control MAE:** 6.1333 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Net endpoint flow | Components only | +0.0002 | +0.0001 | +0.0006 | −0.0003 | 2/4 |
| Net flow × liquidity | Net endpoint flow | −0.0003 | −0.0002 | −0.0009 | +0.0004 | 1/4 |

Net flow gained **0.0006 bps** early and lost **0.0003 bps** late against its component control. The liquidity interactions lost another **0.0003 bps** overall against the model with net flow already included, despite a small late gain.

![Order-book flow and liquidity. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/book_flow.png)

[Interactive plot](assets/features/interactions/book_flow.html).

### 5. Historical stock and clock standardization

For $R$, fit a reference by stock and auction phase using training $X$. Compare $(R-\mu)/\sigma$, $(R-m)/(1.4826\,\mathrm{MAD})$, and a rank against nine training decile cutoffs. Use phase-pooled references below 50 observations and floor each scale at 0.002 share units. The control receives the raw revision and fitted mean, standard deviation, median and robust scale.

**Component control MAE:** 6.1341 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mean and SD z-score | Components only | −0.0008 | −0.0006 | +0.0001 | −0.0018 | 1/4 |
| Median and MAD z-score | Components only | −0.0005 | −0.0004 | −0.0005 | −0.0005 | 2/4 |
| Training decile rank | Components only | −0.0001 | −0.0002 | +0.0002 | −0.0005 | 2/4 |

All three historical encodings lost pooled ground against the model with raw revision and fitted profile statistics. Mean/SD standardization had the largest loss. The decile rank was close to flat.

![Historical stock and clock standardization. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/historical.png)

[Interactive plot](assets/features/interactions/historical.html).

### 6. Conditional and multivariate standardization

Fit an earlier-date ridge regression of $R$ on liquidity, displayed pressure, recent WAP noise, both queue updates, signed share and auction phase. A second ridge model estimates log absolute residual size. Test $R-\widehat m(X)$ and $(R-\widehat m(X))/\widehat s(X)$ against a control containing the inputs and both fitted quantities. The auxiliary regressions use only features.

**Component control MAE:** 6.1332 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Conditional residual | Components only | +0.0004 | +0.0003 | +0.0008 | −0.0001 | 2/4 |
| Conditional scale and residual | Components only | −0.0003 | −0.0004 | +0.0003 | −0.0011 | 1/4 |

The unscaled residual was strongest at **+0.0004 bps** against its matched control, mostly before the indicative-price release. Dividing by the fitted conditional scale lost **0.0003 bps** against that same control. Both paired intervals include zero.

![Conditional and multivariate standardization. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/conditional.png)

[Interactive plot](assets/features/interactions/conditional.html).

### 7. Contemporaneous cross-sectional standardization

For the revision, compare current-batch median subtraction, a median/MAD z-score and a centered percentile rank. Test a two-stage score that first uses the training stock-phase median/MAD, then standardizes those scores against the current batch. Each batch statistic requires at least 30 finite revisions, and these batch centers include the focal stock.

**Component control MAE:** 6.1342 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Batch median subtraction | Components only | −0.0003 | −0.0002 | −0.0007 | +0.0002 | 1/4 |
| Batch robust z-score | Components only | −0.0001 | 0.0000 | −0.0007 | +0.0007 | 2/4 |
| Batch percentile rank | Components only | +0.0001 | +0.0002 | −0.0002 | +0.0006 | 3/4 |
| Stock-then-batch robust z | Components only | +0.0002 | +0.0003 | −0.0004 | +0.0009 | 2/4 |

Standardizing against the stock's history and then the batch gave the best pooled gain (**+0.0002 bps**). Its **+0.0009 bps** late gain came with an early loss, and the pooled interval includes zero. The percentile rank showed a similar phase pattern.

![Contemporaneous cross-sectional standardization. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/batch_norm.png)

[Interactive plot](assets/features/interactions/batch_norm.html).

### 8. Batch breadth, dispersion and concentration

Beyond batch medians of auction revision and WAP momentum, test signed breadth $\overline{\operatorname{sign}(R)}$ and active share, IQR and mean $|R|$, plus the fraction of total $|R|$ from the top five or top 20 names. Effective breadth $(\sum_i|R_i|)^2/\sum_i R_i^2$ measures how widely the absolute revisions are distributed.

**Component control MAE:** 6.1331 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Breadth and active share | Components only | −0.0007 | −0.0008 | −0.0007 | −0.0006 | 2/4 |
| IQR and mean absolute revision | Components only | −0.0005 | −0.0005 | −0.0006 | −0.0004 | 2/4 |
| Top five + effective breadth | Components only | −0.0007 | −0.0007 | −0.0008 | −0.0007 | 1/4 |
| Top 20 + effective breadth | Components only | −0.0007 | −0.0007 | −0.0005 | −0.0010 | 0/4 |
| Breadth, dispersion and top five | Components only | −0.0009 | −0.0007 | −0.0013 | −0.0004 | 1/4 |

The batch medians alone gained about **0.0006 bps** over the shared model. Every broader distribution block lost pooled ground against the median control. Adding breadth, dispersion and top-five concentration together cost **0.0009 bps**.

![Batch breadth, dispersion and concentration. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/distribution.png)

[Interactive plot](assets/features/interactions/distribution.html).

### 9. Cross-sectional dynamics and lead–lag

Start with current breadth and median WAP momentum. Add the same peer state from 10 or 30 seconds earlier. Against the 30-second history control, also test the changes in breadth and WAP momentum and $R_t\operatorname{median}_j(r^{WAP}_{j,t-30})$. All lagged summaries come from earlier same-day batches.

**Component control MAE:** 6.1333 bps. **Common support:** 1,175,902 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Peer state 10 seconds ago | Components only | −0.0014 | −0.0011 | −0.0017 | −0.0012 | 0/4 |
| Peer state 30 seconds ago | Components only | −0.0006 | −0.0004 | −0.0006 | −0.0006 | 1/4 |
| 30-second changes and lead | Peer state 30 seconds ago | −0.0009 | −0.0009 | −0.0008 | −0.0010 | 1/4 |

The current-state control beat both direct lag blocks. The 10-second lag lost **0.0014 bps** in all four windows. Explicit changes and the lead term also lost **0.0009 bps** against the model that already had the 30-second lagged inputs.

![Cross-sectional dynamics and lead–lag. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/dynamics.png)

[Interactive plot](assets/features/interactions/dynamics.html).

### 10. Common factors and stock-specific residuals

See [Synthetic index weights](Synthetic-Index-Weights.md) for the recovered benchmark, a matched equal-weight comparison and the [numerical and categorical research catalogue](Synthetic-Index-Catalog.md).

Use same-batch leave-one-out means for auction revision and 30-second WAP momentum. Fit regularized stock-specific WAP loadings on earlier dates. With local WAP, the factors and fitted coefficients already available to the model, compare subtracting the WAP factor at unit loading, using a fitted WAP loading, and using fitted WAP and auction loadings jointly.

**Component control MAE:** 6.1357 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Unit WAP loading | Components only | +0.0005 | +0.0006 | +0.0004 | +0.0007 | 3/4 |
| Fitted WAP loading | Components only | +0.0003 | +0.0004 | +0.0003 | +0.0003 | 3/4 |
| Fitted WAP and imbalance loadings | Components only | +0.0008 | +0.0009 | +0.0010 | +0.0006 | 3/4 |

The two-factor residual gave the largest gain over a matched control in the section (**+0.0008 bps**, three windows). The factor model still had **6.1349 bps** MAE, compared with **6.1337 bps** for the simpler shared model. Its residual helped recover part of the cost of the richer factor inputs.

![Common factors and stock-specific residuals. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/factors.png)

[Interactive plot](assets/features/interactions/factors.html).

### 11. Peer groups and local spillovers

Compare leave-one-out peer inputs from training-depth quartiles and from six groups clustered by historical, batch-demeaned WAP co-movement. Peer means use the current batch and fall back to the full leave-one-out batch mean below eight available peers. Compare direct peer means with explicit deviations from those means while holding the direct peer inputs in the control.

**Component control MAE:** 6.1333 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Liquidity peer means | Components only | −0.0005 | −0.0006 | −0.0005 | −0.0004 | 1/4 |
| Co-movement peer means | Components only | −0.0009 | −0.0012 | −0.0004 | −0.0015 | 0/4 |
| Liquidity peer-relative | Liquidity peer means | −0.0004 | −0.0003 | −0.0001 | −0.0008 | 2/4 |
| Co-movement peer-relative | Co-movement peer means | +0.0002 | +0.0004 | −0.0001 | +0.0006 | 2/4 |

The full-batch factor control beat both peer-mean variants. Co-movement means lost **0.0009 bps** across all four windows. Explicit deviations recovered **0.0002 bps** within the co-movement model, leaving it behind the full-batch control overall.

![Peer groups and local spillovers. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/peers.png)

[Interactive plot](assets/features/interactions/peers.html).

### 12. Global auction state and local signals

The control already sees the local revision, breadth, active share, dispersion and concentration. Test signed breadth agreement and opposition, $R\,\operatorname{IQR}(R_j)$, and $R$ times the top-five share. The comparison asks whether explicit state interactions help the model use the global summaries it already has.

**Component control MAE:** 6.1342 bps. **Common support:** 1,247,896 rows.

| Setting | Comparator | Pooled | Common | Before 300s | From 300s | Windows ahead |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Revision × signed breadth | Components only | +0.0001 | −0.0001 | +0.0001 | +0.0001 | 3/4 |
| Revision × dispersion and concentration | Components only | 0.0000 | −0.0001 | 0.0000 | −0.0001 | 2/4 |
| Both state interactions | Components only | +0.0005 | +0.0004 | +0.0005 | +0.0005 | 4/4 |

Combining all state interactions gained **0.0005 bps** in all four windows against the model with the same global summaries. Common-support gain was **0.0004 bps** and the pooled block interval was **[−0.0001, +0.0011] bps**. The resulting **6.1338 bps** MAE was essentially tied with the simpler shared model.

![Global auction state and local signals. Paired MAE gains on pooled, common-support, early and late rows.](assets/features/interactions/state.png)

[Interactive plot](assets/features/interactions/state.html).

### Reproduce the interaction study

The [interaction runner](../../analysis/feature_eda_interactions.py) writes per-day losses, paired comparisons, coverage and common-support totals to `artifacts/feature_eda_interactions.json`. Use `--plot-only` to redraw the plots from that report.

```powershell
uv run --locked --group eda python -m analysis.feature_eda_interactions --plots docs/wiki/assets/features/interactions
```

## Categorical feature discovery, construction and evaluation

**Test the five book states first for CatBoost and auction phase × side for LightGBM.** The book block improved wide CatBoost by **0.00025 and 0.00041 bps** under two seeds. Adding all 21 primary categories lost ground in every CatBoost window. Of 39 individual state variants, 28 beat a constant in every window, but only phase × side improved wide LightGBM in all four. Keep the wide model unchanged until a fresh-date test can resolve gains this small.

[Column screen](#categorical-screen-by-input) · [State definitions](#auction-state-catalogue) · [Model comparisons](#what-the-states-add) · [Side transitions](#a-targeted-test-of-side-transitions) · [Priorities](#categorical-feature-priorities) · [Reproduce](#reproduce-the-categorical-study)

### What the tests measure

All comparisons use the original 60-second relative return in bps, **1,319,944** finite labels and four complete validation windows starting at date IDs **330, 360, 390 and 420**. Each window spans 30 days. Rebuild every learned mapping for each split. Keep the last dates beyond 449 out of the study.

| Test | Fit on earlier dates | Question answered by positive MAE gain |
| --- | --- | --- |
| Lookup | From the preceding 120 days, use the same 250,000 sampled labels as the model. Predict each state's median, falling back to the sample median below 50 rows. | Does the category alone beat a constant on later days? |
| Refit | Add one category or one named block to the same [101 inputs](../../analysis/optiver_catboost.py), including native stock identity, continuous source variables, history and batch features. | Does the learner use the representation better than its existing inputs? |
| Residual correction | Fit a separate wide model on the first 90 days. Use the last 30 training days to learn category-specific errors. Apply a fraction of those errors to the outer 120-day refit. | Does an earlier error pattern transfer? Can a simpler correction using the forecast alone do as well? |

Report $\Delta=\mathrm{MAE}_{control}-\mathrm{MAE}_{candidate}$ with equal weight per validation row. Only the boosters use the [stock–phase weights](Prediction-Target.md) with exponent $0.25$. The lookup and correction medians are unweighted. A deterministic recoding can make an interaction easier to learn. Only new history or context can expand the information set.

### Categorical screen by input

<details>
<summary>Compare the 13 raw inputs and their exceptional states</summary>

Each row gives the **forward lookup gain** for exact categories or training quintiles, followed by the gain for five equal-width bins where applicable. For the latter, space four cuts evenly between the 1st and 99th percentiles and leave both tails open. Separate zero and missing before cutting, merge tied cuts, and put equality in the lower bin. Also test sign for every non-exact input. Price direction is more interpretable relative to the spread, WAP or an earlier quote.

| Input | Exact or Q5 | Width 5 | What to distinguish |
| --- | ---: | ---: | --- |
| `stock_id` | −0.00620 | — | All 200 names. Identity improved training lookup MAE by 0.00628 and lost in all four forward windows. Retain as a model category and grouping key. |
| `seconds_in_bucket` | −0.00175 | — | The 55 exact times fragment the sample. Join the phase around second 300 to side and separate first observations from unchanged quotes. |
| `imbalance_size` | −0.00008 | −0.00031 | 236,749 zeros. Separate balance from positive size and scale by current auction interest. |
| `imbalance_buy_sell_flag` | +0.00011 | — | Sell, neutral, buy. Prior side distinguishes a new neutral reading from persistent balance. |
| `reference_price` | +0.00012 | +0.00022 | 398,416 exact bid matches and 383,737 ask matches. Test the five positions relative to the touch. |
| `matched_size` | −0.00019 | +0.00003 | A large matched amount can be typical for this stock. Distinguish growth, contraction and unusually high participation. |
| `far_price` | +0.00036 | +0.00021 | 727,617 missing. Separate the scheduled absence, late non-publication and large signed deviations. |
| `near_price` | +0.00030 | −0.00009 | 719,994 missing. Compare its position in the book and whether far extends the move away from WAP. |
| `bid_price` | +0.00032 | +0.00027 | Classify a 10-second rise, pause or retreat jointly with the ask. |
| `bid_size` | +0.01326 | +0.00056 | The positive right tail leaves coarse equal-width bins. Contrast stock-relative depth on both sides. |
| `ask_price` | +0.00031 | +0.00047 | A rising ask can mean widening or a repricing of both quotes. Distinguish these paths. |
| `ask_size` | +0.01471 | +0.00068 | Quantiles preserve resolution. A large ask with a small bid differs from two large queues. |
| `wap` | +0.00153 | +0.00139 | Compare a return dead band with level bins. WAP also enters the denominator of the target. |

</details>

The [full screen](assets/features/categories/screen.csv) includes **all 101 inputs**, including the 88 derived features, and 39 constructed state variants. The 287 input screens comprise eight exact partitions and three screens each for 93 others. For example, quintiles of the reference gap gained **0.02969** versus **0.00012** for the reference level. The [cell ledger](assets/features/categories/cells.csv) gives training support, validation frequency, distinct days, training median, forward P10/median/P90, mean, positive share, mean absolute move, tail share and median residual for each code and window. `date_id` orders the split, `time_id` and `row_id` identify rows. None enter the model.

### Auction state catalogue

[Download the 39-state catalogue](assets/features/categories/catalogue.csv) for support, cardinality, drift, target separation, lookup and refit gains, uncertainty and calibrated results. Use the [state explorer](assets/features/categories/states.html) for the underlying distributions. The first four blocks use the same codes across days within a fold. Unexpected or unsupported combinations need a fallback at inference.

<details>
<summary>Definitions, hypotheses, construction and encoding for the five blocks</summary>

Write $s$ for the auction flag, $u=I/(I+M)$ for imbalance size over imbalance plus matched size, $R=\Delta_{10}(su)$ and $P=(B-A)/(B+A)$ for pressure from bid and ask sizes. Use $D_h(x)$ for below $-h$, inside $[-h,h]$, or above $h$. $D_0$ distinguishes negative, zero and positive. $\times$ means the **joint category**, so direction is preserved. Each block uses just the primary definitions below.

| Block | Feature | Definition and hypothesis |
| --- | --- | --- |
| Auction | `clock_side` | Phase at cuts 240, 300, 480 seconds × $s$, with equality starting the new phase. Imbalance may have different implications around publication. |
| | `share_side` | $s$ × $u=0$, $0<u\le0.20$, or $u>0.20$. Outstanding interest relative to paired volume may matter more than notional. |
| | `match_step` | $D_0(\Delta_{10}\log(1+M))\times D_0(R)$. A revision during new matching may differ from one with unchanged matching. Neither identifies individual orders. |
| | `side_switch` | $s_{t-10}\times s_t$. A flip, entry and exit imply different changes in demand. |
| | `side_age` | $s$ × consecutive same-side readings in 1, 2–3, 4+. A persistent imbalance may already be priced. |
| Book | `ref_touch` | Reference below bid, on bid, inside, on ask or above ask. Pinning may distinguish constrained prices from interior discovery. |
| | `quote_pair` | $D_0(\Delta_{10}bid)\times D_0(\Delta_{10}ask)$ using quote prices. Separate synchronized repricing from one-sided moves. |
| | `depth_pair` | $D_{\log 2}(L_B)\times D_{\log 2}(L_A)$ for stock-relative bid and ask sizes. Contrast one-sided queue depletion with a thin book. |
| | `pressure_side` | $D_{0.60}(P)\times s$. Test whether the book supports or opposes auction demand. |
| | `wap_step` | $D_1(10^4\log(W_t/W_{t-10}))$. Small WAP changes may be queue noise. |
| Release | `publication` | Before 300, then presence of near × presence of far. Scheduled absence and late data gaps have different interpretations. |
| | `near_touch` | Apply the reference position rule to near. The indicative price may clear outside the displayed spread. |
| | `far_tail` | $D_{1000}(10^4(F/W-1))$. An extreme far price may identify uncertainty without forecasting its direction. |
| | `indicative_pair` | $D_0(N-W)\times D_0(F-N)$ for near $N$ and far $F$. Test extension versus reversal of the indicative gap. |
| Context | `stock_style` | Training tertiles of typical log depth × typical absolute 10-second WAP return by stock and phase. Test shared liquidity and noise regimes. |
| | `match_band` | $D_{\log 2}(L_M)$ for matched size. Compare participation to the stock's usual clock profile. |
| | `rank_side` | $D_{0.8}(2(r-1)/(m-1)-1)\times s$ for average rank $r$ among $m\ge30$ current finite revisions. This isolates roughly the outer deciles, subject to ties. |
| | `breadth_flow` | $D_{0.1}(\mathrm{mean}_j\,\mathrm{sign}(R_j))\times D_0(R)$ within the same snapshot. Is the change widespread or isolated? |
| | `flow_age` | $D_0(R)$ × 1, 2–3, 4+ consecutive readings of that sign. A continuing revision may differ from a first impulse. |
| Partition | `cluster_6` | Nearest of six training k-means centroids. Test recurring combinations of pressure, price position, liquidity and recent moves. |
| | `leaf_3` | Terminal node of a depth-three regression tree on $\mathrm{sign}(y)$ with at least 5,000 training rows per leaf. Test a supervised partition of the same seven variables. |

**Construction details.** $L_X=\log(1+X)-\log(1+\mathrm{median}_{stock,second} X)$ uses the full preceding training history with a same-second fallback below 50 finite rows. Typical depth and noise use stock–phase medians of $\log(1+B+A)$ and absolute 10-second log return in bps, with phase fallback. Compute runs before sampling, restarting at a stock/day boundary, a changed state or a gap in the 10-second grid. A missing lag has its own code. Batch ranks and breadth require the synchronized live batch, including the current name.

For both learned partitions use $P$, reference displacement from midpoint in spreads clipped to ±20, $su$, $R$, log-one-plus spread in bps, $L_M$ and 10-second WAP log return in bps. Impute training medians, clip to training P1/P99, then center and scale on the training sample. Use three k-means initializations. Tree training reuses the booster training labels for split selection, so training separation is optimistic. Pass only the resulting ID. Never align leaf or cluster numbers across refits.

**Encoding.** For the constructed states, use nominal integer codes and reserve 0 for undefined. Component levels start at 0 in the order listed. Store $1+a$ or $1+ka+b$ for a pair with $k$ possible second levels. Publication uses 1 before release, then 2–5 for neither, far only, near only and both. Cluster and tree codes are fitted IDs plus one. The separate column screen uses −1000 for missing, native values for exact codes, 0/1/2 for sign and 0 for structural zero before bins 1–5. Use training-defined categories at inference. Do not target-encode current labels or sort nominal IDs by their validation medians.

</details>

### What the states add

![Paired MAE reductions for single categorical features, five blocks and the combined model across the four date windows and two release phases.](assets/features/categories/refits.png)

[Interactive comparison](assets/features/categories/refits.html) · [Refit MAE, gains and intervals](assets/features/categories/refits.csv). Unprefixed rows use 64-round LightGBM with 31 leaves. Cat rows use 2,400 depth-seven CatBoost trees on GPU, with seed shown. The paired controls have the same training rows, weights and tree settings. Subtract candidate absolute error from control error per row and average within the column. Column groups overlap. A displayed zero can mean the new category did not change any splits or the effect rounded away.

The LightGBM control scored **6.15419 bps**. Its native categorical stock identity and wide feature set differ from earlier LightGBM studies. Compare each refit with its own control. The seed-2026 CatBoost control scored **6.12409**, versus **6.13188** with the earlier compact set of 35 inputs.

| CatBoost addition | Seed | MAE | Gain | Paired 95% interval | Windows ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 2026 | 6.123837 | +0.000251 | [+0.000100, +0.000406] | 3/4 |
| Book | 2027 | 6.123848 | +0.000407 | [+0.000239, +0.000564] | 4/4 |
| Auction | 2026 | 6.123939 | +0.000148 | [−0.000021, +0.000327] | 3/4 |
| Clock × side alone | 2027 | 6.124082 | +0.000173 | [−0.000002, +0.000354] | 3/4 |
| All primary states | 2026 | 6.124270 | −0.000183 | [−0.000560, +0.000197] | 0/4 |

The seed-2027 control scored **6.124255**. Both seeds improved before and after second 300 with the book block. Together the states describe quote position, repricing, relative depth, pressure versus auction side and the recent WAP move. The experiment identifies the block as a candidate. It cannot attribute the gain to any particular member. The same cut points may also behave differently if the stock mix or feed precision changes.

| Book state | Observed levels | Smallest cell in a window | Range of median spans (bps) | Largest shift in shares |
| --- | ---: | ---: | ---: | ---: |
| `ref_touch` | 5–6 | 54 | 0.23–0.39 | 4.3% |
| `quote_pair` | 10 | 3,532 | 0.40–0.80 | 6.1% |
| `depth_pair` | 9 | 21,827 | 2.47–2.81 | 7.0% |
| `pressure_side` | 9 | 9,651 | 2.42–3.09 | 5.7% |
| `wap_step` | 4 | 5,999 | 0.70–0.81 | 5.8% |

For each window, subtract the lowest well-supported state median from the highest. The table reports the range of those four spans and the largest train-to-validation total variation distance. All 54 missing reference quotes came from a single validation day. Depth and pressure separate the target most clearly but the wide control already observes their numerical inputs.

**LightGBM favored the auction.** Its five auction states gained **0.001485 bps** in aggregate and improved every window. The four-phase `clock_side` alone gained **0.001226** [0.000467, 0.002024]. Adding the other four states to that model saved just 0.000259 [−0.000422, +0.000949]. Start with the single interaction. The book block lost 0.000245 in LightGBM despite helping CatBoost.

**Clock sensitivity.** All 12 phase × side cells had at least 3,679 validation rows per window. Removing the late boundary at 480 s (`side_horizon`) lost 0.000281 bps versus the wide control. Splitting only at 300 s (`side_release`) lost 0.000024. Crossing side with the ten one-minute buckets (`side_minute`) gained 0.001197, but the first window contributed most of the improvement and the last lost 0.000516. These follow-up refits vary the time partition while holding the side encoding fixed.

**Uncertainty.** Paired 95% intervals resample 1,999 sets of circular five-day blocks within each date window, keeping every stock and second of a day together. They condition on the fitted models. The windows share training dates and have been reused for research. The intervals omit selection across candidates, model refitting and future regime changes. The second CatBoost seed is a sensitivity check on the same rows.

### Where discretization helps and where it duplicates the model

![Standalone category lookup gains alongside incremental LightGBM gains and matched five-day block intervals for alternative thresholds and bucket counts.](assets/features/categories/sensitivity.png)

[Interactive sensitivity comparison](assets/features/categories/sensitivity.html). Each dot uses the same validation labels. The left panel subtracts lookup MAE from constant MAE. The right subtracts augmented model MAE from wide model MAE. Read the axes independently. Error bars on the right are paired block intervals.

Two examples show why the refit matters. **Five equal-width pressure bins** gained 0.000771 bps in LightGBM, with three wins and a tie. Most of that gain came from days 420–449. **Depth-four tree leaves** had the strongest standalone lookup (+0.06011) but worsened the refit in every window (−0.002285 pooled). The common model already has the inputs that produced those leaves.

<details>
<summary>Thresholds, bucket counts and lookup gains for all sensitivity tests</summary>

| Variant family | Settings in test order | Forward lookup gain in bps | Interpretation |
| --- | --- | --- | --- |
| `pressure_q3/q5/q10`, `pressure_w5` | 3, 5, 10 quantiles of $P$, then 5 equal widths | +0.03129 / +0.03642 / +0.03860 / +0.03648 | Most of the standalone signal survives coarse binning. |
| `pressure_soft/side/hard` | 0.30 / 0.60 / 0.85 | +0.03214 / +0.03304 / +0.02196 | Hard cuts increase the contrast between extremes but cover fewer rows. |
| `depth_pair`, `depth_pair_wide` | 2× / 4× | +0.02847 / +0.02901 | The smallest validation cell shrinks from 21,827 to 4,450 rows in a fold. |
| `share_small/side/large` | 10% / 20% / 40% | +0.00241 / +0.00241 / +0.00127 | A larger unpaired fraction is not a stronger signed forecast. |
| `side_age`, `side_age_long` | Last short run at 3 / 6 readings | +0.00086 / +0.00095 | The longer boundary won only three windows against the constant. |
| `wap_small/step/large` | 0.5 / 1 / 2 bps | +0.00352 / +0.00480 / +0.00627 | A larger dead band isolates more substantial moves. |
| `far_500/tail/2000` | 500 / 1,000 / 2,000 bps | −0.00014 / −0.00005 / ≈0 | The 2,000 bps rule leaves 119 validation rows without sufficient lookup support. |
| `match_band/wide`, `rank_side/outer` | 2× / 4× matched, then rank cut 0.8 / 0.9 | +0.00008 / ≈0 / +0.00284 / +0.00215 | Matched size looks more useful for scale. Restricting revisions to roughly 5% in each tail loses coverage. |
| `cluster_6/12`, `leaf_3/4` | 6 / 12 clusters, then depths 3 / 4 | +0.02486 / +0.02394 / +0.04928 / +0.06011 | Leaf splits explicitly seek sign separation. A good lookup can still duplicate the continuous model. |

</details>

**The missing-price exception.** After release, 7,623 near-only observations had an **8.59%** rate of moves beyond ±20 bps, against **2.46%** over 592,327 rows with both prices. Their signed medians changed sign across windows. The 25 rows missing both prices came from **one day**. Keep the publication flag for monitoring coverage and tail risk. A directional lookup would lean on very little independent evidence.

### Can a category correct the forecast?

For each split, use the earlier 90-day model to predict the next 30 days of training history. Learn category cuts and partitions on the 90 days and use the same codes for calibration and testing. For calibration residual $e=y-\hat y$, add the following amount to the full training refit's forecast when state $c$ occurs. Unseen states get zero.

$$
\delta_c=0.25\,\frac{n_c}{n_c+5000}
\left(\operatorname{median}(e\mid c)-\operatorname{median}(e)\right).
$$

Here $n_c$ counts calibration rows. The step and shrinkage are conservative choices for this test. The control uses exactly the same correction on deciles of the earlier model's calibration forecasts. Freeze those boundaries for the outer forecasts. This asks whether a category improves on simply correcting small or large predictions.

| Partition | Gain vs unadjusted LightGBM | Gain vs forecast deciles | Paired 95% interval vs deciles |
| --- | ---: | ---: | ---: |
| Forecast deciles | +0.000510 | 0 | — |
| `cluster_12` | +0.000498 | −0.000012 | [−0.000160, +0.000135] |
| `leaf_4` | +0.000498 | −0.000012 | [−0.000147, +0.000127] |
| `share_small` | +0.000406 | −0.000104 | [−0.000320, +0.000111] |
| `side_age_long` | +0.000401 | −0.000109 | [−0.000257, +0.000039] |

**None of the 326 tested partitions beat forecast deciles on pooled MAE using this correction.** Even a gain in every window can reflect general miscalibration. The richest latent partitions came close. Their identities depend on the fit and the extra mapping must be kept synchronized. These are competing corrections, so this test leaves open whether a state could help *within* a forecast bin. [Full calibration results](assets/features/categories/calibration.csv)

### A targeted test of side transitions

![Validation frequency, median return and median LightGBM residual by previous and current auction side in each forward window.](assets/features/categories/states.png)

[Explore all 39 state variants](assets/features/categories/states.html). Group validation rows by window and state. Divide the count by all rows in the window for the top panel. Plot medians of $y$ and $y-\hat y$ below. Flat means neutral. Each color denotes one window. Hover for support, target P10/P90 and tail rate. For learned IDs inspect each color separately because cluster or leaf numbers can change meaning between fits.

The **5,990 sell-to-buy** and **5,724 buy-to-sell** flips had opposite signed median residuals in all four windows. On days 420–449 the two target medians were **+1.27 and −1.01 bps**, with residual medians **+0.57 and −0.27**. These events cover only 0.89% of rows. Exits to neutral were more frequent and offered a cleaner follow-up test.

**Post hoc experiment.** Freeze each numerical control. On a selected event add $\lambda\,\mathrm{sign}(s_t-s_{t-10})$ to the prediction. Skip missing lags and all other rows. An exit from sell gets $+\lambda$, an exit from buy gets $-\lambda$. This is a signed categorical correction. Its effect can differ from appending a ten-level feature and retraining.

| Event at $\lambda=0.25$ bps | Rows | LightGBM gain | CatBoost gain | CatBoost windows ahead |
| --- | ---: | ---: | ---: | ---: |
| Direct reversal, $s_t s_{t-10}<0$ | 11,714 | +0.000153 | +0.000080 | 4/4 |
| Entry from neutral | 24,692 | +0.000055 | −0.000017 | 1/4 |
| Exit to neutral | 30,369 | +0.000292 | +0.000178 | 4/4 |
| Any of the three | 66,775 | +0.000499 | +0.000241 | 3/4 |

![Effect of changing transition correction size across four types of side changes and two models.](assets/features/categories/transitions.png)

[Interactive correction plot](assets/features/categories/transitions.html) · [Event counts, paired intervals and phase gains](assets/features/categories/transitions.csv). The horizontal axis is $\lambda$ in bps. The vertical axis multiplies mean paired gain over **all rows** by 1,000. Lines connect tested settings only.

Exits at 0.25 bps gained **0.00772 bps per affected CatBoost row**, improved **81 of 120 days**, and gave an all-row interval of **[+0.000111, +0.000251] bps**. At 0.5 the last window lost ground. At 1.0 the pooled effect reversed. The flip result at 0.25 depends heavily on the first window. We selected this question after seeing the residuals, so these estimates need fresh dates before use.

### Categorical feature priorities

| Priority | Recommendation | Decision rule |
| --- | --- | --- |
| High conviction | Retain the existing stock category, auction clock and explicit availability handling. No new category has cleared a fresh-date test. | Preserve the continuous inputs as the reference. A forward lookup, a refit and an error correction answer different questions. |
| Promising | **1.** The five book categories together in CatBoost. **2.** Four-phase `clock_side` in LightGBM. **3.** A 0.25 bps correction on exits to neutral. | Freeze the definitions and compare paired forward errors on new days. Remove one book state at a time. For the exit correction include both forecast-only calibration and the unadjusted control. Check early and late separately. |
| Exploratory | Five equal-width pressure bins, direct flips, the 12-cluster partition, depth-four leaves for error correction and long side persistence. | Require adequate event counts and day coverage. Re-estimate mappings with the model and compare against forecast deciles. |
| Reject for now | Blanket addition of all 21 states, standalone stock target lookups, far-tail direction and one-bp transition corrections. | The combined block hurt CatBoost in all four windows. Some states isolate risk, duplicate existing inputs or lose support at extreme cuts. Retain raw information. |

### Reproduce the categorical study

From the repository root with `data/raw/train.csv` available, run the following. Skip the first command if the [wide dataset](../../data/README.md) is current. The CatBoost commands reproduce the GPU setup. CPU results can differ. Exact GPU reruns can also vary slightly.

```powershell
uv run --locked --group eda --group catboost python -m analysis.optiver_catboost --build-only
uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories build
uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories lightgbm
uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories lightgbm --threads 4 --run-name clock --variants side_release side_horizon side_minute
uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories catboost --device GPU --threads 4
uv run --locked --group eda --group catboost python -m analysis.feature_eda_categories catboost --cat-seed 2027 --device GPU --threads 4 --variants book clock_side
uv run --locked --group eda --group catboost python -m analysis.category_profiles
uv run --locked --group eda --group catboost python -m analysis.category_calibration
uv run --locked --group eda --group catboost python -m analysis.category_transitions
uv run --locked --group eda --group catboost python -m analysis.category_charts
```

[State construction](../../analysis/auction_states.py) · [Matched refits](../../analysis/feature_eda_categories.py) · [Profiles](../../analysis/category_profiles.py) · [Calibration](../../analysis/category_calibration.py) · [Transitions](../../analysis/category_transitions.py) · [Charts](../../analysis/category_charts.py)

Local `artifacts/feature-eda-categories/` contains one keyed state table per fold, control predictions and daily loss sums. Join state tables to the corresponding wide fold by stock, date and second. Use `split` to check alignment.

In the screen CSV, `tv` is half the sum of absolute changes in category shares between training and validation, `unsupported` counts rows falling back to the global median, and `med_range` spans validation medians with at least 1,000 validation and 50 training rows. In the cell ledger, `saved` sums paired absolute-error reductions for the lookup. Below 50 rows on either side, that side's outcome summaries are blank. Counts and overall scores still include every validation row.
