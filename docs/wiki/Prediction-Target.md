# Prediction target: y

[← Project overview](Home.md) · [Competition and data](Competition-and-Data.md) · [Synthetic index weights](Synthetic-Index-Weights.md) · [Learning features from the target](Target-Informed-Feature-Engineering.md)

**Predict each stock's next 60-second return minus the synthetic index's return, in basis points.**

[Outliers and robust learning](Outliers-and-Robust-Learning.md#target-extremes) examines tail clustering, label checks, target clipping and robust training losses.

These plots describe **observed training labels**. A label, written `y`, is what
subsequently happened. A prediction, written `y_hat`, is a model's guess.

Read in order: [dataset rows](#what-a-row-represents) · [glossary](#glossary) ·
[plots and pseudocode](#target-eda) ·
[22 research questions](#22-quantitative-questions-about-the-target) ·
[Target transforms and training weights](#target-transforms-and-training-weights).

## What a row represents

One row is **one stock, on one trading day, at one observation time**. The dataset
combines regular order-book quotes and closing-auction updates.

| Row component | Meaning |
| --- | --- |
| `stock_id` | Anonymous stock identifier; the company name is not supplied |
| `date_id` | Anonymous trading-day identifier, in chronological order |
| `seconds_in_bucket` | Seconds since the start of the observed closing window |
| Market and auction features | Quotes, sizes, imbalance, matching amounts, and indicative prices observed then |
| `target` | The stock's realized relative return over the following 60 seconds |
| `time_id`, `row_id` | Timestamp identifier and unique row identifier |

For an illustrative key `(stock=17, day=42, second=270)`, the row's features describe
that stock at second 270; its label describes the relative move from second 270 to 330.
Different stocks can be observed at the same second. Some stocks are missing from some snapshots.

### Where the closing auction fits

The **closing auction** collects eligible buy and sell orders and executes matched
orders together at one closing price. Nasdaq chooses a price that maximizes the
number of shares matched, subject to its auction rules. It is a trading process;
a **price move** is a change in price over time.
[Nasdaq's Closing Cross explanation](https://www.nasdaqtrader.com/content/productsservices/Trading/ClosingCrossfaq.pdf)
describes the process.

This dataset observes the final buildup to the close. On a normal trading day:

| Elapsed seconds | New York time | Meaning |
| ---: | --- | --- |
| 0 | 3:50 p.m. | First snapshot in the observed window |
| 270 | 3:54:30 p.m. | Its target looks ahead to 3:55:30 p.m. |
| 540 | 3:59 p.m. | Last snapshot; its target looks ahead to the close |
| 600 | 4:00 p.m. | Closing auction executes; no input snapshot at second 600 |

Closing-auction orders can arrive earlier than this window. The opening auction
is a separate event. Our rows are sampled every 10 seconds; that is the dataset's
sampling interval, not a claim about every update published by the exchange.

## Glossary

### Market and target terms

| Term | Plain-language meaning |
| --- | --- |
| Order / order book | An instruction to buy or sell; the book records outstanding interest |
| Bid / ask | The best available buying / selling quote in the regular book |
| Matched amount | Buy and sell interest that can be paired at the current reference price |
| Imbalance | Interest left unmatched at that price, on the buy or sell side |
| Indicative price | An estimate of where the auction would clear using the currently available orders |
| WAP | Weighted average price derived from the best bid, ask, and their sizes; formula below |
| Return | Proportional price change over an interval: `later_price / current_price - 1` |
| Synthetic index | Optiver's custom weighted stock benchmark used to define the label |
| Relative return | Stock return minus the index's return over the same interval |
| Basis point, bp / bps | `0.01%` of return; 100 bps = 1% |
| Target / label, `y` | The observed 60-second relative return we want the model to predict |
| Forecast horizon | How far ahead the label looks: 60 seconds from each observation |

Price fields are normalized relative to the stock's WAP at the start of the window.
For example, `wap = 1.0` does not mean the stock costs $1. Size fields are dollar
notional amounts. The EDA below uses the supplied `target` without rescaling it.
See [Kaggle's field and target definitions](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data).

### Statistical and plotting terms

| Term | How to read it here |
| --- | --- |
| EDA | Exploratory data analysis: summarize and inspect the data before modeling |
| Finite / NaN | A usable numerical label / a missing numerical value; missing labels are excluded |
| Group / pool | Collect rows sharing a key, then compute a statistic over those rows |
| Mean | Sum of signed values divided by their count; positive and negative values can cancel |
| Median | The middle value after sorting; also the 50th percentile |
| Percentile / quantile | A position in sorted values; the 90th percentile has about 90% of values below it |
| Percentile band | The shaded interval between two percentiles of historical outcomes |
| Absolute value, `abs(y)` | Magnitude with the sign removed: `abs(-7) = 7` |
| Mean absolute target | Average of `abs(y)`; for labels `[-3, 1, 2]`, it is `(3 + 1 + 2) / 3 = 2` |
| Standard deviation | A measure of dispersion around the mean; the summary uses the sample formula with denominator `N - 1` |
| Histogram / bin | Counts or percentages of observations inside target intervals, shown as bars |
| Tail / threshold | Unusually large outcomes / the cutoff used to count them, such as `abs(y) > 20` |
| Logarithmic axis | Equal visual spacing represents equal ratios, such as 1 to 10 and 10 to 100 |
| Heatmap | A grid whose cell colors encode numerical values using the color scale |
| Lag | Elapsed time separating two observations of the same stock within the same day |
| Pearson correlation | Linear association from -1 to +1; zero means no linear association, not necessarily independence |
| Overlapping labels | Two forecast intervals share future time, so their outcomes can be related |
| MAE | Mean absolute prediction error: average `abs(observed_target - prediction)` |

Here, `N` means the number of observations used in a calculation. For grouped plots,
it is the number in that group; for correlation bars, it is the number of matched pairs.

## Target definition and units

```math
y_{i,t} = 10{,}000\left(
\frac{P_{i,t+60}}{P_{i,t}}
- \frac{I_{t+60}}{I_t}
\right)
```

`P`: stock WAP. `I`: Optiver's custom index. `t`: current observation time.
Subtracting the two simple returns gives the same formula: the two `-1` terms cancel.
The supplied label is already in bps; do not multiply it by 10,000 again.

| Stock return | Index return | Target | Interpretation |
| ---: | ---: | ---: | --- |
| +0.12% | +0.05% | +7 bps | Outperformed |
| −0.02% | −0.10% | +8 bps | Outperformed despite falling |
| +0.03% | +0.07% | −4 bps | Underperformed despite rising |
| +0.05% | +0.05% | 0 bps | Matched the index |

A positive target means outperformance, including cases where both prices fell.
A zero target means the stock matched the index; both may still have moved substantially.

## Target EDA

<!-- TARGET_EDA_START -->

Data: **5,237,980 rows · 200 stocks · 481 trading days**.
We use **5,237,892 finite targets**; **88 missing/non-finite targets** are excluded.

### Shared preparation and weighting

Only four columns are needed: `stock_id`, `date_id`, `seconds_in_bucket`, and `target`.
Row summaries weight each retained row equally; correlations weight each matched pair equally.
There is no sampling, volume weighting, or target rescaling.
Missing observations are left missing; an observed zero target is kept.

```text
READ the four columns from the official train.csv
REQUIRE non-missing stock, day, and timestamp keys
REQUIRE each (stock_id, date_id, seconds_in_bucket) key to be unique
KEEP rows whose target is a finite number
N = number of retained rows

PERCENTILE(values, p):
    SORT values from smallest to largest
    position = (count(values) - 1) * p / 100  # Position counting from zero
    RETURN the value at that position, interpolating between neighbors if fractional
```

Percentiles use linear interpolation: for `[0, 10]`, the 25th percentile is `2.5`.
The analysis describes the training data; it is not an evaluation on unseen data.

| Statistic over all retained targets | bps |
| --- | ---: |
| Mean | -0.048 |
| Median | -0.060 |
| Sample standard deviation | 9.453 |
| 1st / 99th percentile | -25.65 / 25.99 |
| Minimum / maximum | -385.29 / 446.07 |
| Mean absolute target = zero-prediction MAE | 6.408 |

### 1. Distribution and tails: how common are different outcomes?

![Target distribution and tail probabilities](assets/target/distribution.png)

**Left panel: histogram.** The x-axis is the signed target in bps. Each bar's height
is the percentage of **all N retained labels** falling inside that bar's target interval.
Bars near zero represent small relative moves; the left and right sides represent
underperformance and outperformance.

The displayed range runs from the 0.5th to the 99.5th percentile. Roughly 1% of
extreme labels are outside this panel, so its bars sum to about 99%, not 100%.
Those labels remain in all other calculations.

**Right panel: tail probability.** At an x-value of 20 bps, the y-value answers:
"What percentage of rows have a target above +20 or below -20 bps?"
Here it is **4.19%**. Both axes are logarithmic: equal spacing represents
equal multiplication, such as 1 to 10 and 10 to 100. Zero probabilities cannot appear
on a log axis and are omitted.

```text
targets = all retained target values
low, high = percentile(targets, 0.5), percentile(targets, 99.5)
MAKE 100 equal-width histogram bins between low and high
FOR each bin:
    bar_x = bin midpoint
    bar_y = 100 * count(targets inside bin) / N
    # Bins include the left edge; only the last bin also includes its right edge.

thresholds = 100 logarithmically spaced values from 0.1 to max(abs(targets))
FOR each threshold h:
    tail_percent = 100 * count(abs(target) > h) / N
    IF tail_percent > 0: PLOT (h, tail_percent)
DISPLAY both tail-plot axes on logarithmic scales
```

**Interpretation:** most outcomes are small, but unusually large relative moves occur.
This describes relative returns, not trading volume or the stock's absolute price direction.

### 2. Auction time: does the outcome distribution change before the close?

![Target quantiles and magnitude by auction time](assets/target/by-time.png)

**Each x-position pools every stock and trading day observed at the same elapsed second.**
There are 95,232-95,235 valid rows per position. The lines connect
these time-group summaries; they do not follow one stock through one day.

| Element | What it shows |
| --- | --- |
| X-axis | Seconds since the start of the observed closing window |
| Upper blue line | Median signed target in that time group |
| Upper shaded band | 10th-90th percentiles: the middle 80% of historical outcomes |
| Lower orange line | Mean absolute target in that time group, in bps |

A wider band means greater dispersion. A higher orange line means larger relative
moves on average, regardless of sign. The shaded band is an outcome range, not a
measure of uncertainty in the estimated median.

```text
FOR each distinct seconds_in_bucket value s, in increasing order:
    group = all retained rows with seconds_in_bucket == s
    blue_line[s] = median(group.target)
    band_bottom[s] = percentile(group.target, 10)
    band_top[s] = percentile(group.target, 90)
    orange_line[s] = mean(abs(group.target))
PLOT median and percentile band in the upper panel
PLOT mean absolute target in the lower panel
```

**Worked point at 270 seconds:** 95,234 rows; median
**-0.34 bps**; middle 80% **-14.89 to 14.33 bps**;
mean absolute target **9.49 bps**. Each label describes the following
60 seconds, so this point concerns **270 to 330 seconds**.

The largest mean absolute target is **9.49 bps at 270 seconds**.
This is an observed timing pattern; the chart does not establish its cause.

### 3. Trading day: does the target's scale change across sessions?

![Target quantiles and magnitude by trading day](assets/target/by-day.png)

**Each x-position pools all stocks and auction timestamps within one trading day.**
The x-axis is the anonymous, sequential `date_id`; it is not a calendar date.
Groups contain 10,505-11,000 valid rows.

The blue median, shaded 10th-90th percentile band, and orange mean absolute target
have the same definitions as the auction-time plot. Every label still covers its
own next 60 seconds; the chart does not show a stock's full-day return.

```text
FOR each distinct date_id d, in increasing order:
    group = all retained rows with date_id == d
    blue_line[d] = median(group.target)
    band_bottom[d] = percentile(group.target, 10)
    band_top[d] = percentile(group.target, 90)
    orange_line[d] = mean(abs(group.target))
PLOT median and percentile band in the upper panel
PLOT mean absolute target in the lower panel
```

**Interpretation:** daily mean absolute targets range from **4.43 to
13.57 bps**. Some sessions have much larger relative moves. Validation
should cover multiple later days rather than assume one period represents every session.

### 4. Stock and auction time: where are relative moves larger?

![Mean absolute target by stock and auction time](assets/target/stock-time.png)

The x-axis is elapsed auction seconds; the y-axis is anonymous `stock_id`.
**Each cell averages absolute targets for one stock at one elapsed second across days.**
Read its value from the color scale: yellow indicates larger mean absolute targets;
dark blue indicates smaller ones. Color encodes magnitude, not buying/selling direction.
Neighboring stock IDs do not imply similar companies or sectors.

```text
FOR each observed (stock_id k, seconds_in_bucket s) combination:
    group = all retained rows with stock_id == k AND seconds_in_bucket == s
    cell[k, s] = mean(abs(group.target))
ARRANGE stocks in ascending ID order and seconds in ascending numeric order
COLOR each cell according to its value in bps
LEAVE combinations with no valid observations blank; do not fill them with zero
```

**Interpretation:** horizontal bright areas identify stocks with larger relative
moves; vertical bright areas identify times shared by many stocks. Each cell mixes
multiple sessions, so it does not describe a single day's path.

### 5. Serial dependence: how similar are targets separated in time?

![Target correlation at exact time lags](assets/target/lag-correlation.png)

The x-axis lists elapsed-time lags in seconds; bars are equally spaced categories.
The y-axis is **Pearson correlation**, a unitless measure of linear association from
-1 to +1. Positive values mean larger signed targets tend to accompany larger earlier
targets. Negative values indicate the opposite association. Values near zero mean
little linear association; they do not prove independence.

For each lag, we match observations from the **same stock and same day** at times
exactly that many seconds apart. One correlation is calculated across all matched
pairs. Pair counts vary with lag and are available in the interactive hover and summary JSON.

```text
FOR lag L in [10, 20, 30, 60, 120, 300] seconds:
    pairs = []
    FOR each retained row (stock k, day d, time t, target current):
        FIND a retained row with key (k, d, t - L)
        IF it exists: APPEND (current, earlier.target) to pairs
    x, z = current targets, earlier targets from the matched pairs
    dx, dz = x - mean(x), z - mean(z)
    denominator = sqrt(sum(dx * dx) * sum(dz * dz))
    IF fewer than 2 pairs OR denominator == 0: bar[L] = undefined
    ELSE: bar[L] = sum(dx * dz) / denominator
PLOT one bar per lag, with the number of matched pairs in hover text
```

**Interpretation:** correlation is **0.776 at 10 seconds** and
**-0.063 at 60 seconds**. Adjacent labels share much of their forecast window: `y(t)` covers
`t` to `t+60`, while `y(t+10)` covers `t+10` to `t+70`.

This is a descriptive relationship, not a measured forecasting advantage. A prior
row's label can still depend on future prices; feature construction must match the
API's actual label availability. No pairs cross stocks or trading days, and a missing
snapshot is never treated as if it were the previous 10-second observation.

[Interactive report — download HTML and open](assets/target/target-eda.html) ·
[Counts, correlations, and exact data fingerprint](assets/target/summary.json) ·
[Calculation source](../../analysis/target_eda.py)

GitHub displays PNG previews. Open the HTML report for hover values and zoom.

<!-- TARGET_EDA_END -->

## WAP and scoring

WAP uses the best quotes in the regular, non-auction book, weighted by opposite-side sizes:

```math
WAP = \frac{p_b s_a + p_a s_b}{s_b+s_a}
```

`p_b` and `p_a` are the best bid and ask prices; `s_b` and `s_a` are their sizes.
The weights use the opposite side's size. This quote-based WAP is different from
an average of executed trade prices or the auction's eventual closing price.

Lower mean absolute error is better; the score is also in bps:

```math
MAE = \frac{1}{N}\sum_{j=1}^{N}|y_j - \hat y_j|
```

Predicting zero means “match the index's return.” Its MAE equals mean `|target|`.
Consequently, the orange lines also show the error a constant zero prediction would
make within each group. These are descriptive training-data baselines, not model
validation scores. For an observed target of 7 and a prediction of 4, the error is 3 bps.

## Modeling implications

- Use the supplied `target`. Missing labels are not zero.
- Hold out complete later days; nearby 60-second label windows overlap.
- A lagged target can still depend on future prices. Match the API's actual label availability.
- Preserve row order and the bps scale during inference.

<!-- TARGET_QUESTIONS_START -->

## 22 quantitative questions about the target

The descriptive questions use the official training file. We exclude invalid values
only from calculations that need those fields. The prediction questions hold out days
300-359, 360-419, and 420-480 in order. Each model learns from earlier days.
The fixed LightGBM experiments use 90 trees and a seeded 20% sample of earlier rows.
The median baselines use all earlier rows, and every experiment scores all eligible
later rows. These are exploratory validation periods within the competition training file.

A **markout** is the change from a quote to a later reference price. A **Brier score**
is the average squared error of a predicted event probability. A **bootstrap** repeats
an estimate on resampled observations to show how much it varies.

[Interactive figures (download and open in a browser)](assets/target/questions/index.html) ·
[Analysis entry point](../../analysis/target_questions.py)

### 1. Are labels aligned to 60 seconds?

**Yes, where the later WAP is visible.** Across 4,571,136 common rows, the implied index return differs from its timestamp median by **0.0040 bps** on average at 60 seconds, versus 2.71 at 50 and 2.70 at 70. The 60-second 99th percentile error is 0.0119 bps. The CSV ends at second 540, so later endpoints fall outside this check.

![Are labels aligned to 60 seconds?](assets/target/questions/q01.png)

```text
Join the same stock and day at t+50, t+60 and t+70; keep only common valid starts.
For each horizon, implied index return = 10,000 * (later WAP / WAP - 1) - target.
Within each day and second, subtract the cross-stock median.
Plot mean absolute disagreement across rows.
```

### 2. Where are targets missing?

**88 labels (0.0017%)** are missing across 4 stocks and 4 days. The largest stock count is 55 (ID 158). The largest day count is 55 (day 388). The busiest missing-label time is second 0 with 4 missing.

![Where are targets missing?](assets/target/questions/q02.png)

```text
Flag blank, NaN or infinite targets before filtering.
Count flagged rows by stock ID, trading day and auction second.
Plot flagged counts per second; divide the overall count by all rows for the rate.
```

### 3. How much movement comes from rare extremes?

The largest **1% contribute 7.0%** of total absolute target. The largest **5% contribute 21.6%**. These shares also describe where the error of a constant zero prediction comes from.

![How much movement comes from rare extremes?](assets/target/questions/q03.png)

```text
Sort absolute targets from largest to smallest.
For each p, sum the largest ceil(p * N) magnitudes.
Divide by the sum over all rows and plot the cumulative share.
```

### 4. Is directional bias persistent?

Typical-day medians by second range from **-0.37 to +0.18 bps**. Across stocks, early versus late typical-day medians have correlation **-0.06** for 199 IDs present in both halves. Day-bootstrap intervals exclude zero for 39/200 stocks before adjustment for testing many stocks. The right panel shows how well stock bias repeats.

![Is directional bias persistent?](assets/target/questions/q04.png)

```text
Take the median signed target within each day and stock, or day and second.
Use the median of those daily medians to give days equal weight.
Resample whole days 400 times for pointwise 95% intervals.
Compare stock medians in the earlier and later halves of the calendar.
```

### 5. Is the 250-270 second bump widespread?

Mean absolute target rises on **478/481 days** and for **200/200 stocks** when comparing seconds 240-270 with 180-210. Median increases are +3.13 bps per day and +3.24 bps per stock. Each histogram is normalized separately.

![Is the 250-270 second bump widespread?](assets/target/questions/q05.png)

```text
Within each day and, separately, each stock, average |target| in both windows.
Subtract the earlier average from the bump average.
Count positive differences and plot each distribution as percentages.
```

### 6. Does the bump align with auction repricing?

**The timing is consistent with repricing around 3:55 p.m.** Trailing 10-second stock WAP moves rise from 3.00 bps at second 270 to 5.32 at 310. The mean 10-second change in signed unmatched share is 2.7 percentage points at 270 and 13.2 at 300. The near indicative price appears at 300. Targets stamped 250-270 already span that transition because they look 60 seconds ahead. The two lines use different horizons and only the target subtracts the index. This event study establishes timing and cannot isolate the effect of the release from simultaneous order flow. [Nasdaq auction timeline](https://www.nasdaqtrader.com/content/productsservices/Trading/ClosingCrossfaq.pdf)

![Does the bump align with auction repricing?](assets/target/questions/q06.png)

```text
For each second, compute mean |forward 60-second target|.
Join the same stock and day at t-10 and compute mean |10,000 * (WAP_t / WAP_t-10 - 1)|.
At 270 and 300, also average absolute 10-second changes in signed unmatched share.
On the right axis plot the percentage of rows with a finite near price.
Mark second 300, the transition to full imbalance information.
```

### 7. Which stocks have larger or heavier tails?

Median absolute target ranges from **2.60 to 9.89 bps** across stocks. Their 99th percentiles range from 14.94 to 87.87 bps. The largest 99th percentile belongs to stock ID 82. Color measures the frequency of moves over 20 bps. Tail-size rankings before and after day 240 have Spearman rank correlation **0.90** over 199 shared stocks. This measures whether large tails tend to recur in the same names.

![Which stocks have larger or heavier tails?](assets/target/questions/q07.png)

```text
Group finite targets by stock and take their absolute values.
For each stock compute the median, 99th percentile, and share greater than 20 bps.
Repeat the tail percentile before and after day 240 and correlate the stock rankings.
Plot one point per stock and color it by that tail share.
```

### 8. Does auction imbalance predict direction?

In the largest imbalance group, median target is **-0.16 bps for sells** and **+0.09 bps for buys**. The positive-target rates are 49.1% and 50.4%, respectively. These pooled associations motivate a later-day test of predictive value.

![Does auction imbalance predict direction?](assets/target/questions/q08.png)

```text
imbalance share = unmatched dollars / (unmatched + matched dollars).
Bin shares at 10%, 30%, and 60%; split by buy or sell flag and keep a neutral group.
Plot median signed target and percentage of targets above zero in each group.
```

### 9. Does unmatched interest matter more in a thin book?

At 60-100% unmatched share, the target aligned to the auction side averages **+0.30 bps in thinner books** and **+0.52 bps in deeper books**. Positive values point in the direction of the imbalance. The comparison pairs the same stock, second, and imbalance-size bucket.

![Does unmatched interest matter more in a thin book?](assets/target/questions/q09.png)

```text
Within stock and second, split bid_size + ask_size at its median.
Compute mean(target * auction side) per stock, second, size bucket and depth group.
Keep strata with both depth groups. Weight each stratum by its smaller group count.
Plot the weighted thinner and deeper means for each imbalance-size bucket.
```

### 10. Are buying and selling imbalances symmetric?

For the largest size bucket, matched-stratum medians average **+0.09 bps for buys** and **+0.18 bps for sign-reversed sells**, a buy-minus-sell difference of -0.09 bps. The chart compares sides at the same stock, second, and normalized size bucket.

![Are buying and selling imbalances symmetric?](assets/target/questions/q10.png)

```text
Within each stock, second and size bucket, calculate median(y) for buys
and median(-y) for sells. Keep strata with at least 10 rows on each side.
Average the paired medians with weights equal to the smaller side's count.
```

### 11. What if auction and regular-book pressure disagree?

When both sides point the same way, the median side-aligned target is **-0.53 bps**, versus **+0.89 bps** when they oppose. The target follows the auction side in 46.6% versus 55.6% of cases. These are pooled comparisons.

![What if auction and regular-book pressure disagree?](assets/target/questions/q11.png)

```text
Book pressure = (bid size - ask size) / (bid size + ask size).
Keep rows with nonzero auction side and book pressure.
Split on whether their signs match; summarize target * auction side.
```

### 12. Do indicative prices add information beyond WAP?

On the same 891,923 rows with all three price gaps visible, adding reference, near and far gaps changes MAE from **5.3701 to 5.3539 bps**. Both models already use WAP, book pressure, spread, depth, and matched and unmatched auction information. This measures the three gaps' joint contribution.

![Do indicative prices add information beyond WAP?](assets/target/questions/q12.png)

```text
Keep rows with valid reference, near and far gap values for both fits.
For each fold, train the same LightGBM model with and without the three WAP gaps.
For each gap use 10,000 * (indicative or reference price / current WAP - 1).
Score both models on the identical later rows.
Plot the MAE reduction relative to the model without the three gaps.
```

### 13. Do wide spreads or shallow books precede larger moves?

From narrowest to widest spread quartile, the tail rate changes from **3.1% to 6.1%** and mean absolute target from 5.81 to 7.38 bps. From shallowest to deepest, the tail rate changes from **4.3% to 4.4%** and mean absolute target from 6.51 to 6.44 bps. Rank each measure separately. Tied values share a rank.

![Do wide spreads or shallow books precede larger moves?](assets/target/questions/q13.png)

```text
Compute spread in bps of the midpoint and depth as bid plus ask dollars.
Within each stock and second, rank each measure across days and assign quartiles.
Pool rows by quartile and compute mean |y| and the share with |y| > 20 bps.
```

### 14. Do recent changes add value beyond current levels?

Adding exact 30-second changes moves pooled MAE from **6.1594 to 6.1521 bps**. The comparison includes every later row. Values unavailable at the first snapshots or after gaps are marked missing.

![Do recent changes add value beyond current levels?](assets/target/questions/q14.png)

```text
Join the same stock and day at t-30.
Compute WAP return and changes in matched amount and signed unmatched share.
Train and score two otherwise identical models with and without those changes.
Plot the MAE reduction relative to the current-level model.
```

### 15. What dependence survives non-overlapping windows?

Within a stock and day, pooled correlation is **+0.776 at 10 s**, **-0.063 at 60 s**, and +0.003 at 120 s. Windows at 60 seconds share an endpoint and their return intervals do not overlap. The slight reversal at 60 seconds is descriptive. These target lags are diagnostics and actual label availability is governed by the competition API.

![What dependence survives non-overlapping windows?](assets/target/questions/q15.png)

```text
For each lag, join the same stock and day at t and t-lag.
Keep pairs with two finite targets. Compute Pearson correlation across all pairs.
Compare overlapping lags (10-30 s) with lags of 60 s or longer.
```

### 16. How much common movement remains after index subtraction?

Across 19,900 stock pairs, the median same-timestamp correlation is **+0.006**. Both stocks exceed 20 bps in magnitude on **0.32%** of paired snapshots on average, versus 0.18% using the product of each pair's marginal rates. Near-zero signed correlation can coexist with simultaneous large moves.

![How much common movement remains after index subtraction?](assets/target/questions/q16.png)

```text
For each stock pair, match finite targets at the same day and second.
Compute Pearson correlation; plot the distribution across stock pairs.
Compare the observed joint tail rate with the product of the two marginal tail rates.
Average those rates equally across pairs.
```

### 17. Can we predict direction, magnitude, or tails?

On nonzero targets, direction accuracy is **55.37%** versus 50.46% for the training majority sign. Magnitude MAE is **3.993** versus 4.210 bps. For `|y| > 20` bps, Brier score is **0.03419** versus 0.03725. These three scores use different units and baselines.

![Can we predict direction, magnitude, or tails?](assets/target/questions/q17.png)

```text
Use the sign of the median model for direction; compare with the majority sign.
Fit an absolute-error model to |y|; compare with the training median of |y|.
Fit a probability model for |y| > 20; compare with the training event rate.
Score direction accuracy on nonzero y, magnitude MAE, and tail Brier score.
```

### 18. Can simple baselines beat predicting zero?

**Global has the lowest pooled MAE among these baselines.** Pooled scores in bps are Zero 6.2568, Global 6.2565, Stock 6.2589, Second 6.2567, Stock by second 6.2747. Fold results show whether the margin repeats.

![Can simple baselines beat predicting zero?](assets/target/questions/q18.png)

```text
On earlier days calculate medians globally, by stock, by second, and by both.
Predict those medians on later rows; use the global median for unseen groups.
Plot zero-prediction MAE minus each median baseline's MAE. Positive means better than zero.
```

### 19. Do predictive relationships hold over time?

The full model's MAE improvement over zero is **+0.108, +0.110, +0.097 bps** in chronological order. For the single imbalance signal, the large-buy minus large-sell median target difference is +0.62, +0.67, +0.30 bps. The panels compare the strength of the combined forecast and one directly observable association across periods.

![Do predictive relationships hold over time?](assets/target/questions/q19.png)

```text
Refit the same fixed model on a seeded sample of earlier days' rows for each fold.
For each held-out period, subtract model MAE from zero-prediction MAE.
Separately subtract the sell median from the buy median for unmatched shares of 60% or more.
Positive model bars mean lower error than zero for that period.
```

### 20. Do 80% prediction intervals cover 80% of outcomes?

Pooled coverage is **79.60%**, with median width **17.40 bps**. Stock-level coverage ranges from 69.0% to 88.6%. Quantile curves cross on 0.00% of rows and are ordered before scoring. The horizontal line marks 80%.

![Do 80% prediction intervals cover 80% of outcomes?](assets/target/questions/q20.png)

```text
Train separate 10th- and 90th-percentile LightGBM models on earlier days.
Sort their endpoints, then count whether each later target falls inside.
Compare observed coverage with 80% by fold and auction phase.
```

### 21. How uncertain are results when rows are dependent?

The pooled MAE improvement is **0.1047 bps**. A five-day block bootstrap gives a **95% interval of 0.1007 to 0.1102 bps**, versus 0.1027 to 0.1066 under an independent-row approximation. Horizontal bars are intervals and the dotted line is the observed estimate. The bootstrap captures evaluation-period variation with fitted predictions held fixed.

![How uncertain are results when rows are dependent?](assets/target/questions/q21.png)

```text
Compute each later row's absolute-error difference (zero minus model).
Sum differences and row counts within day.
Resample contiguous 1-, 5-, or 10-day blocks 2,000 times and preserve each day's rows.
Divide total summed gain by summed row count per draw and take its 2.5-97.5 percentiles.
Compare with a normal interval based on the independent-row standard error.
```

### 22. Which quote conditions show the most adverse movement?

Across 4,666,368 observable quote-to-WAP comparisons, the deepest buy-side 5th percentile is **-21.00 bps** (240-290 s, spread > median). On the sell side it is **-21.67 bps** (240-290 s, spread > median). Bars show how often markouts are negative. These absolute stock-price moves assume a hypothetical execution at the quote. Estimating realized P&L requires actual fills, queue position, and costs.

![Which quote conditions show the most adverse movement?](assets/target/questions/q22.png)

```text
Join each quote to the same day and stock's WAP exactly 60 seconds later.
Buy markout = 10,000 * (later WAP / current bid - 1).
Sell markout = 10,000 * (1 - later WAP / current ask).
Group by auction stage and spread above or below the stock/second median.
Plot the share of negative markouts. Compute the fifth percentile for tail severity.
The final eligible start is second 480 because later WAP must be visible.
```

<!-- TARGET_QUESTIONS_END -->

## Target transforms and training weights

**Mild stock–phase weighting gave the lowest MAE.** The $0.25$ exponent reduced MAE from **6.1337 to 6.1328 bps** across three of four windows. Its paired five-day block interval was **[+0.0004, +0.0015] bps** on these development dates. Recency weighting also gave small gains at 60- and 120-day half-lives. The best setting in each of the three target-transform studies finished behind direct-bps L1.

All settings score the original 60-second index-relative target in **unweighted bps MAE**. The direct reference is the 64-tree LightGBM L1 model with the earlier joint feature set, 10-second signed imbalance revision, previous imbalance side and batch-relative WAP. It uses 250,000 sampled training labels from each preceding 120-day window. Every setting predicts the same **1,319,944** labeled rows over date IDs **330–359, 360–389, 390–419 and 420–449**. [Feature EDA benchmark](Feature-EDA-DeepDive.md#column-and-feature-interactions)

Positive paired gains favor the candidate. Tables report pooled MAE against the direct reference and, where applicable, a matched control with the same added inputs or residual-stage training dates. Window counts use unrounded gains. Plot whiskers show 95% paired five-day block intervals against the direct reference, conditional on the fitted models. These are development comparisons across multiple settings.

![Paired MAE gains by forward window and auction phase for all target and weight settings.](assets/target/learning/overview.png)

[Interactive forward comparison](assets/target/learning/overview.html).

### 1. Target-scale normalization

Estimate $s_i$ from the training median of $|y|$ within stock and auction phase. Blend each group median with its pooled phase median using $n/(n+500)$, with phase and global fallbacks. Bound the resulting scale between one quarter and four times the global training median, with a 0.1 bps lower bound. Compare direct-bps L1 given $s_i$ as a feature with two models on $z_i=y_i/s_i$. Both undo the transform with $\hat y_i=s_i\hat z_i$.

For the MAE-preserving fit, training row weights are proportional to $s_i$, since $s_i|z_i-\hat z_i|=|y_i-\hat y_i|$. With equal training weights on $z_i$, one bp of miss has greater influence in smaller-scale groups. Even the compensated model can learn a different function because the scale changes how leaf predictions map back to bps.

| Setting | MAE (bps) | Gain vs direct (bps) | Gain vs matched (bps) | Windows ahead |
| --- | ---: | ---: | ---: | ---: |
| Direct bps + scale input | 6.1337 | −0.0001 | — | 2/4 |
| Scale-normalized, MAE-preserving | 6.1360 | −0.0023 | −0.0023 | 0/4 |
| Scale-normalized, equal weights | 6.1344 | −0.0007 | −0.0006 | 1/4 |

Adding scale as an input was effectively flat. The MAE-preserving transform raised overall MAE by **0.0023 bps**. On the **51,107** rows with $|y|>20$ bps it reduced MAE by **0.0859 bps**, while raising MAE by **0.0059 bps** on all other rows. Equal weights on the normalized target gave a smaller overall penalty of **0.0007 bps**. The tail improvement was too concentrated to carry the pooled score.

![Target-scale normalization. Paired MAE gains against the direct reference and any matched controls.](assets/target/learning/scale.png)

[Interactive plot](assets/target/learning/scale.html).

### 2. Direction alignment

Let $a_i\in\{-1,+1\}$ be the sign of the 10-second imbalance revision, with $+1$ for zero or unavailable values. Fit $z_i=a_i y_i$ and undo with $\hat y_i=a_i\hat z_i$. The loss remains $|z_i-\hat z_i|=|y_i-\hat y_i|$. The side-aligned inputs reorder bid and ask depth into same-side and opposite-side depth and multiply pressure, WAP change, signed share and revision by $a_i$. Raw inputs remain available.

Compare a target-only flip and a fit with both target and inputs aligned. Each joint fit has a direct-bps control with the same aligned inputs. As a sensitivity check, repeat the joint comparison using the current imbalance flag as the axis.

| Setting | MAE (bps) | Gain vs direct (bps) | Gain vs matched (bps) | Windows ahead |
| --- | ---: | ---: | ---: | ---: |
| Direct bps + revision-aligned inputs | 6.1340 | −0.0003 | — | 2/4 |
| Revision-aligned target only | 6.1502 | −0.0165 | — | 0/4 |
| Revision-aligned target and inputs | 6.1438 | −0.0101 | −0.0098 | 0/4 |
| Direct bps + flag-aligned inputs | 6.1341 | −0.0004 | — | 1/4 |
| Flag-aligned target and inputs | 6.1364 | −0.0027 | −0.0023 | 0/4 |

Revision alignment alone raised MAE by **0.0165 bps**. Matching the feature orientation reduced that penalty to **0.0101 bps** against the direct reference. The current flag was less costly as an axis, but flipping the target still raised MAE by **0.0023 bps** against its feature-matched control. Every target flip lost ground across all four windows.

![Direction alignment. Paired MAE gains against the direct reference and any matched controls.](assets/target/learning/alignment.png)

[Interactive plot](assets/target/learning/alignment.html).

### 3. Forward-fitted residual learning

Use the first 30 days of each outer training window as warm-up. Forecast each of the following three 30-day blocks with a first-stage model fit on earlier sampled rows in that same outer window. Fit the second model on $y_i-b_i$ for those last 90 days, where $b_i$ is the forward first-stage prediction. At evaluation, refit the first stage on the full outer training sample and add the second-stage prediction back in bps.

Compare **16 + 48** and **32 + 32** trees. Both have the same 64-tree inference budget as direct L1. A separate 64-tree direct fit uses the same post-warm-up training rows as the residual stage. The earlier inner training histories are shorter than the full first-stage refit, so residual learning also has to tolerate changes in first-stage forecast quality.

| Setting | MAE (bps) | Gain vs direct (bps) | Gain vs matched (bps) | Windows ahead |
| --- | ---: | ---: | ---: | ---: |
| Direct bps, same 90-day subset | 6.1363 | −0.0026 | — | 0/4 |
| 16 + 48 trees | 6.1376 | −0.0039 | −0.0013 | 0/4 |
| 32 + 32 trees | 6.1363 | −0.0026 | 0.0000 | 0/4 |

The second stage used approximately **187,000–188,000** rows per window. The **32 + 32** split was effectively tied with direct L1 on those same rows and lost **0.0026 bps** against the full-sample reference. The **16 + 48** split raised MAE by another **0.0013 bps** against the same-row control. Much of the difference between the full reference and the 32 + 32 split also appears when fitting a direct model on the reduced sample.

![Forward-fitted residual learning. Paired MAE gains against the direct reference and any matched controls.](assets/target/learning/residual.png)

[Interactive plot](assets/target/learning/residual.html).

### 4. Recency weighting

Fit the direct-bps target with weights $w_i=2^{-(d_{\mathrm{last}}-d_i)/h}$. Compare 30-, 60- and 120-trading-day half-lives against uniform weighting. The sample and features stay fixed. Each fit renormalizes its training weights to mean one.

| Setting | MAE (bps) | Gain vs direct (bps) | Windows ahead | Effective fraction |
| --- | ---: | ---: | ---: | ---: |
| Recency half-life 30d | 6.1360 | −0.0023 | 0/4 | 63.7% |
| Recency half-life 60d | 6.1332 | +0.0005 | 3/4 | 86.6% |
| Recency half-life 120d | 6.1332 | +0.0004 | 4/4 | 96.2% |

The **60-day** half-life gave the best pooled gain (**+0.0005 bps**, three windows). The **120-day** setting was close (**+0.0004 bps**, four windows) and retained a larger effective fraction. Much of the improvement came from second 300 onward, and both pooled intervals include zero. The 30-day half-life lost **0.0023 bps** overall and worsened every window.

![Recency weighting. Paired MAE gains against the direct reference and any matched controls.](assets/target/learning/recency.png)

[Interactive plot](assets/target/learning/recency.html).

### 5. Stock–phase weighting

Let $n_g$ be the number of sampled training rows in stock–phase group $g$. Compare $w_i\propto n_{g(i)}^{-\alpha}$ for $\alpha=0.25$ and $0.50$. Scale weights to mean one, clip to $[0.5,2]$ and renormalize. Report weight concentration using the Kish effective fraction $(\sum_i w_i)^2/(n\sum_i w_i^2)$. This measures weight imbalance across rows.

| Setting | MAE (bps) | Gain vs direct (bps) | Windows ahead | Effective fraction |
| --- | ---: | ---: | ---: | ---: |
| Stock-phase balance, exponent 0.25 | 6.1328 | +0.0009 | 3/4 | 98.1% |
| Stock-phase balance, exponent 0.50 | 6.1343 | −0.0006 | 1/4 | 92.0% |

The **0.25** exponent retained **98.1%** of the uniform-weight effective fraction and improved pooled MAE by **0.0009 bps**. The gain was **0.0017 bps** from second 300 versus **0.0002 bps** earlier. It also gained **0.0073 bps** on the **119,995** forecasts that straddle the indicative-price release. The stronger 0.50 exponent worsened pooled MAE by **0.0006 bps**. The better-performing adjustment was mild and the latest window was slightly worse.

![Stock-phase weighting. Paired MAE gains against the direct reference and any matched controls.](assets/target/learning/balance.png)

[Interactive plot](assets/target/learning/balance.html).

## Reproduce

```powershell
uv run --group eda python analysis/target_eda.py --data data/raw/train.csv
uv run --locked --group eda python -m analysis.target_questions --data data/raw/train.csv
uv run --locked --group eda python -m analysis.target_learning --plots docs/wiki/assets/target/learning
```

The [target-learning runner](../../analysis/target_learning.py) writes daily losses, weight summaries, and paired results to `artifacts/target_learning.json`. Use `--plot-only` with `--plots` to redraw the figures from that report.

Polars for analysis; Plotly `graph_objects` for figures. Only aggregate plots and
statistics are tracked. Raw data stays in ignored `data/raw/`.

The SHA-256 in [summary.json](assets/target/summary.json) identifies the exact input file.
Plot explanations and pseudocode live in the tracked
[EDA Markdown template](../../analysis/target_eda_template.md), which the generator
inserts into this page. Regenerating the report preserves the explanations and this glossary.

[Kaggle data and target definition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data) ·
[Evaluation](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview) ·
[Historical label delivery](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/443275)
