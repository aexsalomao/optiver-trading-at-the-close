# Prediction target: y

[← Project overview](Home.md) · [Competition and data](Competition-and-Data.md)

**Predict each stock's next 60-second return minus the synthetic index's return, in basis points.**

These plots describe **observed training labels**. A label, written `y`, is what
subsequently happened. A prediction, written `y_hat`, is a model's guess.

Read in order: [dataset rows](#what-a-row-represents) · [glossary](#glossary) ·
[plots and pseudocode](#target-eda).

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

## Reproduce

```powershell
uv run --group eda python analysis/target_eda.py --data data/raw/train.csv
```

Polars for analysis; Plotly `graph_objects` for figures. Only aggregate plots and
statistics are tracked. Raw data stays in ignored `data/raw/`.

The SHA-256 in [summary.json](assets/target/summary.json) identifies the exact input file.
Plot explanations and pseudocode live in the tracked
[EDA Markdown template](../../analysis/target_eda_template.md), which the generator
inserts into this page. Regenerating the report preserves the explanations and this glossary.

[Kaggle data and target definition](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data) ·
[Evaluation](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview) ·
[Historical label delivery](https://www.kaggle.com/competitions/optiver-trading-at-the-close/discussion/443275)
