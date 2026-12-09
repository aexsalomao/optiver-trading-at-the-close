Data: **{{rows}} rows · {{stocks}} stocks · {{days}} trading days**.
We use **{{finite_rows}} finite targets**; **{{excluded_rows}} missing/non-finite targets** are excluded.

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
| Mean | {{mean}} |
| Median | {{median}} |
| Sample standard deviation | {{std}} |
| 1st / 99th percentile | {{p01}} / {{p99}} |
| Minimum / maximum | {{min}} / {{max}} |
| Mean absolute target = zero-prediction MAE | {{mean_abs}} |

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
Here it is **{{over_20_pct}}%**. Both axes are logarithmic: equal spacing represents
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
There are {{time_min_count}}-{{time_max_count}} valid rows per position. The lines connect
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

**Worked point at {{example_second}} seconds:** {{example_count}} rows; median
**{{example_median}} bps**; middle 80% **{{example_p10}} to {{example_p90}} bps**;
mean absolute target **{{example_mean_abs}} bps**. Each label describes the following
60 seconds, so this point concerns **{{example_second}} to {{example_end}} seconds**.

The largest mean absolute target is **{{peak_mean_abs}} bps at {{peak_second}} seconds**.
This is an observed timing pattern; the chart does not establish its cause.

### 3. Trading day: does the target's scale change across sessions?

![Target quantiles and magnitude by trading day](assets/target/by-day.png)

**Each x-position pools all stocks and auction timestamps within one trading day.**
The x-axis is the anonymous, sequential `date_id`; it is not a calendar date.
Groups contain {{day_min_count}}-{{day_max_count}} valid rows.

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

**Interpretation:** daily mean absolute targets range from **{{day_min_abs}} to
{{day_max_abs}} bps**. Some sessions have much larger relative moves. Validation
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

**Interpretation:** correlation is **{{correlation_10}} at 10 seconds** and
**{{correlation_60}} at 60 seconds**. Adjacent labels share much of their forecast window: `y(t)` covers
`t` to `t+60`, while `y(t+10)` covers `t+10` to `t+70`.

This is a descriptive relationship, not a measured forecasting advantage. A prior
row's label can still depend on future prices; feature construction must match the
API's actual label availability. No pairs cross stocks or trading days, and a missing
snapshot is never treated as if it were the previous 10-second observation.

[Interactive report — download HTML and open](assets/target/target-eda.html) ·
[Counts, correlations, and exact data fingerprint](assets/target/summary.json) ·
[Calculation source](../../analysis/target_eda.py)

GitHub displays PNG previews. Open the HTML report for hover values and zoom.
