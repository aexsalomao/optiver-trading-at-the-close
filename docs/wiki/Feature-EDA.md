# Feature EDA (X) - Overview

[Project overview](Home.md) · [Competition and data](Competition-and-Data.md) · [Feature EDA (X) - Deep Dive](Feature-EDA-DeepDive.md)

First-pass profile of **13 raw inputs across 5,237,980 rows** in `train.csv`.
The label and metadata fields excluded from this profile are `target`, `date_id`, `time_id`, `row_id`.
The same rules apply to every column based on its type and number of distinct values.

The [outlier study](Outliers-and-Robust-Learning.md#input-extremes) follows unusual values from the raw data through 1,384 engineered fields and tests whether treating them improves forecasts.

## Column profile

Missing includes blank cells and NaN (a missing numeric value). Infinite values are
counted separately. Valid counts, distinct counts, zeros, and numeric summaries use
values after those exclusions. P1, P50, and P99 are the 1st percentile, median, and
99th percentile. Values are in the units stored in the CSV.

| Column | Type | Valid | Missing | Infinite | Distinct | Zeros | Min / max | P1 / P50 / P99 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `stock_id` | Int64 | 5,237,980 | 0 | 0 | 200 | 26,455 | 0 / 199 | 1 / 99 / 197 |
| `seconds_in_bucket` | Int64 | 5,237,980 | 0 | 0 | 55 | 95,236 | 0 / 540 | 0 / 270 / 540 |
| `imbalance_size` | Float64 | 5,237,760 | 220 | 0 | 2,971,863 | 1,131,443 | 0 / 2.982e+09 | 0 / 1.1136e+06 / 7.6365e+07 |
| `imbalance_buy_sell_flag` | Int64 | 5,237,980 | 0 | 0 | 3 | 1,131,594 | -1 / 1 | -1 / 0 / 1 |
| `reference_price` | Float64 | 5,237,760 | 220 | 0 | 28,741 | 0 | 0.93529 / 1.0775 | 0.9933 / 0.99997 / 1.0072 |
| `matched_size` | Float64 | 5,237,760 | 220 | 0 | 2,948,862 | 0 | 4316.6 / 7.7137e+09 | 4.6387e+05 / 1.2883e+07 / 6.1517e+08 |
| `far_price` | Float64 | 2,343,638 | 2,894,342 | 0 | 95,739 | 0 | 7.7e-05 / 437.95 | 0.94759 / 0.99988 / 1.0527 |
| `near_price` | Float64 | 2,380,800 | 2,857,180 | 0 | 84,625 | 0 | 0.78699 / 1.3097 | 0.9565 / 0.99989 / 1.0385 |
| `bid_price` | Float64 | 5,237,760 | 220 | 0 | 28,313 | 0 | 0.93492 / 1.0775 | 0.99299 / 0.99973 / 1.0067 |
| `bid_size` | Float64 | 5,237,980 | 0 | 0 | 2,591,773 | 87 | 0 / 3.0288e+07 | 165.46 / 21969 / 4.4044e+05 |
| `ask_price` | Float64 | 5,237,760 | 220 | 0 | 28,266 | 0 | 0.93983 / 1.0778 | 0.99374 / 1.0002 / 1.0075 |
| `ask_size` | Float64 | 5,237,980 | 0 | 0 | 2,623,254 | 87 | 0 / 5.4405e+07 | 171.15 / 23018 / 4.4548e+05 |
| `wap` | Float64 | 5,237,760 | 220 | 0 | 31,506 | 0 | 0.93801 / 1.0777 | 0.99337 / 1 / 1.0071 |

**What we learned.** All **95,236 observed stock-days** contain all 55 snapshots from second 0 to 540. The full stock-by-day grid has **964 absent pairs**. Keep lags within a stock and day and match on elapsed seconds. A shift within stock alone could pull a prior day's last snapshot into the start of the next session.

## How complete are the inputs?

**5 of 13 inputs** have a valid value on every row. The lowest coverage is `far_price` at **44.7%**.

![Missing and infinite value percentages for all inputs](assets/features/coverage.png)

Each bar uses all 5,237,980 rows as its denominator. Use the table for small counts
that are difficult to see on the shared scale.

```text
FOR each input column:
    missing = count(null or NaN)
    infinite = count(positive or negative infinity)
    plot both counts as percentages of all rows
```

**What we learned.** Both indicative prices are missing on all **2,857,080 rows before second 300**. From 300 onward, near price is available on **99.996%** of rows and far price on **98.43%**. Requiring both would keep only **44.7%** of the file and drop every early snapshot. Keep those gaps missing early and use the available order-book inputs.

## What do the values look like?

![Small multiples showing a distribution for each input](assets/features/distributions.png)

Each panel has its own x-axis in the column's stored units. Its y-axis is the
percentage of that column's valid rows. For continuous values, the visible range
covers P1 to P99, so the bars can sum to less than 100%. The table includes the extremes.

```text
FOR each input column:
    keep nonblank, finite values
    IF integer with at most 256 distinct values
       OR other numeric type with at most 20 distinct values:
        count occurrences of each exact value
    ELSE IF numeric:
        count values in 30 equal-width bins from P1 to P99
        use min to max if the two percentiles coincide
    ELSE:
        count each category and show the 20 most frequent
    plot each count divided by the total number of valid values
```

**What we learned.** Median bid size is **21,969 USD** and P99 is **440,442 USD**. Test `log1p(bid_size)` as a way to compress the upper tail while preserving zero. `far_price` reaches **437.95** although P99.9 is **1.107**. The largest absolute far-to-WAP gap is **4,385,284 bps**, using `10,000 * abs(far_price / wap - 1)`. Inspect those rows before using an unbounded gap in a feature.

[Interactive Plotly report (download and open)](assets/features/index.html) ·
[Analysis source](../../analysis/feature_eda.py)

## Reproduce

```powershell
uv run --locked --group eda python -m analysis.feature_eda --data data/raw/train.csv
```

**How to reuse this.** Use the original `(stock_id, date_id, seconds_in_bucket)` keys as a check after joins. A left join to the same stock-day 30 seconds earlier should preserve **5,237,980 rows** and leave **285,708 rows** without a matching timestamp, all at seconds 0, 10, and 20. Count missing source values separately from those expected gaps.
