# Competition and data

[← Project overview](Home.md)

The task is to predict closing-auction stock movements using auction and order-book
information. The target is the stock's forward 60-second WAP movement relative to the
synthetic index, expressed in basis points. Lower MAE is better.

Read [Prediction Target: y](Prediction-Target.md) for the exact formula, worked
examples, interpretation, label availability, and modeling implications.

[Feature EDA (X) - Overview](Feature-EDA.md) profiles the coverage and distribution of each raw input.

## Input groups

| Fields | Meaning |
| --- | --- |
| `stock_id`, `date_id` | Stock and trading-day identifiers |
| `seconds_in_bucket` | Time within the closing-auction interval |
| `imbalance_size`, `imbalance_buy_sell_flag`, `matched_size` | Auction supply/demand information |
| `reference_price`, `near_price`, `far_price` | Auction price references |
| `bid_price`, `ask_price`, `bid_size`, `ask_size`, `wap` | Order-book price and size inputs |
| `target` | Training label; unavailable for the current test timestamp |
| `row_id`, `time_id` | Identifiers; excluded from model features |

Near/far prices can be missing. The baseline preserves missing features for LightGBM
and removes rows with non-finite training targets. Verify missingness and key uniqueness
on the downloaded dataset before interpreting results.

## Official references

- [Overview and evaluation](https://www.kaggle.com/competitions/optiver-trading-at-the-close/overview)
- [Data description and downloads](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data)
- [Rules and data-use terms](https://www.kaggle.com/competitions/optiver-trading-at-the-close/rules)

The original competition has ended; consult Kaggle for current late-submission availability.
Data-use rights come from the competition terms. No competition data is distributed here.
