# JEPA for the Optiver closing auction

[Home](Home.md) · [Deep learning models](Deep-Learning-Models.md) · [Current benchmark](Outliers-and-Robust-Learning.md)

**Can we learn a useful representation of an auction before showing a network the return label?** A Joint-Embedding Predictive Architecture (JEPA) learns by predicting the representation of something hidden. In this project that might be a stock's state a minute ahead, the auction behind a visible order book, or the state of a stock inferred from its peers.

**Use JEPA for targeted representation research. Keep the supervised model as the performance benchmark.** In the [four-window pilot](JEPA-Experiments.md), 60-second JEPA reduced latent squared error by **26.0%** against carrying the present state forward. It helped recover future auction pressure, yet a model trained to forecast raw fields did that job better. The strongest improvement to the existing ensemble came from a supervised control.

| Forecast on dates 330–449 | Local MAE in bp | Gain over reference |
|---|---:|---:|
| Reference, equal parts CatBoost and Huber A5 | 6.098856 | — |
| 90% reference + 10% JEPA, 101 fields | 6.097570 | +0.001286 |
| 90% reference + 10% supervised TCN, 101 fields, four epochs | 6.097564 | +0.001292 |
| 90% reference + 10% supervised TCN, 101 fields, eight epochs | **6.095948** | **+0.002908** |

The supervised eight-epoch addition won all four windows against the reference. The near tie between the first two additions is especially useful. It shows why an improved blend alone gives little evidence that pretraining caused the gain.

| Read this page | What it answers |
|---|---|
| [Theory and scientific foundations](JEPA-Theory.md) | What can a latent predictor learn, why can it collapse, and why might a good state forecast fail to lower MAE? |
| [Research plan](JEPA-Research-Plan.md) | How do we test all ten ideas, three input sets and three architecture tracks? Which controls should stop an experiment? |
| [Four-window experiments](JEPA-Experiments.md) | What happened, how large were the differences, and which conclusions survive alternative explanations? |
| [Reproduction guide](JEPA-Experiments.md#reproduce-the-study) | How to rerun the training, audit evidence and regenerate figures locally |

![How the online encoder, slowly updated teacher and downstream readouts interact](assets/jepa/pipeline.png)

[Open the architecture figure](assets/jepa/pipeline.html). For example, at second 270 a network can use the stock's history and current peer observations. During training the teacher can encode the actual snapshot at 330. The model tries to anticipate that representation. At inference the encoder already has what it needs at 270. A surprise feature has to wait for its target observation.

## Ten questions worth testing

| ID | Research question | Use if supported |
|---|---|---|
| [J01](JEPA-Research-Plan.md#j01--temporal-prediction) | Can we anticipate a stock's latent state one minute ahead? | Initialize a temporal model or export frozen features |
| [J02](JEPA-Research-Plan.md#j02--cross-sectional-masking) | Can peers describe a hidden name? | Build context under incomplete coverage |
| [J03](JEPA-Research-Plan.md#j03--spatiotemporal-prediction) | Do longer histories, peer messages or separate book and auction streams improve the forecast? | Choose an encoder |
| [J04](JEPA-Research-Plan.md#j04--masked-feature-families) | What can prices tell us about sizes and side, and vice versa? | Learn from incomplete feature groups |
| [J05](JEPA-Research-Plan.md#j05--multiple-horizons) | Is a combination of horizons better than 10, 30 or 60 seconds alone? | Select the pretraining horizon |
| [J06](JEPA-Research-Plan.md#j06--order-book-and-auction-as-two-views) | Does the visible book help explain the auction view? | Derive liquidity and pressure features |
| [J07](JEPA-Research-Plan.md#j07--event-conditioned-prediction) | Is anticipating second 300 better than an ordinary forecasting task? | Condition the representation on the price release |
| [J08](JEPA-Research-Plan.md#j08--hierarchical-market-peer-and-stock-states) | Does separating market, peer and stock contributions help? | Introduce structured auxiliary targets |
| [J09](JEPA-Research-Plan.md#j09--market-relative-representations) | Should we subtract a common state before learning? | Align features with the relative label |
| [J10](JEPA-Research-Plan.md#j10--latent-surprise-and-robustness) | Can a past forecast error warn of the next large move? | Detect stress or gate an ensemble |

## What would change the decision?

1. **For lower MAE**, repeat the 101-field supervised addition across seeds and a fixed time budget. Lock a candidate before evaluating fresh dates.
2. **For representation learning**, prioritize the book-to-auction task. It beat four supervised epochs in every window and lost to eight. Hold raw history fixed and reduce labeled history to test the case where pretraining has a plausible advantage.
3. **For market analysis**, use the [clock profile](JEPA-Experiments.md#can-latent-surprise-warn-of-the-next-big-move). The surprise signal fired mainly after the price release. Large future moves were most common ahead of it. A simple trailing WAP move was more useful at the alert threshold.

The [research plan](JEPA-Research-Plan.md#next-experiment-and-stopping-rules) separates the next confirmation from the exploratory pilot. All results here use already studied local validation dates 330–449. No change was made to Kaggle inference or the submitted model.
