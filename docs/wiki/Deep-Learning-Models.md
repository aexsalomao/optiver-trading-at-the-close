# Five deep learning models for the Optiver closing auction

[Home](Home.md) · [25 configurations](Neural-Configuration-Study.md) · [Learnings](Neural-Configuration-Study.md#learnings-and-recommendations) · [Original ensembles](#does-blending-help) · [Ablations](#architecture-ablations) · [Feature deep dive](Feature-EDA-DeepDive.md) · [Target studies](Target-Informed-Feature-Engineering.md) · [Protocol and code](#how-the-experiment-worked)

## Updated local comparison

The [robust learning study](Outliers-and-Robust-Learning.md#decision-record) found that
50% CatBoost and 50% Huber-trained A5 TCN improved MAE to **6.098856** on dates 330–449
and **5.825402** on 450–479. This is a local research candidate. The original submission is unchanged.

## Recommendation from the original study

**Keep 75% CatBoost and 25% causal temporal convolutional network (TCN). Train the TCN on every eligible row in the preceding 120 days.** Use the 1,252 inputs without CatBoost forecasts, average three seeds and center the blend on the visible basket. The reference configuration, **A5**, uses 15 updates of history and five epochs. It nearly tied a more complex selection rule over four windows and did better on the next 30 days.

| Local mean absolute error in basis points | Days 330–449 | Days 450–479 |
| --- | ---: | ---: |
| CatBoost alone, 1,384 inputs | 6.114594 | 5.838290 |
| Original blend, 250,000 TCN training labels | 6.110462 | 5.835927 |
| Updated blend, settings chosen from earlier windows | 6.103327 | 5.830233 |
| **Updated blend, fixed A5** | **6.103314** | **5.828436** |

The updated A5 blend beat the original on **118 of 120 dates** and **29 of the next 30**. The tree forecast stayed fixed. The new TCN saw about 1.32 million labels per fit, used smaller batches of snapshots and applied weight decay differently. This comparison measures those changes together. We revisited the earlier dates after seeing the later results, so treat this as a retrospective comparison. **Only the original blend has a Kaggle score.**

![Daily reductions in MAE for the updated A5 blend against the original blend, with a breakdown by auction time.](assets/neural/tuning/replay.png)

[Interactive daily results](assets/neural/tuning/replay.html) · [Matched comparison and controls](Neural-Configuration-Study.md#rechecking-the-original-ensemble) · [All five models and 25 configurations](Neural-Configuration-Study.md)

### What we learned

- **Choose the checkpoint for its intended use.** An early checkpoint beat the last epoch in 97 of 100 standalone fits. In the three-seed TCN replay, the fifth epoch gave a better blend than the second or fourth in every window. [Standalone and ensemble comparison](Neural-Configuration-Study.md#which-checkpoint-belongs-in-the-blend)
- **Check the last six updates separately.** From seconds 490 to 540 the original blend lost 0.001995 bps to full CatBoost. The updated A5 blend gained 0.007457 bps on the same rows. The deeper TCN did better still in that segment. Its advantage did not carry across the whole auction.
- **Keep the simple tree as a control.** On days 420–449, A5 scored 5.584499 versus 5.584966 for the 101-input CatBoost. The gap is small enough to be explained by variation across dates.

## Original 250,000-label study and submission

**The 75/25 blend scored 6.110462 MAE in local validation and 5.5082 on Kaggle’s private test.** The local score pools 1,319,944 labeled rows from four forward windows on days 330–449 of `train.csv`. Each model trained on earlier dates. The [follow-up experiment](Kaggle-Inference.md#which-score-is-which) froze the models for days 450–479 and the late submission. The evaluation periods differ, so the gap between scores does not measure model improvement.

**The 75/25 blend beat full CatBoost on all four study windows and on the next 30-day block.** None of the five networks beat the 1,384-input CatBoost on its own in any window. The best blend gave 75% to that CatBoost and 25% to a causal temporal convolutional network (TCN) trained without CatBoost-derived features. This reduced centered mean absolute error (MAE) by **0.068%** from the full CatBoost baseline of **6.114594 bps**.

The 25% share was the best of a grid inspected after scoring. A rule using only completed windows to select the share scored **6.110579**. Both beat full CatBoost in all four windows. Keep the original 101-input CatBoost as a control because it beat both blends on days 420–449.

## Which question does each model answer?

| Test order | Model | What it learns from | Main advantage | Main cost or risk |
| --- | --- | --- | --- | --- |
| 1 | [Residual MLP](#1-residual-mlp) | One engineered stock snapshot | Simple control for the context branches | Sensitive to scaling and missing values |
| 2 | [Causal TCN](#2-causal-temporal-convolutional-network) | A fixed window of one stock's updates | Detects local sequences of changes | Can duplicate engineered lags |
| 3 | [Cross-stock Transformer](#3-cross-stock-transformer) | All stocks visible at one timestamp | Changes peer weights with market conditions | Can learn a common move that centering removes |
| 4 | [Gated recurrent unit](#4-gated-recurrent-unit) | One stock's evolving auction history | Learns when to retain or forget earlier pressure | State can become stale or misaligned |
| 5 | [Graph neural network](#5-graph-neural-network) | A small, historically selected peer group | Tests whether a few reliable peers suffice | Estimated links can drift |

## Comparing the forecasts

The target is the next **60-second weighted average price (WAP) return relative to the synthetic index** in basis points. Lower MAE is better. Positive gains mean reduced error. Every comparison below scores the same 1,319,944 labels across four chronological windows.

### Three CatBoost references

<!-- neural trees -->

| CatBoost | Raw MAE | Centered MAE | Gain vs 101 | Windows ahead |
| --- | ---: | ---: | ---: | ---: |
| 101 inputs | 6.124087 | 6.122190 | — | — |
| 109 inputs | 6.123715 | 6.117410 | +0.004780 | 3/4 |
| 1,384 inputs | 6.118139 | 6.114594 | +0.007595 | 3/4 |

<!-- end neural trees -->

The 101-input and 109-input baselines reuse the [previous study's predictions](Target-Informed-Feature-Engineering.md#what-changed-mae). The 109-input model adds direction, size and quantile forecasts. We retrained **full CatBoost** on the same 1,384 fields used by the full neural models. This gives the networks a comparator with the same engineered fields. The sequence and peer branches also see the surrounding observations.

The full model gained 0.002816 bps over the 109-input model overall. Its advantage over the 101-input tree shrank from 0.017653 to 0.012177 to 0.007735 bps, then reversed to a **0.007183 bps loss**. The extra features helped on average, with a clear risk in the most recent window.

### The leading blend by window

Both blends below use 75% full CatBoost. The **full TCN** uses all 1,384 fields. The **independent TCN** uses 1,252 fields after removing CatBoost forecasts, their derivatives and related controls. Each TCN averages three seeds.

<!-- neural candidate -->

| Dates | 101 | 109 | Full tree | 25% full TCN | 25% independent TCN | Gain vs full tree¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 330-359 | 6.172012 | 6.167593 | 6.154360 | 6.149254 | 6.149447 | +0.004913 |
| 360-389 | 6.403580 | 6.395156 | 6.391403 | 6.386429 | 6.386527 | +0.004876 |
| 390-419 | 6.328245 | 6.320975 | 6.320511 | 6.318333 | 6.317101 | +0.003410 |
| 420-449 | 5.584966 | 5.585961 | 5.592149 | 5.590839 | 5.588817 | +0.003332 |
| Pooled | 6.122190 | 6.117410 | 6.114594 | 6.111203 | 6.110462 | +0.004133 |

<!-- end neural candidate -->

¹ Gain compares full CatBoost with the independent TCN blend, computed before rounding. The pooled gain of 0.004133 bps has a pointwise paired 95% interval of **[0.003510, 0.004747]**. The interval excludes uncertainty from selecting this blend. The all-feature alternative earned 0.003392 bps and also won four windows.

![The 25% independent TCN blend improves on the full model across four forward windows but trails the smaller CatBoost models in the last one.](assets/neural/candidate.png)

[Interactive reference comparison](assets/neural/candidate.html) · [Window scores](assets/neural/windows.csv)

### Individual models

Each architecture averages three training seeds before scoring. The last row gives each architecture equal weight. All columns except full raw MAE use forecasts centered within the visible cross-section. Both gain columns and the win count refer to the full network.

<!-- neural individual -->

| Network | Independent MAE | Full raw MAE | Full centered MAE | Gain vs 101 | Gain vs 1,384 | Wins vs 1,384 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.133029 | 6.135804 | 6.127433 | -0.005243 | -0.012838 | 0/4 |
| Causal TCN | 6.131791 | 6.134760 | 6.126205 | -0.004016 | -0.011611 | 0/4 |
| Transformer | 6.133445 | 6.134391 | 6.126646 | -0.004456 | -0.012051 | 0/4 |
| GRU | 6.132646 | 6.135694 | 6.127240 | -0.005050 | -0.012646 | 0/4 |
| GNN | 6.133618 | 6.135309 | 6.127411 | -0.005222 | -0.012817 | 0/4 |
| Five-model mean | 6.131261 | 6.133863 | 6.125797 | -0.003608 | -0.011203 | 0/4 |

<!-- end neural individual -->

The TCN had the lowest MAE among individual architectures with either input set. Adding the forecast-related block improved each network by **0.005406–0.006799 bps**, with gains in every window. The TCN gained 0.005586 bps by itself, yet using those fields in its 25% blend **cost** 0.000741 bps overall. A stronger individual prediction can duplicate information already present in the tree.

Even the five-model mean trailed the 101-input model. The simultaneous 95% intervals for all ten individual network comparisons against full CatBoost lie below zero.

![Paired error reductions versus the new full-feature CatBoost for independent networks, full networks and blends.](assets/neural/comparison.png)

[Interactive intervals](assets/neural/comparison.html) · [All scores](assets/neural/scores.csv) · [Matched contrasts and simultaneous intervals](assets/neural/paired.csv)

## Does blending help?

Each column combines the indicated CatBoost model with a 50% neural share. Use full neural inputs unless the header says independent. Gains, pointwise intervals and wins compare the **full network plus full CatBoost** with full CatBoost alone.

<!-- neural fixed -->

| 50% partner | With 101 | With 109 | With 1,384 (independent NN) | With 1,384 | Gain vs 1,384 | Paired 95% interval | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.112167 | 6.112341 | 6.113033 | 6.112605 | +0.001990 | [+0.000768, +0.003303] | 2/4 |
| Causal TCN | 6.111529 | 6.111718 | 6.111959 | 6.112010 | +0.002584 | [+0.001273, +0.003930] | 3/4 |
| Transformer | 6.112785 | 6.112827 | 6.113758 | 6.113050 | +0.001545 | [+0.000399, +0.002796] | 2/4 |
| GRU | 6.112017 | 6.112232 | 6.112844 | 6.112540 | +0.002055 | [+0.000750, +0.003435] | 2/4 |
| GNN | 6.112418 | 6.112667 | 6.113273 | 6.112908 | +0.001686 | [+0.000473, +0.002981] | 2/4 |
| Five-model mean | 6.111886 | 6.112054 | 6.112556 | 6.112328 | +0.002266 | [+0.001033, +0.003560] | 3/4 |

<!-- end neural fixed -->

All five full-input blends improved pooled MAE against full CatBoost. Their simultaneous 95% intervals excluded zero. **Every one lost in the last window.** The independent TCN was the only individual network to win all four 50/50 comparisons. Its gain of 0.002636 bps had a simultaneous interval of [0.001097, 0.004175]. For the independent Transformer and GNN, the corresponding intervals crossed zero.

**Would averaging the trees suffice?** Combining full CatBoost equally with the 101-input model scored 6.114799. Pairing it with the 109-input model scored 6.113520. Averaging all three trees scored 6.114162. The 25% independent TCN blend beat the strongest of those controls by 0.003058 bps overall, losing to it in the final window.

![Forward-window MAE improvements for the full networks and equal blends relative to full CatBoost.](assets/neural/windows.png)

[Interactive windows](assets/neural/windows.html) · [All per-window scores](assets/neural/windows.csv)

### Choosing the neural share before each window

The table compares a fixed 25% neural share with an adaptive share against full CatBoost. Both sets of numbers are centered MAEs. Wins count windows where the adaptive blend beats full CatBoost. Each share after the first uses only earlier windows.

<!-- neural adaptive -->

| Partner | 25% independent | Adaptive independent | Wins | 25% full | Adaptive full | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.111101 | 6.111307 | 4/4 | 6.111509 | 6.112014 | 3/4 |
| Causal TCN | 6.110462 | 6.110579 | 4/4 | 6.111203 | 6.111378 | 4/4 |
| Transformer | 6.111600 | 6.111840 | 4/4 | 6.111934 | 6.111985 | 4/4 |
| GRU | 6.111012 | 6.111173 | 4/4 | 6.111475 | 6.111859 | 3/4 |
| GNN | 6.111205 | 6.111375 | 4/4 | 6.111727 | 6.112182 | 3/4 |
| Five-model mean | 6.110971 | 6.111080 | 4/4 | 6.111495 | 6.111725 | 4/4 |

<!-- end neural adaptive -->

**Why keep just one architecture?** With 25% neural weight, the independent TCN beat the independent MLP by 0.000639 bps and the independent five-model average by 0.000509 bps. Both comparisons favored it in all four windows. Averaging five architectures would require 15 neural fits per window instead of three.

All independent networks used adaptive shares of **50%, 25%, 25%, 25%** in chronological order. Full networks used **50%, 50%, 50%, 25%**, except the Transformer, which dropped to 25% in the third window. The independent TCN's adaptive rule fell just 0.000118 bps short of its best fixed share. This comparison differs only in the first window.

![Neural share against the original and full CatBoost, with five neural architectures and the five-model average.](assets/neural/blends.png)

[Interactive blend curves](assets/neural/blends.html) · [Chronological blend weights](assets/neural/shares.csv)

### Where gains and losses occur

Values are MAE reductions in bps relative to full CatBoost. The first six rows use a 50% share of full neural predictions. The last row uses the leading blend. Groups overlap. Large moves exceed the training sample's 95th percentile of absolute target in that fold. Ordinary rows comprise the remaining observations. The ten heaviest names each have at least 2% index weight. Realized magnitude is observable only after the forecast, so the split is diagnostic.

<!-- neural slices -->

| Partner | Ordinary | Large | Before 300 s | From 300 s | After 480 s | Ten heaviest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | -0.002205 | +0.083996 | +0.003032 | +0.000739 | -0.002655 | +0.007261 |
| Causal TCN | -0.001725 | +0.086832 | +0.003728 | +0.001212 | -0.002287 | +0.007362 |
| Transformer | -0.002606 | +0.082690 | +0.002655 | +0.000213 | -0.003047 | +0.006491 |
| GRU | -0.002178 | +0.084819 | +0.003057 | +0.000853 | -0.002525 | +0.007986 |
| GNN | -0.002607 | +0.085624 | +0.002839 | +0.000303 | -0.002668 | +0.007390 |
| Five-model mean | -0.001955 | +0.084792 | +0.003365 | +0.000947 | -0.002280 | +0.007427 |
| 25% independent TCN | +0.003092 | +0.024480 | +0.005384 | +0.002630 | -0.001995 | +0.005830 |

<!-- end neural slices -->

The full-input half blends gained on large moves while losing on ordinary observations. The original 25% independent TCN improved both groups, including **0.003092 bps on ordinary rows**. It cost 0.001995 bps after second 480. The [updated training study](Neural-Configuration-Study.md#where-did-the-gains-come-from) revisits those six updates. Realized target magnitude is unavailable when choosing a forecast.

## Architecture ablations

The controls compare implementations under seed 2026. Some alternatives change parameter counts and depth as well as the information available. The chart compares each main design to its stated alternative. Positive values favor the main design. These comparisons have less replication than the three-seed results.

![Within-architecture ablations on the four forward windows and the pooled evaluation.](assets/neural/ablations.png)

[Interactive ablations](assets/neural/ablations.html) · [Paired differences](assets/neural/paired.csv)

## 1. Residual MLP

**Can we learn smoother responses to pressure and liquidity?** A multilayer perceptron (MLP) combines the engineered features through fully connected layers. A residual block adds a learned change to its input, $h_{l+1}=h_l+F_l(h_l)$. Here the residual is an internal connection. The model predicts the target directly.

**Implementation.** The shared trunk projects the [101 wide fields](../../analysis/optiver_catboost.py) and a learned eight-dimensional stock embedding to 128 units. A second projection adds the other numerical inputs and two-dimensional embeddings of nominal states. Three blocks use layer normalization, GELU and 0.1 dropout before the scalar output. The wide-only control omits the second projection.

- **Pros.** Fast to batch, straightforward to debug and easy to compare with CatBoost. It can learn how a given imbalance changes meaning continuously as displayed depth or spread changes.
- **Cons.** Trees handle abrupt thresholds and missing branches naturally. A neural model can mistake an imputed price gap for a real zero or memorize a stock's historical volatility.
- **Result and decision.** Zeroing the stock embedding improved MAE by 0.000638 bps in aggregate and won all four windows. Stock profiles still reveal identity indirectly. The full MLP beat the 101-field MLP by 0.003656 bps in aggregate but won only twice, with an interval spanning zero. Keep the MLP as a cheap control and replicate the embedding test across seeds.

The design follows the tabular residual baseline studied by [Gorishniy et al.](https://arxiv.org/abs/2106.11959).

## 2. Causal temporal convolutional network

**Does the order of recent events matter?** Consider two hypothetical paths of signed auction share ending at the same snapshot.

| Path | −40 s | −30 s | −20 s | −10 s | Now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gradual build | +0.02 | +0.05 | +0.08 | +0.10 | +0.12 |
| Reversal and rebuild | +0.02 | −0.08 | −0.03 | +0.10 | +0.12 |

Both have the same current pressure, final 10-second change and net 40-second change. Only the second crosses sides. The [feature deep dive](Feature-EDA-DeepDive.md) found that imbalance revisions and changes in side were useful. A TCN can test whether the intermediate path adds anything once those features are present.

**Implementation.** The sequence branch reads signed auction share, book pressure, trailing 10-second WAP log return, reference gap, spread, log depth and matched-size growth. Each field has a missingness flag, and each tick a presence flag. The network takes the latest 15 updates, left-padded at the day boundary. Three causal convolutions with 32 channels, width 3 and dilations 1, 2 and 4 span $1+2(1+2+4)=15$ snapshots, or **140 seconds**. The branch adds a projection of the last output to the shared trunk.

- **Pros.** Shares detectors for a sudden withdrawal, refill or pressure reversal across stocks and times. Training can process all timestamps in parallel.
- **Cons.** Fixed filters may behave differently around the price release. Padding can reveal how far the auction has progressed. Applying centered convolutions across the whole day would expose later observations to earlier predictions.
- **Result and decision.** The 15-tick TCN gained 0.001680 bps overall against the seven-tick version (three wins) and 0.004014 bps against a linear projection of the flattened 15 ticks (four wins). Against the three-seed full MLP the pooled gain was 0.001227 bps, with two wins. Retain 15 ticks for the blend. The short version also drops the third convolution, so that comparison combines duration and depth.

See [Bai, Kolter and Koltun](https://arxiv.org/abs/1803.01271) for the causal convolutional approach.

## 3. Cross-stock Transformer

**Which other stocks matter right now?** A buy imbalance shared by most of the market may carry a different relative signal from an isolated one. Stocks can also respond to different peers as conditions change. The [synthetic index study](Synthetic-Index-Catalog.md#20-lead-lag-and-propagation) found a small gain from a separate lead–lag correction, while giving those features directly to CatBoost hurt in all four refits.

**Implementation.** At each timestamp, the seven current sequence channels, their masks and the stock embedding form one 64-dimensional token per stock. Two self-attention blocks with four heads add a contextual representation to the shared trunk. Missing stocks are masked. The encoder uses no row-position signal. Only the stock receiving a prediction needs the full engineered row.

Each head computes a stock-specific context $c_i=\sum_j a_{ij}v_j$, with $a_{ij}$ obtained by applying softmax across visible peers to scaled query–key similarities. The recovered index weights describe benchmark composition. The attention weights describe how the model combines inputs for a particular prediction.

- **Pros.** Learns different peer combinations for each stock. Can distinguish broad pressure from a stock-specific deviation without fixing peer groups in advance.
- **Cons.** A 200-stock batch creates 40,000 pair scores per head and layer. The 120-day training window offers only 6,600 distinct auction timestamps. Attention can overfit shared shocks, and its weights cannot establish causal influence.
- **Result and decision.** Attention beat equal and index-weighted pooling by 0.001690 and 0.001480 bps, respectively, each in three windows. Its three-seed gain over the full MLP was 0.000787 bps with a pointwise interval of [−0.000058, 0.001632]. Given the extra cost and weaker blend, defer a larger attention model.

This adapts the [Set Transformer encoder](https://proceedings.mlr.press/v97/lee19d.html) to keep one output per stock.

## 4. Gated recurrent unit

**When should the model forget earlier auction pressure?** A gated recurrent unit (GRU) maintains a hidden state per stock. The gates decide how much of the previous state to carry forward. A persistent imbalance might still matter several updates later, whereas a jump in matched size or the price release might change its interpretation.

**Implementation.** One unidirectional 64-unit GRU processes the same channels as the TCN. The main version reads 15 ticks. We also replayed the prefix of the current day up to 55 ticks, with and without a state reset at second 300. A zero initial state and bias-free gates keep left padding neutral. The implementation recomputes the prefix for each sampled row.

- **Pros.** Variable memory with a small state per stock. A streaming implementation can advance the full-day version in one recurrent step. The 15-tick version must replay the rolling window to match training.
- **Cons.** Training is sequential over time. A missed update or shuffled stock mapping can silently corrupt subsequent predictions. The network may carry obsolete pre-release information into the late auction.
- **Result and decision.** The 15-tick GRU gained 0.000077 bps over the full-day history and 0.000156 bps over the release-reset version. Both intervals spanned zero. The longer state added no reliable benefit. Prefer the TCN for this feature set and training budget.

For the gating mechanism and recurrent comparisons, see [Chung et al.](https://arxiv.org/abs/1412.3555).

## 5. Graph neural network

**Can a few stable peers explain a stock's response better than the whole market?** A graph neural network (GNN) restricts information exchange to selected neighbors. We expected limited gains because [our historical target and error networks](Target-Informed-Feature-Engineering.md#relationships-between-stocks) generally failed to improve MAE.

**Implementation.** On each training window, subtract the contemporaneous cross-sectional mean from trailing 10-second WAP log returns. For each stock, choose eight other names with the strongest absolute correlations, requiring 1,000 shared observations. Freeze the graph for 30 days. One message layer combines the seven current channels, their masks, edge sign and strength. Average messages by absolute edge weight over available neighbors. With no peers, the branch contributes zero. The stock's own inputs always reach the shared trunk.

- **Pros.** Eight neighbors per stock imply at most 1,600 directed messages for 200 stocks. A fixed graph is easy to inspect and can limit distracting market-wide connections.
- **Cons.** Noisy correlations can create spurious links. Market regimes and constituent coverage change. Repeated averaging can wash out the stock-specific variation the target rewards.
- **Result and decision.** The learned graph gained 0.000121 bps over randomly relabeled peers and 0.000040 bps over fixed signed pooling. Both intervals spanned zero. Removing the graph entirely improved single-seed MAE by 0.001422 bps. The three-seed GNN and MLP differed by only 0.000021 bps. Retire this graph until there is stronger evidence for the edges.

The mechanism follows [Gilmer et al.](https://proceedings.mlr.press/v70/gilmer17a.html). [Feng et al.](https://arxiv.org/abs/1809.09441) explore stock relations for a ranking objective. Our experiment retains the Optiver regression target.

## Seed variation and cost

MAEs use centered full-input predictions. Times are medians over 12 fits per architecture, in seconds per training run and seconds to score one 330,000-row window on a laptop RTX 3060. Fit times exclude construction of the panels. Scoring uses preloaded device tensors and includes copying predictions back to the host.

<!-- neural cost -->

| Network | Seed 2026 | Seed 2027 | Seed 2028 | Averaged MAE | Fit (s) | Score (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.131301 | 6.132298 | 6.133067 | 6.127433 | 2.7 | 0.13 |
| Causal TCN | 6.129316 | 6.134296 | 6.129839 | 6.126205 | 3.4 | 0.18 |
| Transformer | 6.129324 | 6.131473 | 6.131647 | 6.126646 | 6.3 | 0.19 |
| GRU | 6.131194 | 6.131880 | 6.132323 | 6.127240 | 3.3 | 0.21 |
| GNN | 6.132723 | 6.131096 | 6.131914 | 6.127411 | 3.1 | 0.16 |

<!-- end neural cost -->

Averaging the three seeds improved every full network over its best individual seed. The full TCN ranged from 6.129316 to 6.134296, a spread larger than its mean advantage over the MLP. Its three single-seed 50/50 blends scored 6.113002, 6.113699 and 6.113038. Averaging before blending scored **6.112010**. Keep three seeds for confirmation. The CatBoost reference uses a single fit per fold, so these comparisons include the effect of seed averaging.

[All fit diagnostics](assets/neural/fits.csv)

## How the experiment worked

### What went into X

We used every available research block, including alternate settings and candidates that lost earlier screens. This is a deliberately broad experiment. Multiple recipes can encode the same quantity, so the column count overstates the number of distinct signals. [Download the inventory with source, type and CatBoost dependency](assets/neural/inputs.csv).

| Source | Fields | What it contributes |
| --- | ---: | --- |
| [Wide baseline](../../analysis/optiver_catboost.py) | 101 | Stock, clock, prices, sizes, revisions, profiles and batch statistics |
| [Benchmark controls](Synthetic-Index-Weights.md) | 17 | Index weights, equal and weighted means and deviations |
| [Additional EDA](Feature-EDA-DeepDive.md) | 257 | 39 auction states, 57 first-pass variants, 108 second-pass variants and 53 additional history and interaction fields |
| [Synthetic index catalogue](Synthetic-Index-Catalog.md) | 774 | Numerical and nominal versions of all 25 directions, including alternatives and forward auxiliary predictions |
| [Target studies](Target-Informed-Feature-Engineering.md) | 235 | Historical outcomes, estimated errors, peer networks, auxiliary forecasts and controls |
| **Total** | **1,384** | **1,032 numerical and 352 nominal fields including stock ID** |

**Independent networks** use 1,252 fields. We removed 122 CatBoost-dependent fields and ten associated controls from the same blocks. They can still learn from released labels and historical supervised transformations. **Full networks and full CatBoost** use all 1,384 fields, including previously issued CatBoost forecasts. These are stacked predictions even before explicit blending. Weighting schemes, future-outcome diagnostics and target transformations used only to define a training objective are outside the predictor list.

### Timing and leakage checks

- **Rows.** Train on 250,000 sampled labels from the preceding 120 days. Score all finite targets on days 330–359, 360–389, 390–419 and 420–449. The 1,320,000 visible evaluation rows contain 1,319,944 finite labels. No row-random split.
- **Context.** Construct sequence and peer inputs on the complete 10-second stock-day grid before restricting the loss to sampled training rows. Shuffle training timestamps in batches of 100. Preserve the entire visible cross-section for attention and pooling. Graph links use only the training window. None of the observed stock-days had interior gaps. A new interior gap stops panel construction.
- **History.** Use earlier out-of-sample forecasts for error features. Only the [daily scale and calibration features](Target-Informed-Feature-Engineering.md#what-can-actually-enter-x) use newly released prior-day labels within an evaluation block. This simulates the example feed. No same-day official label is supplied to the model.
- **Preprocessing.** Fit means, scales and nominal dictionaries using training rows. Apply signed log scaling to large raw size fields before standardization, clip at ±6, impute missing standardized values with zero and include masks where training values were missing. Unseen category codes map to a zero embedding. The context branch uses training-grid statistics, field masks and a presence flag.
- **Checks.** Verify key order against the saved forecasts, index-weight and auction-share alignment, and exact validation grid coverage. Tests cover day and release resets, temporal prefix replay, cross-stock permutation, missing peers and chronological blend selection. These checks do not replace an end-to-end API replay.

### Fitting and scoring

Each primary network ran with seeds 2026, 2027 and 2028 on both input sets. Average the three predictions per row **before** computing MAE. The architecture controls and wide-only MLP use seed 2026, paired with the same seed of their respective reference. Each fold has 30 primary fits and ten controls, for 160 neural fits overall. The matched CatBoost uses the previous 2,400-tree, depth-seven GPU configuration with the expanded input list.

We fixed the training budget at five epochs, 330 optimizer steps per network, AdamW with weight decay 0.01, a one-cycle learning rate peaking at 0.001, gradient-norm clipping at 1 and mixed precision. This replaces the proposed inner early-stopping search. The experiment compares performance at a shared budget. Some models may benefit from further tuning. Both model families train on direct bps absolute loss with the existing [stock–phase weights](Prediction-Target.md#target-transforms-and-training-weights), exponent 0.25. Scores give each finite target equal weight.

For a tree forecast $b$ and neural forecast $p$, use

$$
q_i(\alpha)=(1-\alpha)b_i+\alpha p_i,\qquad
\tilde q_i=q_i-\sum_j w_j q_j.
$$

The recovered [benchmark weights](Synthetic-Index-Weights.md#why-adjust-the-model-output) are estimated from earlier dates. Center the entire visible batch before excluding missing outcomes. The fixed 50/50 blends use $\alpha=0.5$ throughout. For the adaptive rule, start at 50% on days 330–359. Before each subsequent window, minimize pooled centered absolute error over **completed earlier evaluation windows only**, choosing among 0%, 25%, 50%, 75% and 100% neural share. Break ties toward CatBoost. This uses earlier validation forecasts in place of a separate inner split. The best full-period share on a plotted curve is retrospective.

Use the same 1,999 circular five-day block resamples within each window for every model. Resample paired daily losses and row counts together. Pointwise 95% intervals condition on the fitted models. For the 20 primary comparisons against full CatBoost (five networks × two input sets × standalone or half blend), also report simultaneous bands using the bootstrap maximum absolute standardized deviation. The five-model mean, tree-only ensembles, subgroup results, architecture controls and comparisons selected after inspecting the share grid are exploratory. Intervals hold the chosen weights fixed. The four windows have informed earlier feature choices. A new period is needed for confirmation.

### Reading the results files

The [217 configurations](assets/neural/scores.csv) include seed runs, controls and combinations computed from the same forecasts. In the files, `wide`, `compact` and `tree` denote CatBoost with 101, 109 and 1,384 inputs. The suffixes `clean` and `all` denote independent and full networks. For example, `tree+tcn_clean@25` is the 75/25 candidate and `tree+tcn_clean@past` uses the chronological rule. In [paired comparisons](assets/neural/paired.csv) gain equals the reference MAE minus the candidate MAE. Columns `d330` through `d420` give that difference by window.

### Reproduce the run

Start with the [wide dataset](../../data/README.md#optiver-wide-feature-dataset), the [synthetic index catalogue](Synthetic-Index-Catalog.md#results-and-reproduction) and the [target feature checkpoints](Target-Informed-Feature-Engineering.md#results-and-reproduction). Run from the repository root. The example uses Windows, CPython 3.12 and the CUDA 12.8 PyTorch wheel used in this study. Run the GPU jobs sequentially on a 6 GB device. The training runner keeps one checkpoint per completed fit with keyed predictions and diagnostics. Rerun a changed design without the resume option.

~~~powershell
uv sync --locked --group eda --group catboost
uv run --locked --no-sync python -m analysis.neural_extras --resume
uv run --locked --no-sync python -m analysis.neural_panels --resume
uv run --locked --no-sync python -m analysis.neural_data --device GPU --resume
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
uv run --locked --no-sync --with $torch python -m analysis.neural_train --resume
uv run --locked --no-sync python -m analysis.neural_metrics
uv run --locked --no-sync python -m analysis.neural_charts
uv run --locked --no-sync python -m analysis.neural_tables
uv run --locked --no-sync --with $torch python -m pytest -q
~~~

[Extra features](../../analysis/neural_extras.py) · [Matched CatBoost](../../analysis/neural_data.py) · [Panel construction](../../analysis/neural_panels.py) · [Networks](../../analysis/neural_models.py) · [Training](../../analysis/neural_train.py) · [Scoring and blends](../../analysis/neural_metrics.py) · [Charts](../../analysis/neural_charts.py) · [Tests](../../tests/test_neural_optiver.py)

Only aggregate results, feature names and plots belong in the wiki. The local **artifacts/neural/** directory contains the input arrays, keyed predictions and daily loss sums. Fit and inference timings exclude upstream feature construction, earlier models and data transfers into the device. They measure batched offline execution. GPU times can vary with device load. This study did not measure end-to-end production latency or train a submission model.
