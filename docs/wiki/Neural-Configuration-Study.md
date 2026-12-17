# Tuning the five Optiver neural networks

[Deep learning wiki](Deep-Learning-Models.md) · [Matched replay](#rechecking-the-original-ensemble) · [Learnings](#learnings-and-recommendations) · [25 configurations](#what-changes-between-configurations) · [Protocol](#how-we-kept-tuning-chronological) · [Verification](#what-we-verified) · [Reproduction](#reproduce-the-study)

**The best local candidate keeps the original 75/25 architecture.** The updated blend scored **6.103314 MAE** on dates 330–449 and **5.828436** on dates 450–479. Its neural component is the reference TCN at epoch five, or **A5**, trained on about 1.32 million labels per window. It uses 1,252 fields without the tree forecasts. The saved 1,384-input CatBoost still supplies 75% of the prediction.

Three comparisons answer different questions. Each score is a mean absolute error in basis points. Lower is better.

| Comparison | Neural training and scoring | What it can tell us |
| --- | --- | --- |
| [Four-window search](#does-a-more-complex-network-help) | 100 fits, five networks × five configurations × four windows, 1,384 fields, one seed | Can earlier windows guide settings for the next window? |
| [Later check](#did-the-results-carry-forward) | 60 fits, five networks × two settings × two input sets × three seeds | Do the choices transfer to the next 30 dates and to inputs without tree forecasts? |
| [Matched TCN replay](#rechecking-the-original-ensemble) | 21 additional fits on the earlier dates, 1,252 fields and three seeds | What changes when we update the original blend while keeping its inputs, tree and seed count fixed? |

We chose the replay after inspecting the later check. The forward dates retain their chronological order, but all five periods have influenced the research. None is a fresh leaderboard test.

## Does a more complex network help?

**Training duration changed the ranking.** Each network used every eligible label in the preceding 120 days, about 1.32 million per fit. Across 25 configurations and four windows, the best of three saved checkpoints came at epoch two in 73 fits, epoch four in 24 and the final epoch in only three. That is evidence against routinely training to the end of these schedules. Epochs one and three were unobserved.

**The smallest profile B won all five comparisons at the final epoch. The wider profile C won all five at epoch two.** The causal TCN illustrates the risk of deciding from either snapshot alone. C scored 6.112693 at epoch two and 6.133485 at epoch seven. Its earlier score was the best of 75 pooled comparisons, so it is an optimistic estimate for a model chosen after the search.

**The result depends on the objective.** On the full panel, the TCN selected from earlier windows gave the best forward blend at **6.105225 MAE**. The reference blend was close at **6.105700** and pulled ahead on the next 30 days. The separate three-seed replay below uses the same inputs as the original ensemble.

![Pooled validation MAE at epochs two, four and the end of each schedule, for each network.](assets/neural/tuning/checkpoints.png)

[Interactive checkpoint curves](assets/neural/tuning/checkpoints.html)

### Final epoch for each configuration

Each cell gives mean absolute error (MAE) in basis points, pooled over the same 1,319,944 finite validation targets. Bold marks the lowest final-epoch MAE in each row. This comparison uses a common initialization seed. It describes the search and includes the full training schedule of each configuration.

<!-- terminal -->

| Model | A | B | C | D | E |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.128083 | **6.124323** | 6.135815 | 6.140533 | 6.132046 |
| Causal TCN | 6.125668 | **6.122558** | 6.133485 | 6.138724 | 6.129342 |
| Attention | 6.125774 | **6.125729** | 6.139886 | 6.145694 | 6.133066 |
| GRU | 6.127991 | **6.124176** | 6.134998 | 6.139411 | 6.129040 |
| Peer GNN | 6.126435 | **6.122780** | 6.134214 | 6.140318 | 6.130494 |

<!-- end terminal -->

![Final-epoch MAE for all 25 combinations. Shading compares each profile with A in its row.](assets/neural/tuning/profiles.png)

[Interactive comparison](assets/neural/tuning/profiles.html) · [All checkpoint results by window](assets/neural/tuning/curves.csv) · [Parameter counts and run times](assets/neural/tuning/fits.csv)

### Choosing before each window

A label such as **B4** means profile B stopped after epoch four. Each dated column shows the choice made from earlier windows alone. The next three columns give pooled MAE. **A5** always trains the reference to epoch five. **Stop only** keeps A and chooses among epochs two, four and five. **Tuned** can change both profile and epoch. The final column locks a choice for the next 30 days.

<!-- selection -->

| Model | 330 | 360 | 390 | 420 | A5 | Stop only | Tuned | Locked for 450 |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| Residual MLP | A5 | B4 | A2 | D2 | 6.128083 | 6.118123 | 6.119388 | C2 |
| Causal TCN | A5 | D4 | D4 | D4 | 6.125668 | 6.116008 | 6.118303 | D4 |
| Attention | A5 | B4 | B4 | B4 | 6.125774 | 6.117440 | 6.120106 | C2 |
| GRU | A5 | B2 | D4 | D4 | 6.127991 | 6.117377 | 6.122466 | C2 |
| Peer GNN | A5 | B4 | D4 | B4 | 6.126435 | 6.117247 | 6.121369 | D2 |

<!-- end selection -->

The decision rule starts with A5 on dates 330–359. That window contributes zero gain by construction. The later decisions compare the candidate checkpoints on the same dates. The rule favors the smallest parameter count within one paired standard error of the lowest prior MAE. It breaks ties by earlier stopping and then lower loss. Each standard error comes from differences over consecutive five-day blocks. This is a preference for simpler models when the evidence is weak. It cannot eliminate selection bias or establish that two models are equivalent.

Changing the profile and stop time improved on A5 by **0.005066 to 0.008695** across the five architectures. But the simpler stop-only rule selected A2 after the first window for all five and beat the full search by **0.001265 to 0.005089**. We added this diagnostic after noticing errors rising late in training. Its choices respect chronology, but the decision to examine it was exploratory.

[Forward decisions, window scores and paired differences](assets/neural/tuning/forward.csv)

## Which network helps CatBoost?

Hold the original 1,384-field CatBoost forecast fixed at 75% and replace only the 25% neural component. The original blend scored **6.110462** and CatBoost alone scored **6.114594**. New networks use one seed on the full feature panel here. The original TCN averaged three seeds on the smaller panel. These comparisons measure a change in the whole neural training recipe. They cannot isolate the effect of using more data.

<!-- mixes -->

| Neural component | A5 | Stop only | Tuned | Tuned gain vs original | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | 6.106026 | 6.108938 | 6.108613 | +0.001848 | +0.001280 to +0.002403 |
| Causal TCN | 6.105700 | 6.108473 | 6.105225 | +0.005236 | +0.004309 to +0.006170 |
| Attention | 6.106726 | 6.109232 | 6.108530 | +0.001931 | +0.001333 to +0.002524 |
| GRU | 6.105852 | 6.108749 | 6.107904 | +0.002558 | +0.001797 to +0.003326 |
| Peer GNN | 6.105841 | 6.108686 | 6.107689 | +0.002773 | +0.001869 to +0.003721 |

<!-- end mixes -->

The tuned TCN blend scored **6.105225**. It beat the original blend on 92 of 120 dates. Its advantage varied considerably across windows.

| Dates | TCN setting | CatBoost | Original blend | Updated blend | Gain vs original |
| --- | --- | ---: | ---: | ---: | ---: |
| 330–359 | A5 | 6.154360 | 6.149447 | 6.142402 | 0.007045 |
| 360–389 | D4 | 6.391403 | 6.386527 | 6.377632 | 0.008895 |
| 390–419 | D4 | 6.320511 | 6.317101 | 6.312863 | 0.004238 |
| 420–449 | D4 | 5.592149 | 5.588817 | 5.588049 | 0.000768 |

**How much did tuning add?** Using A5 throughout already scored 6.105700. Switching to D4 after the first window gained just **0.000475** more, with a paired 95% interval from −0.000132 to +0.001104. For all four other networks, the A5 blend beat the tuned blend. The larger training sample, input panel and optimizer changes are shared by both strategies.

**Why do rankings change?** The stop-only TCN was better alone by 0.002295, yet its blend was worse by 0.003247. A network can offset errors the tree makes even when it has higher standalone MAE. We selected each network by its own earlier MAE and kept the blend weights fixed. Ranking the blends across networks is a separate exploratory comparison.

[Paired comparisons against the original blend and CatBoost](assets/neural/tuning/forward_blends.csv)

## Did the results carry forward?

We used 330,000 labels on dates 450–479 after locking the five choices. Earlier project experiments had already used this period. We averaged forecasts from seeds 2026, 2027 and 2028 before computing MAE. **Stop only** uses the second checkpoint from each A5 run. Each **blend** uses 75% CatBoost and 25% of the indicated network. Positive gains mean lower MAE than the [original three-seed blend](Kaggle-Inference.md#which-score-is-which) at **5.835927**.

### All 1,384 fields

<!-- full -->

| Model | Setting | A5 | Stop only | Tuned | Blend A5 | Blend stop | Blend tuned | Tuned gain vs original blend |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | C2 | 5.852541 | 5.840423 | 5.837260 | 5.831307 | 5.835688 | 5.835167 | +0.000760 |
| Causal TCN | D4 | 5.852031 | 5.839125 | 5.846643 | 5.830736 | 5.835172 | 5.831519 | +0.004408 |
| Attention | C2 | 5.851632 | 5.839389 | 5.839025 | 5.832097 | 5.835690 | 5.835807 | +0.000120 |
| GRU | C2 | 5.849525 | 5.839358 | 5.836775 | 5.830530 | 5.835381 | 5.835072 | +0.000856 |
| Peer GNN | D2 | 5.851140 | 5.840732 | 5.839660 | 5.831619 | 5.835916 | 5.835619 | +0.000309 |

<!-- end full -->

The GRU at C2 scored **5.836775** alone, just ahead of the MLP at C2. Both edged past the saved tree on this block. The TCN at D4 trailed both alone but gave the lowest MAE among the five tuned blends. Its improvement over the original ensemble was **0.004408** on 18 winning dates out of 30, with a 95% interval of **0.000610 to 0.008831**. The A5 blend did better than the tuned blend in every row of this table. For the TCN the difference favored A5 by **0.000783**.

### The 1,252 fields without CatBoost forecasts

This checks whether the selected settings transfer when we remove the tree forecasts, related derivatives and controls. The smaller panel uses the same settings selected on the larger one. We did no second search on the later data.

<!-- clean -->

| Model | Setting | A5 | Stop only | Tuned | Blend A5 | Blend stop | Blend tuned | Tuned gain vs original blend |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Residual MLP | C2 | 5.848816 | 5.849804 | 5.849723 | 5.829039 | 5.835569 | 5.835745 | +0.000182 |
| Causal TCN | D4 | 5.845914 | 5.850391 | 5.846475 | 5.828436 | 5.835443 | 5.830233 | +0.005694 |
| Attention | C2 | 5.849669 | 5.851410 | 5.851109 | 5.830321 | 5.836337 | 5.836073 | -0.000146 |
| GRU | C2 | 5.846921 | 5.849786 | 5.849254 | 5.829090 | 5.835555 | 5.835410 | +0.000517 |
| Peer GNN | D2 | 5.847640 | 5.849302 | 5.850941 | 5.828808 | 5.835482 | 5.836057 | -0.000130 |

<!-- end clean -->

The best result here combined CatBoost with the **A5 TCN on 1,252 fields**. It scored **5.828436**, beating the original blend on **29 of 30 dates**. The gain was 0.007492, with a paired 95% interval of 0.005641 to 0.009758. D4 on the same panel scored 5.830233. Removing the tree-related inputs lowered both standalone and blend MAE for all five A5 networks. The effect depended on the training settings. Among the five tuned networks only the TCN improved on both measures when we removed those inputs.

Both tables use the saved full CatBoost control at **5.838290 MAE**. Its original fit used 250,000 labels. Each ensemble gives it 75% weight and the neural forecast 25%. This tests the incremental value of the network relative to that particular tree. Differences in training volume limit standalone comparisons between the two model families.

![Paired improvements over the original 75/25 blend for each of the three training strategies with and without tree-derived inputs.](assets/neural/tuning/confirmation.png)

The intervals resample entire five-day blocks 5,000 times, pairing both forecasts on the same rows. There are just six blocks in the later window. Treat the intervals as descriptive, particularly when comparing many candidates. Seed replication measures optimization variability. It does not create additional market histories.

[Interactive intervals](assets/neural/tuning/confirmation.html) · [Later results](assets/neural/tuning/confirmation.csv) · [Comparisons with the original blend](assets/neural/tuning/later_blends.csv) · [Individual seed results](assets/neural/tuning/seeds.csv)

## Rechecking the original ensemble

We kept the original 1,252 neural fields, three seeds, CatBoost forecasts and 75/25 weights. The updated training recipe uses every eligible label, batches of 40 snapshots and weight decay only on parameters with at least two dimensions. We compared fixed A5 with the choices already made from the full panel. Both start with A5, so the first window needs three fits and each later window needs six.

<!-- replay -->

| Dates | Original blend | Updated A5 blend | Earlier choice | Updated tuned blend |
| --- | ---: | ---: | --- | ---: |
| 330 to 359 | 6.149447 | 6.140830 | A5 | 6.140830 |
| 360 to 389 | 6.386527 | 6.378491 | D4 | 6.377321 |
| 390 to 419 | 6.317101 | 6.309482 | D4 | 6.310021 |
| 420 to 449 | 5.588817 | 5.584499 | D4 | 5.585179 |
| Pooled | 6.110462 | 6.103314 | — | 6.103327 |

<!-- end replay -->

**The updated recipe helped consistently.** A5 beat the original blend on 118 of 120 dates. Its pooled gain was **0.007147 bps** with a paired 95% interval of **0.006486 to 0.007752**. Relative to the full tree, it gained **0.011280 bps** and won on 117 dates. A control that simply multiplied the tree forecast by 0.75 scored **6.122845**. The neural forecast adds value beyond that particular reduction in prediction size.

**The choice between architectures is much closer.** The prior rule moved to D4, a four-block head with 31 ticks of history, after the first window. Compared with fixed A5, it won one window, tied one by construction and lost two. Its pooled gain was **−0.000012 bps**, with an interval from **−0.000268 to +0.000249**. This is weak evidence for choosing between them. On days 450–479 the A5 blend beat D4 by 0.001798 bps and won on 22 dates.

[Scores by window and seed](assets/neural/tuning/replay_windows.csv) · [Pooled paired differences](assets/neural/tuning/replay.csv) · [Window controls and intervals](assets/neural/tuning/controls.csv)

### Where did the gains come from?

![The updated A5 ensemble beat the original on 118 of 120 dates and 29 of 30 later dates. The chart below breaks gains into three auction phases.](assets/neural/tuning/replay.png)

[Interactive daily and phase results](assets/neural/tuning/replay.html) · [Daily MAE](assets/neural/tuning/daily.csv) · [Auction phases](assets/neural/tuning/phases.csv)

The chart uses the **original blend** as its reference. The next table uses **full CatBoost** to check whether the TCN helped at each stage. Positive numbers are reductions in MAE. Each row pools finite labels within the stated clock range.

<!-- phases -->

| Dates | Seconds | Labels | Original gain | A5 gain | Prior choice gain |
| --- | --- | ---: | ---: | ---: | ---: |
| 330 to 449 | 0-290 | 719,969 | +0.005384 | +0.012211 | +0.011395 |
| 330 to 449 | 300-480 | 455,981 | +0.004091 | +0.011017 | +0.011395 |
| 330 to 449 | 490-540 | 143,994 | -0.001995 | +0.007457 | +0.010226 |
| 450 to 479 | 0-290 | 180,000 | +0.003170 | +0.009880 | +0.005873 |
| 450 to 479 | 300-480 | 114,000 | +0.002935 | +0.009281 | +0.009782 |
| 450 to 479 | 490-540 | 36,000 | -0.003488 | +0.011538 | +0.013504 |

<!-- end phases -->

The original TCN hurt the tree in the final six updates, where the future WAP falls outside the visible auction history. A5 improved on the tree in that segment in all five periods. D4 beat A5 there in each of the four periods in which both ran. We identified the pattern retrospectively. The 300–480 second segment deserves caution too. On days 420–449 the updated blend gained only **0.000655 bps** over the original there.

The 101-input CatBoost was particularly competitive on days 420–449. A5 beat it by **0.000467 bps** on average and won 17 of 30 dates. The paired interval ranged from **−0.003145 to +0.004553**. Keep that baseline when deciding whether more feature computation is justified.

### Which checkpoint belongs in the blend?

![Gains over full CatBoost for the standalone TCN and its 25% blend. The earlier-window rule had the strongest standalone result across the four windows, while A5 gave the lowest blended error.](assets/neural/tuning/partners.png)

[Interactive checkpoint comparison](assets/neural/tuning/partners.html)

On the four replay windows the earlier-window rule beat A5 alone by **0.006539 bps** (6.109051 versus 6.115590). The advantage disappeared in the blend. Within profile A, the fourth epoch was better alone than the fifth, yet replacing A4 with A5 reduced blend MAE in every window, including the later check.

For centered tree forecast $b$, neural forecast $p$ and target $y$, the blend error is

$$
\left|0.75(b-y)+0.25(p-y)\right|.
$$

A prediction on the opposite side of the target can offset a tree error. The sign and size of the paired errors matter. Standalone MAE discards the sign, so it misses part of what makes a forecast useful in the ensemble.

## Learnings and recommendations

| Decision | Evidence and implication |
| --- | --- |
| Use A5 as the ensemble baseline | Retain the 15-tick causal TCN, three 128-unit residual blocks, GELU, 10% dropout and a five-epoch OneCycle schedule peaking at 0.001. Three seeds on the 1,252-field panel scored 6.103314 together. The three single-seed blends ranged from 6.103514 to 6.103923. |
| Score the intended prediction during tuning | The simpler stopping rule won all five standalone forward comparisons. On days 450–479 the A5 blend beat the tuned blend for all ten model and panel combinations. Select on the paired change in blend MAE when the tree will be present at inference. |
| Keep a standalone challenger | On the later full panel the wider GRU at C2 scored 5.836775, closely followed by the MLP at 5.837260. The MLP is a useful control for how much the recurrent encoder adds. The attention and peer models gave no clear reason to replace the TCN in the blend. |
| Separate training volume from optimization | The updated A5 recipe changed sample count, batch size and decay together. A controlled scaling test would fix the optimizer and number of updates before varying the training rows. This study cannot assign the observed gain to a single change. |
| Test one clock-dependent alternative on fresh dates | Keep A5 through second 480 and use D4 only for seconds 490–540, with the same tree and 25% neural weight. Freeze this rule before scoring. Compare whole-auction MAE and late MAE against A5, report day-level uncertainty and measure the extra inference cost. Until then, use fixed A5. |

## What changes between configurations?

All five architectures use a residual MLP for auction features, with layer normalization and stock and categorical embeddings. The four contextual models add a projected vector to the MLP input. Read each column as a bundled training choice. A win for one profile cannot be attributed to a single activation, layer or learning rate.

| Profile | Head width / blocks | Activation | Dropout | Stock / category embedding | Peak LR | AdamW decay | Annealing | Epochs |
| --- | --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| A · reference | 128 / 3 | GELU | 10% | 8 / 2 | 0.0010 | 0.010 | OneCycle | 5 |
| B · smaller | 96 / 2 | SiLU | 6% | 8 / 2 | 0.0016 | 0.003 | Cosine | 6 |
| C · wider | 192 / 3 | GELU | 18% | 16 / 3 | 0.0007 | 0.020 | OneCycle | 7 |
| D · deeper | 128 / 4 | ReLU | 15% | 12 / 2 | 0.0009 | 0.015 | Linear | 8 |
| E · more regularization | 160 / 3 | SiLU | 25% | 16 / 2 | 0.0012 | 0.040 | Cosine | 8 |

| Encoder | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| TCN channels / ticks | 32 / 15 | 24 / 7 | 48 / 15 | 32 / 31 | 40 / 21 |
| TCN dilations | 1, 2, 4 | 1, 2 | 1, 2, 4 | 1, 2, 4, 8 | 1, 2, 3, 4 |
| GRU hidden units / layers / ticks | 64 / 1 / 15 | 48 / 1 / 7 | 96 / 1 / 25 | 64 / 2 / 31 | 80 / 2 / 15 |
| Attention width / heads / layers | 64 / 4 / 2 | 48 / 3 / 1 | 96 / 6 / 2 | 64 / 4 / 3 | 80 / 5 / 2 |
| Graph peers / message layers | 8 / 2 | 4 / 1 | 12 / 2 | 16 / 3 | 6 / 2 |

The TCN uses valid three-tick kernels. Its receptive field is $1+2\sum_j d_j$. Both temporal encoders stop at the current update and zero-pad across day boundaries. The GRU retains its usual gates. The activation column refers to the residual head and to configurable feed-forward, convolution and message layers. Dropout applies to residual blocks, attention layers and between stacked GRU layers. The graph uses the strongest absolute training-period residual-return correlations, with absent peers masked and weights renormalized. Attention masks absent stocks.

## How we kept tuning chronological

| Evaluation dates | Training dates | Distinct labels used in the fit | Purpose |
| --- | --- | ---: | --- |
| 330–359 | 210–329 | 1,315,269 | Start with A5 and collect checkpoint scores |
| 360–389 | 240–359 | 1,316,919 | Select using the first window |
| 390–419 | 270–389 | 1,318,514 | Select using the first two windows |
| 420–449 | 300–419 | 1,319,889 | Select using the first three windows |
| 450–479 | 330–449 | 1,319,944 | Confirm the choices using three seeds |

- **Training data.** Each fit uses every eligible label in the original 120-day history. This is about 5.3 times the old training sample. It preserves the original recency horizon. We did not test whether the same settings work with all 481 days in one fit. Adjacent training windows overlap.
- **Available information.** The [1,384 inputs](assets/neural/inputs.csv) include historical out-of-fold forecasts from models trained with their original budgets. The [daily calibration and scale features](Target-Informed-Feature-Engineering.md#what-can-actually-enter-x) may update from released prior-day targets during validation. No same-day target enters the predictors. Hold network parameters fixed throughout each 30-day window.
- **Preprocessing.** Fit continuous normalization, missing indicators, categorical vocabularies and peer graphs on the training window. Use signed log transforms for size fields, cap normalized values at six standard deviations and reserve an unknown-category code. The current auction snapshot includes stocks without labels.
- **Training.** Shuffle snapshots as units in batches of 40, keeping all eligible stocks together. Minimize stock–phase weighted absolute error. Use AdamW, no decay on bias and normalization vectors, mixed precision and gradient-norm clipping at one. OneCycle reaches its peak after 12% of updates. The linear and cosine schedules warm up for 8% and end at 2% of the peak. Profile A keeps the original architecture. The earlier sampled study used 100 snapshots per batch and applied decay to all parameters. Two epochs here and five in that study both give 330 optimizer updates, with very different numbers of examples per update.
- **Scoring.** Center forecasts on the visible basket using the historical index weights. Give every finite validation target equal weight. Save predictions at the second, fourth and last epoch of each screening run. Evaluate the same 25 configurations in each of the four windows with seed 2026. A shorter selected run uses the prefix of the original learning-rate schedule. For D4, construct the eight-epoch schedule and stop at epoch four. Compressing the schedule into four epochs would change the experiment.
- **Interpretation.** The primary estimate of the tuning procedure comes from the earlier-window choices. The best pooled checkpoint is a search result. The later check tests whether the selected settings carry forward under several initializations. None of these figures is a Kaggle leaderboard result.

## What we verified

We checked **181 fits and 465 saved forecasts** against the original training CSV. The [verification log](assets/neural/tuning/verification.csv) records the checks by window. Each forecast file holds one prediction per visible row for a particular checkpoint.

- **Dates and keys.** Rebuild each 120-day training set and the next 30-day grid from the raw stock, date and second keys. Match every label, split and array position. Across the four windows, 56 of 1,320,000 visible rows lack labels. They stay in the basket for centering and drop out of scoring. All 330,000 later targets are finite.
- **Predictions.** All saved predictions were finite. The largest discrepancy between a recorded MAE and the score recomputed from the CSV was below $2\times10^{-15}$ bps. The largest absolute weighted basket mean after centering was below $1.5\times10^{-7}$ bps.
- **Selection and benchmarks.** Recompute each earlier-window decision, compare it with the saved choices and match the archived tree and TCN keys to the new rows. Average predictions across seeds before computing loss. Pool by label count, including when summarizing daily or phase scores.

These checks verify the saved predictions and score calculations. They cannot establish how much of the gain will transfer to a new market regime or to a newly trained CatBoost model.

## Reproduce the study

Use the original [feature and forecast archives](Deep-Learning-Models.md#reproduce-the-run), including the [450–479 follow-up](Kaggle-Inference.md#reproduce-the-private-bundle). Run these commands from the project root with the local GPU environment. The panel builder keeps the old sampled panels intact. Use a separate artifact directory for a changed configuration grid or input archive.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
foreach ($s in 330,360,390,420,450) {
    uv run --locked --no-sync python -m analysis.tune_panels $s
}
uv run --locked --no-sync --with $torch python -m analysis.tune_train
uv run --locked --no-sync --with $torch python -m analysis.tune_select
uv run --locked --no-sync --with $torch python -m analysis.tune_report
uv run --locked --no-sync --with $torch python -m analysis.tune_replay
uv run --locked --no-sync --with $torch python -m analysis.tune_audit
uv run --locked --no-sync --with $torch python -m analysis.tune_charts
uv run --locked --no-sync --with $torch python -m analysis.tune_tables
uv run --locked --no-sync --with $torch python -m pytest -q
~~~

[Panels](../../analysis/tune_panels.py) · [Model code](../../analysis/tune_models.py) · [Training](../../analysis/tune_train.py) · [Selection](../../analysis/tune_select.py) · [Scoring](../../analysis/tune_report.py) · [Replay](../../analysis/tune_replay.py) · [Tests](../../tests/test_tuning.py) · [Configuration file](assets/neural/tuning/profiles.json)

To verify existing forecasts without retraining, start at `analysis.tune_report`, add `--score-only` to the replay command, then run the [raw-label checks](../../analysis/tune_audit.py), charts, tables and tests. The local `artifacts/neural-tuning/` directory holds the panels, keyed forecast order, per-run predictions and locked choices. Only aggregates are published here. GPU arithmetic can change close rankings between reruns.
