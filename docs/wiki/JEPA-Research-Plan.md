# JEPA research plan · ten auction experiments

[Research hub](JEPA.md) · [Theory](JEPA-Theory.md) · [Results and reproduction](JEPA-Experiments.md) · [Run manifest](assets/jepa/fits.csv)

The program has three objectives. Improve the [current MAE benchmark](Outliers-and-Robust-Learning.md), find useful representations for downstream learners, and understand which parts of auction dynamics are predictable. A result may warrant one use and fail the others. This document distinguishes the executed pilot from proposed follow-ups. The development dates have already informed earlier decisions. This is an exploratory design.

## Three ways to use the input panel

| Panel | What the pilot feeds the network | Scientific question |
|---|---|---|
| 13 original fields | 11 measurements with 11 missingness indicators, plus stock and tick identifiers for the supervised head | How much structure can we learn from market observations alone? |
| 101 [engineered inputs](../../analysis/optiver_catboost.py) | The existing wide tree definitions, including price gaps, lagged flow, depth, book changes and market context | Does self-supervision still help after giving the learner interpretable economic features? |
| 1,384 [archived inputs](assets/neural/inputs.csv) | Full numeric and categorical panel, including learned features, prior forecasts and [released target history](Target-Informed-Feature-Engineering.md) | Can a compact network use or compress what we already engineered? |

Use the raw panel for identification of the pretext mechanism. It includes all available raw training observations even if the competition label is missing. The engineered training archives retain eligible supervised rows. Their coverage and prior information differ. The full panel embeds knowledge from earlier labels, so its representation study cannot demonstrate label-free learning. In every panel, the latent loss itself receives no competition label. For a pure cross-panel comparison, next intersect training availability and remove every label-dependent input, then add those back as a separate arm.

## Three architecture tracks

| Track | Context encoder | Why this test | Control |
|---|---|---|---|
| 1 · Temporal baseline | Compact causal TCN. Three kernel-3 convolutions with dilations 1, 2 and 4, GELU and left padding. Residual from current token. | A 15-snapshot receptive field covers short pressure runs and reversals. | Same initialized encoder trained exclusively on labels for four and eight epochs. |
| 2 · Attention and graph alternatives | One four-head causal temporal attention block with learned tick positions, or a TCN with one weighted peer message. | Distinguish the potential value of a longer intraday history from the value of other stocks. | Compare each to its own supervised baselines. The attention model sees up to 55 ticks. It does not attend across stocks. |
| 3 · Auction-specific network | Separate book and auction stems, sigmoid gate per channel, causal TCN, then a learned linear mix of market, peer contrast and local residual. | Can we preserve stock-specific pressure while exploiting common demand? | Compare to supervised twins and to the same encoder with the ordinary 60-second pretext. |

All context states have 32 channels. The TCN shares the lag design of the [A5 study](Neural-Configuration-Study.md), with a new compact readout and input treatment. These are separate experimental models. Comparing absolute scores across backbones mixes architecture, capacity, history and compute. The within-backbone comparison is primary.

The pilot crosses **all four encoders on raw inputs** and **all three panels with the TCN**. This isolates two axes with 30 configurations per origin. It does not claim a full encoder × panel × objective grid. Run the full crossing only for effects that survive their matched controls.

## Common design

![Four rolling training and validation windows](assets/jepa/windows.png)

[Interactive schedule](assets/jepa/windows.html) · [Validation rules](Validation-and-Baselines.md)

| Origin | Train and pretrain | Forward assessment | Training labels | Validation labels |
|---:|---:|---:|---:|---:|
| 330 | 210–329 | 330–359 | 1,315,269 | 330,000 |
| 360 | 240–359 | 360–389 | 1,316,919 | 329,945 |
| 390 | 270–389 | 390–419 | 1,318,514 | 330,000 |
| 420 | 300–419 | 420–449 | 1,319,889 | 329,999 |

For each origin rebuild the encoder, target branch, optimizer, normalization, graph and probe using its 120 historical days. Keep them fixed for the following 30. Previously released daily history can update under the original panel rules. Use every eligible training label. Use only exact same-day pairings on the 10-second grid. Missing observations stay absent. The final six ticks can train the supervised loss even though the 60-second view is unavailable. Include all 200 visible stocks in the common basket correction, then score the 1,319,944 finite targets across the four windows.

### Reading the comparisons

- **S4** uses four supervised epochs from the common initialization. **S8** uses eight on a single longer schedule. **P4 + S4** uses four pretraining epochs, then a fresh optimizer for four supervised epochs. S4 matches label exposure, S8 matches day updates. Neither controls every difference in schedule, wall time or capacity.
- **Primary contrast** for each learned state is pooled paired MAE gain over its own S4 and S8. Also score the effect of allocating 10% of the [existing blend](Outliers-and-Robust-Learning.md) to the new forecast, including the exact same allocation to each supervised counterpart. Determine whether any benefit is specific to pretraining.
- **Secondary evidence** includes within-phase gains, the training-defined top 1% absolute-return tail, frozen-state readouts, effective rank, carry-forward skill, tree transfer and training cost. Positive paired gain means less error. Always show the per-window signs. Averages can hide a regime reversal.
- **Mechanism controls** use identical training dates and an identical downstream task. In `raw` the predictor estimates the 22 normalized raw channels including missingness directly. In `shuffle` the teacher targets rotate by a nonzero stock offset within the same tick. That preserves the time and common component.
- **Scope of inference.** Fixed seed 2026 for the pilot. Uncertainty from date blocks does not include seed selection, hyperparameter search, or a genuinely new market regime. The next confirmation should lock the procedure, average multiple seeds and compare it on untouched forward data. The later dates 450–479 have already been explored in earlier projects.

## Ten research avenues

Each entry gives the economic hypothesis, the implemented comparison, a criterion that would weaken the idea and the next informative ablation. [Results](JEPA-Experiments.md#decisions-by-avenue) use the same IDs. The [model code](../../analysis/jepa_models.py) defines masks and the [runner](../../analysis/jepa_train.py) enumerates fits.

### J01 · Temporal prediction

**Hypothesis.** A latent forecast of the next minute can learn persistence of unmatched demand and liquidity replenishment that a scalar noisy return label teaches inefficiently.

**Pilot.** Predict the stock's teacher embedding at $t+60$ from its own history. Compare `future` with S4, S8, `raw` and `shuffle`. Apply the first three experiments on each panel. On raw data, score latent carry skill, frozen probes and CatBoost transfer. The pure representation question concerns checkpoints saved before any supervised gradient.

**Decision.** A gain only over S4 could reflect additional training. A gain over both supervised controls that also beats raw forecasting and the stock rotation is a better reason to invest. Next match elapsed budgets, restart the supervised optimizer at epoch four, and compare a fixed teacher, moving teacher and predictor without variance penalties one factor at a time.

### J02 · Cross-sectional masking

**Hypothesis.** Other stocks can reveal a constituent's state when common auction pressure affects economically related names.

**Pilot.** At every update, hide one stock-ID residue class modulo four for all 55 ticks. The excluded quarter can neither supply a message nor expose its own input. Predict their same-tick teacher state from the remaining graph. Fit the eight neighbors per stock on absolute historical correlations of 10-second WAP returns after removing the equal-weight market, using at least 1,000 joint observations. Exclude self-links and renormalize over visible senders. Missing support gives a zero message.

**Decision.** Compare `graph_peer` against graph S4, S8 and `graph_future`. If common clock effects explain the task, a simple market broadcast may suffice. Next compare random degree-matched graphs, signed edges, market-only messages and 10%, 25%, 50% masking with random groups. Report hidden-cell reconstruction versus visible-peer mean separately before claiming imputation utility.

### J03 · Spatiotemporal prediction

**Hypothesis.** Broad pressure can precede a local quote response. Information may come from the stock's longer path, current peers, or the relationship between the order book and auction process.

**Pilot.** Hold the $+60$ target fixed. Compare TCN, temporal attention, peer TCN and the custom gated market/peer/stock network. Use the same raw view and each model's own S4 and S8. Graph messages use only same-tick or earlier history. The target branch receives the future snapshot of the stock.

**Decision.** A superior standalone graph can be useful even if graph JEPA adds nothing. To test propagation, delay peer inputs by 10 and 30 seconds, shuffle neighbors, compare common-only and local-only messages, and truncate attention to 15 ticks. Same-tick co-movement alone cannot establish economic leadership.

### J04 · Masked feature families

**Hypothesis.** Price dislocations and depth adjustments encode complementary aspects of liquidity.

**Pilot.** Alternate the six prices (reference, far, near, bid, ask and WAP) against four sizes and the imbalance side. Hide the complementary family on each branch across the day. Zero the hidden values and mark their flags missing irrespective of actual availability. Predict the other view at the same tick. Use raw inputs to avoid leaking a hidden price through an engineered ratio.

**Decision.** Compare `masked` with temporal JEPA, S4, S8 and J06. Predictability of the price-release schedule alone is a shortcut. Next use separate one-way losses, missingness-only inputs and contiguous field dropout at deployment. Test observed-only errors as well as all rows. A useful masking policy should survive the return to fully visible inputs.

### J05 · Multiple horizons

**Hypothesis.** A one-tick view emphasizes queue response, a three-tick view reveals pressure persistence, and six ticks align with the relative-return horizon.

**Pilot.** TCN `fast`, `mid` and `future` predict $+10,+30,+60$ seconds. `multi` uses one predictor conditioned on the horizon and equal weight per horizon after dividing by its own valid pair count. In a complete auction, these views have 54, 52 and 49 possible origins. Compare joint and separate pretraining at identical day updates.

**Decision.** Shorter horizons can win by copying the present. Require readout or target gains over persistence and the 60-second control. Next restrict all arms to common origins, try shared versus separate heads, and only then test 120 and 180 seconds. Include a common wall-time budget because the multi-horizon predictor does more work per update.

### J06 · Order book and auction as two views

**Hypothesis.** Displayed depth and auction supply interact. An order book aligned with auction demand may anticipate continuation, while opposite pressure may indicate absorption.

**Pilot.** Alternate the bid, ask, their sizes and WAP against the imbalance amount and side, matched size, reference, near and far. Predict the other view at the same tick. Compare `views` with the price/size partition in J04 and the future task in J01. The two groups share no literal input field. Economic dependencies and timing shortcuts remain.

**Decision.** Examine changes in book and auction pressure separately. A gain in only one may justify an asymmetric task. Next fit book → auction and auction → book independently at 0, 10 and 60 seconds. Compare explicit sign-agreement and dislocation features. Suppress cues from scheduled missingness to isolate price content.

### J07 · Event-conditioned prediction

**Hypothesis.** The first release of indicative prices around second 300 may reveal how pre-release pressure will clear. Six origins before the event might have different economic content from an ordinary minute.

**Pilot.** For `release` use origins 240, 250, …, 290 with **one common teacher time of 300**. For `placebo` use 180, …, 230 → 240. Supply the actual offset for each origin. The latent discrepancy covers these pairs alone, while the representation regularizers still use all visible day tokens. Score both downstream models on the same 240–290 slice and all scored rows. Economic probes at these origins predict ordinary 60-second changes.

**Decision.** Require an event-specific advantage over placebo **and** ordinary forecasting. The six targets per stock-day repeat one observation. Treat events as clustered. Next match the number of pairs with random event times, mask the release flags, separate near and far innovations and report results by original dislocation.

### J08 · Hierarchical market, peer and stock states

**Hypothesis.** Explicitly separating common activity from a stock-specific residual can reduce interference between economic scales.

**Pilot.** The auction encoder already uses market and peer contrasts. On top of its ordinary future loss, `hierarchy` adds the mean MSE of three linear outputs predicting $m$, $p_i-m$ and $u_i-p_i$ at $t+60$. Here $m$ is the equal-weight mean of visible teacher tokens and $p_i$ the graph average. The three sum to $u_i$. Compare `auction_hierarchy` directly with `auction_future`.

**Decision.** Gains could arise from extra heads or a different gradient scale. Test repeated identical targets in three equal-capacity heads, normalize target variances, vary the auxiliary weight, and compare graph peers to weight classes from the [index catalogue](Synthetic-Index-Catalog.md). Interpret a hierarchy only if it survives those controls.

### J09 · Market-relative representations

**Hypothesis.** The label discounts common movement. A teacher that suppresses market-wide levels may retain relatively more stock-specific information.

**Pilot.** Center the $+60$ teacher states over currently observed constituents at the target tick, $u_i-\bar u$. The TCN still sees only the stock's own causal history. This differs from J08's separate heads. Compare `relative` to `future` with exactly the same output centering. No future mean enters the context network.

**Decision.** Evaluate target accuracy and sensitivity to broad versus idiosyncratic moves. If the relative representation loses, common factors might still condition the stock response. Next compare fold-recovered index weights, equal weights, leave-one-out peers and a two-head common/residual model. Keep coverage and weight estimation strictly historical.

### J10 · Latent surprise and robustness

**Hypothesis.** A forecast made a minute ago that looks wrong today may flag a state change and increased near-term risk.

**Pilot.** For $t\ge60$, score $D^{-1}\|\widehat u_{t\mid t-60}-u_t\|^2$. Compare the squared teacher displacement and the absolute trailing 10-second WAP return. For each signal use both its level and its log deviation from a historical stock-by-tick mean. Evaluate discrimination of **the next** $|y_t|>20$ bp, average precision, and precision above the training 99th percentile. Separate all, second 300 and 490–540. The event label is used only for evaluation.

**Decision.** An alert should beat the cheap past-move baseline at comparable coverage before we use it as a feature. Next cross-fit the score within history, condition on past volatility and phase, and test a bounded gate on the existing [robust ensemble](Outliers-and-Robust-Learning.md). Evaluate full-population MAE, tail errors and ordinary-row harm. Never remove a scored row using its realized label.

## How to use a successful representation

| Route | Pilot status | Minimum evidence for the next step |
|---|---|---|
| Frozen feature extraction | 32 raw temporal channels appended to the 101-field tree | Beat both that tree and a tree receiving an equally large random state |
| Pretrained temporal encoder | End-to-end fine-tuning across three panels | Beat the matched supervised controls under a second seed and restart schedule |
| New supervised forecast | Four context backbones with the same type of head | Justify added complexity against a simpler supervised forecast |
| Auxiliary training | J08 uses auxiliary latent components during pretraining | Joint label and latent losses during fine-tuning remain open. Compare weights 0, 0.1 and 1 on the same label batches |
| Regime discovery | Surprise and economic probes are diagnostics | Fit clusters on training residual states only. Check stability, phase dependence, label-free interpretation and held-out usefulness versus volatility bins |
| Ensemble component | Fixed 10% allocation to each arm | Beat the incumbent and corresponding supervised addition at the same weight, then test latency and drift |

## Next experiment and stopping rules

1. **Select the mechanism before tuning.** Use the [evidence page](JEPA-Experiments.md) to narrow to a single comparison per objective. Do not promote a winner by its minimum across windows. Discard invalid-timing candidates even if they score well.
2. **Resolve the main confound.** Reuse the same origins for development. Start with S4, S8, S4 + optimizer restart + S4, direct raw prediction and one JEPA candidate. Use at least seeds 2026, 2027 and 2028. Record optimizer steps, actual elapsed time and parameter counts. Compare 16, 32 and 64 dimensions only if the pretext survives controls.
3. **Separate label scarcity from extra compute.** Keep all 120 days for self-supervision and vary supervised history over the most recent 15, 30, 60 and 120 days. Match the supervised-only dates, optimizer budget and exposure in separate controls. Try older raw history in a distinct expanded-data arm. This addresses the specific setting where unlabeled data could change sample efficiency.
4. **Tune without looking ahead.** Inside each 120-day window reserve the last 20 days for schedule and weight selection. Fit the inner representation and all preprocessing on the earlier 100 days. Lock the recipe and refit on 120. For learned gates use strictly earlier out-of-fold states and forecasts on each training block. Embedding coordinates can rotate across refits. Use invariant scores or train a consistent frozen encoder and a downstream learner on separate chronological blocks.
5. **Promote cautiously.** A proposed screening threshold is at least 0.001 bp incremental blend improvement over the incumbent and the corresponding supervised blend, with gains in at least three windows and no persistent last-minute harm. This is an engineering preference, not a significance level. Report seed spread and date-block uncertainty. Confirm on genuinely new dates before recommending deployment.
6. **Replay inference.** Feed batches one tick at a time, reset all state at the day boundary, validate equality to batched causal forecasts and benchmark the full pipeline including feature updates. Cache only past states for surprise. Define a missing-peer fallback, unknown-category handling, and an incumbent-only fallback when the feed fails. No current production or submission path changes in this study.
