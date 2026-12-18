# JEPA experiments · evidence from four forward windows

[Research hub](JEPA.md) · [Theoretical foundation](JEPA-Theory.md) · [Ten hypotheses and ablations](JEPA-Research-Plan.md) · [Reproduce](#reproduce-the-study)

**Keep the supervised 101-field TCN as the next ensemble candidate.** Its eight-epoch forecast at 10% weight lowered local MAE from **6.098856 to 6.095948**. With 60-second JEPA pretraining and the same allocation, MAE was **6.097570**. A representation can anticipate the next auction state without improving the return model enough to justify its cost.

The strongest reason to continue JEPA research is narrower. Asking the model to infer the auction from the order book and vice versa beat short supervised training in every window. The advantage disappeared against longer supervision. This makes label scarcity the next question worth testing.

**What ran.** 30 neural configurations on each of four forward windows, plus two CatBoost feature additions per window. That gives **120 neural fits and eight new trees**. A pretrained fit counts both stages as one run. These counts exclude diagnostic probes and reused forecasts. This is a one-seed pilot on development dates 330–449. Dates 450–479 and the Kaggle leaderboard play no role in these scores.

## Decisions by avenue

Read the [experiment designs](JEPA-Research-Plan.md#ten-research-avenues) alongside these findings. S4 is a four-epoch supervised model, S8 an eight-epoch supervised model. Each pretraining arm runs four pretraining epochs followed by four supervised epochs. **Positive gain means lower forward MAE for the candidate.** Each contrast uses the same evaluation rows.

| Avenue | Measured result | Recommendation |
|---|---|---|
| J01 · Temporal | Raw 60-second JEPA was 0.001356 bp worse than S4 and 0.019189 worse than S8. The full panel gained 0.001218 against S4. | Keep the full-panel result as a capacity and stopping experiment. Skip the raw temporal model for production. |
| J02 · Hidden stocks | Stock masking lost 0.002103 to the same graph forecasting the future, losing every window. | Pause as a return objective. Test actual missing-stock recovery separately. |
| J03 · Spatiotemporal | Among raw one-minute models, attention led at 6.170451. Its own S4 scored 6.169151. The gated auction S8 reached 6.151806. | Compare supervised architectures directly before spending on more elaborate pretraining. |
| J04 · Masked families | The price-versus-size task gained 0.000008 over S4 and lost 0.001871 to the book/auction partition. | Deprioritize generic field masking. Test robustness only if missing groups matter at inference. |
| J05 · Horizons | The 10-second arm beat the 60-second arm by 0.002081 in pooled MAE and won all four comparisons. It still lost 0.017109 to S8. | Use 10 seconds as a short-horizon control in future representation work. |
| J06 · Two views | Book ↔ auction gained 0.001879 over S4, four wins, and lost 0.015954 to S8, zero wins. | **Highest priority JEPA follow-up.** Reduce label availability and compare one-way tasks with explicit pressure features. |
| J07 · Release | Predicting second 300 lost 0.000726 to the 240 placebo overall. Even on pre-release rows the point estimate favored the placebo. | Drop the event-specific objective for now. Keep the event slice for evaluation. |
| J08 · Hierarchy | Adding market, peer and stock losses cost 0.002110 versus ordinary future prediction in the same gated network. All four windows worsened. | Avoid the extra heads unless a capacity-matched, scale-normalized comparison reverses this. |
| J09 · Relative state | Removing the equal-weight common state gained 0.001879 versus the ordinary raw future task but just 0.000523 over S4, with two wins. | Retain as a mechanism check. Do not infer that benchmark weighting would work. |
| J10 · Surprise | Latent-error alert precision was 7.10%. The trailing WAP move achieved 21.13%. | Use the clock and past movement as controls. Do not gate the forecast on surprise alone. |

## Is the training objective worth the updates?

![Window-by-window and pooled MAE savings against matched supervised controls](assets/jepa/gains.png)

[Interactive matrix](assets/jepa/gains.html) · [Every window](assets/jepa/folds.csv) · [Pooled scores and paired intervals](assets/jepa/summary.csv)

### One-minute prediction across encoders and panels

| Encoder | Fields | S4 MAE | JEPA MAE | S8 MAE | Gain vs S4 | Gain vs S8 |
|---|---:|---:|---:|---:|---:|---:|
| TCN | 13 | 6.170845 | 6.172201 | 6.153012 | −0.001356 | −0.019189 |
| Temporal attention | 13 | 6.169151 | 6.170451 | 6.154314 | −0.001300 | −0.016137 |
| Peer TCN | 13 | 6.172401 | 6.171275 | 6.152521 | +0.001126 | −0.018754 |
| Gated auction | 13 | 6.172813 | 6.172319 | 6.151806 | +0.000495 | −0.020513 |
| TCN | 101 | 6.121343 | 6.120921 | 6.111752 | +0.000422 | −0.009169 |
| TCN | 1,384 | 6.115789 | 6.114571 | 6.134713 | +0.001218 | +0.020142 |

![Accuracy and cost by backbone and input panel](assets/jepa/panels.png)

[Interactive comparison](assets/jepa/panels.html) · [Parameter counts, losses and observed runtimes](assets/jepa/fits.csv)

On the 1,384-field panel, S8 **raised** MAE by 0.018924 relative to S4. Beating S8 there is easy to overinterpret. A longer supervised schedule hurt in all four windows. The JEPA gain against S4 had an approximate simultaneous 95% band of [−0.000702, +0.003138]. Its sign reversed in the last window. Overfitting or a poor schedule are possible explanations. The pilot has no inner learning curves that would distinguish them.

On the 101-field panel, longer supervised training helped in every window. JEPA beat S4 twice and lost twice. The full inputs contain prior forecasts and historical label features. Their stronger short-schedule score gives no evidence that JEPA can discover that information from raw observations.

### What the controls tell us

- **Latent versus direct prediction.** The raw temporal JEPA lost 0.000925 bp to direct raw forecasting, with a paired interval of [−0.001418, −0.000412]. The gain over rotating target stocks was 0.000225 [−0.000457, +0.000877]. Good latent forecasting can coexist with weak label transfer.
- **Horizon.** The raw TCN scored 6.170120 at 10 seconds, 6.172731 at 30, 6.172201 at 60 and 6.171317 jointly. Multi-horizon training improved on 60 seconds but failed to beat the short horizon or S4.
- **View design.** Book ↔ auction improved on 60-second forecasting by 0.003235 [0.002619, 0.003835]. Its gain over S4 remained positive in the simultaneous band [0.000793, 0.002966]. Against S8 the band was entirely negative [−0.018130, −0.013779]. This suggests a useful initialization at a short label budget. The experiment used all labels, so actual label efficiency remains open.

![MAE gains on the release, late and tail slices](assets/jepa/slices.png)

[Interactive slices](assets/jepa/slices.html) · [Direct contrasts](assets/jepa/contrasts.csv)

The release model gained 0.001350 against ordinary 60-second prediction over all rows. On the relevant 240–290 origins it **lost** 0.000724 [−0.002013, +0.000577] to that model and 0.000938 [−0.002614, +0.000790] to the placebo. A pooled comparison would have obscured the failure of the specific event hypothesis.

For 101 fields, the 60-second JEPA gain over S4 was +0.00628 before release, −0.00739 on the last six ticks and −0.02711 on the training-defined tail. Those descriptive breakdowns overlap and have no search correction. The final minute is especially important because the 60-second pretext has no observable future snapshot there.

## Do the frozen features encode auction dynamics?

These tests use the **raw TCN before fine-tuning**. They ask whether its latent forecast is accurate, whether its state contains variation after removing persistent identities, and whether a linear readout can use it. None of the probes is optimized on the competition label.

![Effective ranks and carry-forward skill](assets/jepa/geometry.png)

[Interactive representation diagnostics](assets/jepa/geometry.html) · [Geometry per window](assets/jepa/geometry.csv)

The 60-second model's average effective rank was **13.98** of 32, compared with **8.39** for a random encoder. Subtracting training stock-by-tick means left ranks of **12.06** and **7.53**. The leading component's share fell from 26.5% to 12.6%. That rules out a single constant output on the scored panel. It does not rule out a representation dominated by predictable nuisance variables.

For 60-second JEPA the teacher's average forward MSE was 0.1552 versus 0.2098 for persistence. The mean of within-window carry skills was **+26.0%**. Multi-horizon training achieved +24.8% on the same 60-second test. Training with rotated target stocks produced **−22.2%** when evaluated on the correct stock, despite effective rank 13.24. A useful negative control can have almost the same rank as a successful predictor. The different teachers make absolute training losses incomparable.

### Economic probes

At a valid origin $t\le480$, calculate the following four outcomes from the same stock at exactly $t+60$. Require all four outcomes to be observable. These outcomes deliberately separate pressure, spread and absolute price movement from the benchmark-relative competition target.

| Response | Quantity at the origin | Probe outcome |
|---|---|---|
| Signed auction share | $A=sI/(M+I)$, with side $s$, imbalance amount $I$ and matched amount $M$ | $A_{t+60}-A_t$ |
| Book pressure | $B=(D_b-D_a)/(D_b+D_a)$, with displayed bid and ask sizes | $B_{t+60}-B_t$ |
| Log spread | $L=\log(1+10^4(\mathrm{ask}-\mathrm{bid})/\mathrm{WAP})$ | $L_{t+60}-L_t$ |
| Own return | Current WAP | $10^4(\mathrm{WAP}_{t+60}/\mathrm{WAP}_t-1)$ |

Fit a ridge readout after demeaning predictors and responses by the training mean for that stock and exact tick, with a pooled fallback for unsupported cells. Scale each input by training RMS. The loss is mean squared error plus $0.01\|\beta\|^2$ per outcome. Compare the base readout with one receiving the same inputs plus 32 frozen context coordinates. Report $100(1-\sum\mathrm{SSE}_{\rm augmented}/\sum\mathrm{SSE}_{\rm base})$ across forward windows. A positive value is a percentage reduction in squared error.

- **Snapshot baseline** uses the 11 current raw numeric channels and their 11 missingness flags. Appending a state can introduce access to lags as well as nonlinear structure.
- **History baseline** adds current and lagged signed share, book pressure, log spread and trailing one-tick WAP return, plus availability flags at offsets 0, 1, 3, 6 and 13 ticks. The oldest return uses tick 14 behind the forecast. The baseline spans the TCN history with a sparse set of lags. This stricter check was added after viewing the first window.
- **Random encoder** has the identical TCN architecture and seed before any gradients. The direct raw and rotated-stock encoders had the same pretraining schedule. They help distinguish representational learning from nonlinear expansion and clock effects.

![Linear readout gains with snapshot and stronger historical controls](assets/jepa/probes.png)

[Interactive readout gains](assets/jepa/probes.html) · [Snapshot results](assets/jepa/probes.csv) · [History results](assets/jepa/history.csv)

There were **1,175,902** qualifying pairs across the windows, including 143,988 pre-release origins. The history control changes the practical interpretation.

| Frozen state | Auction share | Book pressure | Log spread | WAP return |
|---|---:|---:|---:|---:|
| Random | +0.277% | +0.109% | +0.197% | +0.119% |
| 60-second JEPA | +0.824% | +0.120% | +0.217% | +0.030% |
| Direct raw forecast | **+1.045%** | +0.076% | **+0.257%** | +0.072% |
| Rotated stocks | +0.575% | +0.090% | +0.211% | +0.074% |
| Multi-horizon | +0.604% | **+0.180%** | +0.256% | +0.011% |
| Book ↔ auction | +0.308% | +0.124% | +0.133% | **+0.124%** |

Book ↔ auction cut book-pressure error by **2.950%** over a snapshot. Adding explicit economics and lags to the baseline reduced the incremental benefit to **0.124%**. Most of the original apparent benefit was reproducible with simple features. The narrow WAP advantage over random features is too small to support a return claim.

The 60-second state helped anticipate auction pressure even with explicit lags, but direct raw prediction helped more. On the pre-release slice, rotated stocks gained 1.059% for auction pressure compared with 0.833% for JEPA. Shared market and clock structure offer plausible explanations. These are descriptive comparisons of frozen encoders, with no formal correction for selecting among outcomes.

### Transfer to CatBoost

Append the 32 raw temporal coordinates to the 101-field CatBoost table, once with the frozen $+60$ state and once with the random encoder. The tree uses the [same CPU recipe](../../analysis/outlier_tree.py) in every case, including 128 iterations, depth six, MAE, archived training weights and the basket correction. The historical tree without new features is the baseline. Use this comparison to decide whether keeping a separate encoder would be worthwhile.

![Tree transfer by window and cumulative paired gain](assets/jepa/transfer.png)

[Interactive transfer](assets/jepa/transfer.html) · [Tree comparisons](assets/jepa/trees.csv) · [Daily sums](assets/jepa/tree_days.csv)

| Features | MAE | Gain over base | 95% paired interval | Positive dates |
|---|---:|---:|---:|---:|
| Existing 101 | **6.124245** | — | — | — |
| + random state | 6.124489 | −0.000244 | [−0.000608, +0.000155] | 55/120 |
| + pretrained state | 6.124655 | −0.000410 | [−0.001036, +0.000208] | 56/120 |

The JEPA addition improved the final window by 0.001447 but lost the first three. Its gain relative to the random addition was −0.000167 [−0.000607, +0.000297]. **Keep the original tree inputs.** This tests a fixed tree capacity and one raw encoder. It leaves open other capacity settings and a supervised compression layer.

## Can latent surprise warn of the next big move?

At second $t$ a 60-second residual can be computed only for the prediction made at $t-60$. We compare that squared error with the teacher's own 60-second displacement and $|\mathrm{WAP}_t/\mathrm{WAP}_{t-10}-1|$. The adjusted score subtracts the historical stock-by-tick mean from $\log(\max(\mathrm{score},10^{-10}))$. For each score and each origin, fit one 99th percentile on training values. Score all three signals on the same finite-label rows from second 60 onward. Measure the future event $|y_t|>20$ bp. Alerts need no current label.

![Distribution of surprise alerts by second compared with future event risk](assets/jepa/clock.png)

[Interactive clock profile](assets/jepa/clock.html) · [Counts by second](assets/jepa/clock.csv)

Across 1,175,902 eligible rows, 3.88% of future targets exceeded 20 bp in absolute value. The latent-error detector placed **91.2% of its alerts at seconds 300–350**. Only **10.2% of events** fell there. At seconds 240–290 the corresponding shares were **0.62% of alerts and 33.1% of events**.

At second 260 the future event rate peaked at 11.59%. The raw latent rule flagged seven rows out of 23,998. At second 300 it flagged 3,163 rows, or 13.18%. For a full minute after the release, the matured residual compares a forecast made before the price reveal with a snapshot after it. That timing is consistent with an availability shift. It does not isolate the effect of the newly quoted prices from concurrent changes in liquidity.

![Average precision and alert precision](assets/jepa/surprise.png)

[Interactive tail-risk comparison](assets/jepa/surprise.html) · [Thresholds and risk metrics](assets/jepa/surprise.csv) · [Clock controls](assets/jepa/clock_control.csv)

| Score | Mean AUROC | Mean AP | Hits / alerts | Precision |
|---|---:|---:|---:|---:|
| Historical risk by tick | **0.661** | **7.84%** | No threshold | — |
| Latent forecast error | 0.558 | 4.61% | 843 / 11,876 | 7.10% |
| Adjusted error | 0.528 | 4.38% | 860 / 12,506 | 6.88% |
| Latent displacement | 0.496 | 3.92% | 619 / 12,356 | 5.01% |
| Adjusted displacement | 0.524 | 5.03% | 1,483 / 12,564 | 11.80% |
| Last 10-second absolute WAP move | 0.577 | 7.73% | 2,318 / 10,971 | **21.13%** |
| Adjusted WAP move | 0.564 | 6.22% | 1,712 / 11,668 | 14.67% |

The latent rule still found 843 events against about 414 expected from the same number of random alerts at each second and window. The past WAP rule found 2,318 against about 517. Stock identity and volatility could explain part of both differences. A gate would need to add value conditional on those variables and on the clock. The tested score is too weak to justify that extra machinery today.

AUROC and average precision (AP) are simple means of four within-window values. Alert precision divides all true alerts by all alerts. A historical P99 threshold need not flag exactly 1% forward. The clock-only risk is each second's training frequency of large moves, with no stock-specific covariates. It was added after seeing the timing pattern. For a separate descriptive comparison, the expected hits under random selection within each held-out tick equal the sum of alert counts times that tick's realized event rate, separately by window. This calculation uses labels to explain the result, never as a forecast.

## Does JEPA help the ensemble?

Let $b$ be the existing equal blend of CatBoost and the three-seed Huber A5. We evaluated $0.9b+0.1p$ for every forecast $p$. The fixed weight avoids selecting a separate optimum for each arm on the scored dates. Also compare each addition with 10% of its own S4 and S8 counterparts. This separates the benefit of adding another model from the benefit of its pretraining.

![Incremental MAE gains and simultaneous uncertainty bands for selected additions](assets/jepa/allocation.png)

[Interactive comparison](assets/jepa/allocation.html) · [All 18 alternatives per metric](assets/jepa/bands.csv)

| Forward dates | Reference | + 10% JEPA, 101 | + 10% S8, 101 | Gain with S8 |
|---|---:|---:|---:|---:|
| 330–359 | 6.133760 | 6.132864 | 6.130994 | +0.002766 |
| 360–389 | 6.372116 | 6.371418 | 6.369667 | +0.002449 |
| 390–419 | 6.306280 | 6.304578 | 6.302793 | +0.003488 |
| 420–449 | 5.583311 | 5.581464 | 5.580383 | +0.002929 |
| **Pooled** | **6.098856** | **6.097570** | **6.095948** | **+0.002908** |

**The 101-field addition improved the blend regardless of pretraining.** S4 gave 6.097564, almost the same as JEPA. Against S4 the JEPA gain was −0.000006 with a simultaneous band [−0.000166, +0.000153]. Against S8 it was −0.001622 [−0.001858, −0.001387]. The S8 addition beat the incumbent on 109 of 120 days. Its unadjusted paired interval was [+0.002489, +0.003326]. That interval treats this particular recipe as fixed even though we identified it in a larger screen.

**The full panel reversed its standalone ranking.** At 1,384 fields the JEPA blend scored 6.098210, ahead of S4 at 6.098402. Yet S8, the weaker standalone model, yielded 6.097631. Complementary prediction errors can matter more than a modest improvement in a constituent's MAE. None of the 18 pretraining variants in the screen beat its own S8 blend on pooled MAE.

**Next test.** Lock the candidate at 45% original CatBoost, 45% three-seed Huber A5 and 10% 101-field S8. Repeat across seeds with a supervised restart control. Evaluate on new dates before changing the existing submission. The measured difference is about 0.048% relative to the incumbent, and the candidate adds a third inference path. For JEPA itself, test whether J06 earns its cost when labels are scarce.

## How to interpret the scores

The [design](JEPA-Research-Plan.md#common-design) fixes four origins with 120 historical and 30 forward dates each. The unit of measurement is a scored stock-tick, with the same untouched target in basis points for every arm. The unit we resample is a block of consecutive dates. All 120 scored days have complete visible cross-sections. Of 1,320,000 visible rows, **1,319,944** have finite labels. All 56 other forecasts remain in the basket correction. The four histories overlap. There is no random 250,000-row cap and no selection of a best epoch on the validation month.

For candidate $p$ and control $b$, define daily error saved $G_d$ and pooled gain $\Delta$ by

$$
G_d=\sum_{i,t:\,y\ \mathrm{finite}}\left(|y_{i,t}-b_{i,t}|-|y_{i,t}-p_{i,t}|\right),\qquad
\Delta=\frac{\sum_d G_d}{\sum_d n_d}.
$$

Positive favors the candidate. Many figures multiply $\Delta$ by 1,000 for readability. A chart value of 2 is a reduction of **0.002 bp**. The tables in the text use bp unless explicitly marked otherwise. Changes are computed from unrounded predictions.

**Uncertainty.** Resample six non-overlapping five-date blocks within each forward month, with replacement, 5,000 times using seed 5527. Preserve the pairing of methods, dates and labels. Tables give the 2.5th and 97.5th percentiles for a fixed contrast. [Simultaneous bands](assets/jepa/bands.csv) additionally use the 95th percentile of the largest absolute standardized bootstrap deviation across the 18 pretraining variants, separately per metric. These variants include direct forecasting, rotated stocks and the placebo. The adjustment is conditional on this experiment list. It does not undo prior reuse of these dates or account for new seeds. With only 24 distinct blocks and potentially longer dependence, treat the ranges as sensitivity estimates.

### Inputs and implementation

| Component | Executed specification |
|---|---|
| Raw | Exact $(d,k,i)$ grid. Four nonnegative size channels transformed by $\log(1+x)$. Train-only mean and population scale, ±6 cap, missing values zero after scaling with separate missing flags. |
| Engineered | Reuse [archived fold matrices](../../analysis/tune_panels.py). Numeric scales, missing flags and category dictionaries fitted historically. Exclude explicit stock and clock from the input stem. The 1,384-field version uses one learned scalar per category level with disjoint field offsets. Unseen levels map to zero. Other engineered fields can encode time. |
| Encoders | [Causal networks](../../analysis/jepa_models.py) with a 64-unit GELU snapshot stem and 32-dimensional normalized token. Shared horizon embedding, 64-unit GELU predictor. The gated model has separate stems. Teacher tracks the snapshot stem only. |
| Pretraining | 480 updates, a complete day per batch. Encoder, predictor and teacher saved **before** the supervised stage. Mean pairwise discrepancy plus the [two online regularizers](JEPA-Theory.md#why-collapse-is-possible). The direct raw control uses the same regularizers and predicts all 22 raw channels including flags. |
| Supervision | 480 updates for S4 and fine-tuning, 960 for S8. Append 8-dimensional stock and 8-dimensional tick embeddings. Train the entire encoder and a 64-unit GELU readout on scaled Huber loss with threshold 6 bp. Use archived stock × auction-phase counts raised to −0.25, normalized and clipped to [0.5, 2]. |
| Optimization | AdamW, weight decay 0.01, one-cycle learning rate peaking at 0.002 with 12% warmup, momentum cycling disabled, gradient norm cap 1. Mixed BF16 on CUDA. Each stage shuffles whole training days, preserves intraday order and resets the daily context. Single seed 2026, common readout seed 2125. |
| Output | Remove the recovered index-weighted mean prediction from all visible constituents per tick. No tuning of the centering factor here. Score the original unweighted labels. |
| Reference | The [existing equal blend](Outliers-and-Robust-Learning.md) uses the archived 1,384-field CatBoost and the mean of three Huber A5 forecasts on 1,252 fields. The 101-field CatBoost for feature transfer is a distinct, smaller control. |

**Interpretation limits.** All pilot encoders start from scratch at each origin. A frozen representation is fitted on the whole training interval, as with any training-only feature transform. The training features fed to a downstream learner are therefore in-sample with respect to this unsupervised transform. The validation features stay forward. Any label-dependent learned feature, calibration or gate would need appropriate out-of-fold construction inside that history. Never reuse a representation checkpoint fitted on later validation snapshots for an earlier origin.

## Reproduce the study

Run from the repository root. The [neural panel build](Neural-Configuration-Study.md#reproduce-the-study) and [outlier study](Outliers-and-Robust-Learning.md#reproduce-the-study) document the upstream dependencies. Prepare the original training CSV, processed snapshots, fold-specific index weights, complete `artifacts/neural-tuning/{origin}` matrices including graph edges, wide 101-field matrices and their tree controls in `artifacts/outliers/{origin}`. The existing full CatBoost forecasts and three Huber A5 seed forecasts are also required for the ensemble comparisons.

The original environment uses Python 3.12 on Windows with the project EDA, CatBoost and dev dependencies and a CUDA PyTorch wheel. The widest host matrix is streamed to the GPU one day at a time. A compatible browser is needed for static Plotly export through Kaleido. CPU-only readers can check the published evidence and rebuild every chart directly from the CSVs with the last two commands.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
uv run --locked --no-sync --with $torch python -m analysis.jepa_train
uv run --locked --no-sync --with $torch python -m analysis.jepa_probe
uv run --locked --no-sync --with $torch python -m analysis.jepa_probe --history
uv run --locked --no-sync --with $torch python -m analysis.jepa_tree --threads 3
uv run --locked --no-sync --with $torch python -m analysis.jepa_report
uv run --locked --no-sync --with $torch python -m pytest -q
uv run --locked --no-sync python -m pytest -q tests/test_jepa_evidence.py --no-cov
uv run --locked --no-sync python -m analysis.jepa_charts
~~~

The first five commands depend on local artifacts. `jepa_train --starts 330 --keep 13_tcn_scratch 13_tcn_future 13_tcn_long` is a smaller smoke run. The full reporter requires all 30 arms and all four windows for seed 2026. The runner can train additional seeds with `--seeds`. Extend the reporting and frozen-state code explicitly before analyzing a multi-seed study. Use a fresh output directory if any feature, objective or schedule changes. Existing completion files are reused and do not encode a source hash. GPU and parallel numerical reductions can vary across systems. Times here include competing CPU jobs and exclude panel loading.

### Evidence and verification

| File | Meaning |
|---|---|
| [Fits](assets/jepa/fits.csv) | Per-run training counts, trainable forecast parameter counts, duration, per-epoch pretext loss and checks against the original labels and basket weights |
| [Daily](assets/jepa/daily.csv) · [Windows](assets/jepa/folds.csv) · [Pooled](assets/jepa/summary.csv) | Daily sums, per-window scores and pooled comparisons. `gain` compares with S4, `vs_long` with S8, `blend_gain` with the incumbent, `blend_scratch` and `blend_long` with equal allocations to the corresponding control. |
| [Contrasts](assets/jepa/contrasts.csv) · [Bands](assets/jepa/bands.csv) | Within-backbone hypothesis comparisons including release, last minute and tail slices. Bands cover five separate families of 18 comparisons. |
| [Frozen geometry](assets/jepa/geometry.csv) · [Snapshot probes](assets/jepa/probes.csv) · [History probes](assets/jepa/history.csv) | Frozen raw TCN diagnostics. `scratch` here means the initial random encoder. The supervised S4 model also carries `scratch` in its name in the MAE files. |
| [Tree days](assets/jepa/tree_days.csv) · [Tree contrasts](assets/jepa/trees.csv) | Paired absolute errors with 101 original features, plus random or plus pretrained inputs |
| [Surprise](assets/jepa/surprise.csv) · [By second](assets/jepa/clock.csv) · [Clock control](assets/jepa/clock_control.csv) | Thresholds, alert counts and future events. Clock-only AUC and AP repeat across signal rows within an origin. Use one value per origin. |

[Data alignment](../../analysis/jepa_data.py) · [Models and objectives](../../analysis/jepa_models.py) · [Training](../../analysis/jepa_train.py) · [Frozen probes](../../analysis/jepa_probe.py) · [Tree transfer](../../analysis/jepa_tree.py) · [Reporting](../../analysis/jepa_report.py) · [Figures](../../analysis/jepa_charts.py) · [Causal tests](../../tests/test_jepa.py) · [Aggregate tests](../../tests/test_jepa_evidence.py)

All 120 neural MAEs matched recomputation from the original CSV and saved forecasts. The largest absolute weighted mean prediction across the neural runs was below $1.11\times10^{-7}$ bp. The reporter also checks exact row order, finite predictions and basket centering for the tree comparison. The tests mutate future ticks, hide stock histories, verify teacher gradient isolation and reconcile aggregate results.

Only summaries and figures belong in the wiki. Encoder weights, inputs and individual predictions stay in `artifacts/jepa` and earlier local archives. For interactive figures download the HTML and open it with access to the Plotly CDN. The PNGs work offline.
