# Case · Optiver auction timing and a 30-second WAP lag

[← Case studies](Feature-Space-Cases.md) · [P05 · Indexed processes](P05-Temporal-Spatial-and-Grouped-Processes.md) · [D02 · Validation](D02-Validation-and-Comparative-Evidence.md)

**Type and status** Applied case · measured development comparison. **Owner** C01 for admissibility, P05 for indexed dependence and D02 for the comparison. **Evidence** Official local training archive and paired forward-window losses. **Prerequisites** [Exact history and coverage](Feature-Space-Methods.md#m1-01-exact-history-and-coverage), [paired comparison](Feature-Space-Methods.md#m6-01-paired-procedure-or-artifact-comparison) and the [prediction target](Prediction-Target.md). **Applies to** Temporal panels, phase-dependent availability and lag construction. **Reviewed** 2026-12-10.

## Contract and alternatives

The observation key is stock, trading day and seconds since auction observation begins. The response is the stock's **next 60-second** WAP movement relative to the synthetic index in basis points. The experiment predicts new days from earlier days and scores row-weighted MAE on a common denominator of rows with finite labels. The archive supports exact event-time history. This case assumes earlier same-session snapshots would have been delivered by their event order and that earlier-day labels have matured before the next evaluation window. It does not establish live arrival times. If this feature advances, replay it against the actual [Kaggle batch protocol](Kaggle-Inference.md).

Compare three feature sets for the same fixed LightGBM budget:

1. The repository's [current-row feature builder](../../src/optiver/features.py).
2. Current rows plus a flag indicating that the exact 30-second WAP lag is finite. This is a control for the observation pattern.
3. Current rows plus that flag and the actual lag value.

The hypothesis is that knowing recent WAP helps the learner track auction state beyond the current row. A cross-day join or filling earlier snapshots from later observations could create spurious performance. A gain from the flag by itself would motivate a different mechanism. For this pilot, look for a row-weighted gain of at least **0.05 bps** versus the current-row baseline before investigating promotion. Also examine the mask-only comparison and degradation by auction phase. This is a screening criterion for the case, with no claim that 0.05 bps has been established as the operational cost threshold.

## Availability audit

The [feature profile](Feature-EDA.md) describes phase-dependent availability. Recomputing the counts over all **5,237,980** archived rows gives:

| Archive slice | Rows | Finite near price | Finite far price | Both finite |
| --- | ---: | ---: | ---: | ---: |
| Before second 300 | 2,857,080 | 0 | 0 | 0 |
| At or after second 300 | 2,380,900 | 2,380,800 | 2,343,638 | 2,343,638 |

Requiring both prices would retain only 44.74% of the archive and remove every earlier snapshot. Keep the release boundary explicit. To add WAP history, left-join to the exact same stock and day at $t-30$ seconds. The runner rejects duplicate source keys and a change in row count. The join preserved all rows. It found **285,708** with no matching source timestamp and **208** with a matched timestamp but unusable WAP. **4,952,064** had a finite lag. Missing lag values remain missing for LightGBM. As expected from the observed [stock-day schedule](Feature-EDA.md), the first three snapshots have no same-session 30-second history. A cross-day row shift would give them an inadmissible fallback.

## Forward comparison

Construct lags before filtering missing labels so lack of a label cannot erase a valid prior snapshot. For each evaluation window, use the preceding 60 complete date IDs as the training range, retaining rows with finite labels. Fit every feature set independently for **80 trees** with absolute-error objective, 31 leaves, learning rate 0.05 and seed 42. These fixed settings isolate a feature recipe under a common budget. There is no early stopping or tuning on these windows. This pilot uses the repository's feature builder with its own fixed recipe, separate from the repository's early-stopped benchmark. Rows within each evaluation window are paired across models; evaluation windows do not overlap, while their training windows do.

| Training day IDs | Evaluation day IDs | Training rows | Scored rows | Current-row MAE | Mask-only MAE | Lag and mask MAE | Baseline minus candidate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 360–419 | 420–429 | 659,945 | 110,000 | 5.15260 | 5.15260 | 5.15330 | -0.00070 |
| 370–429 | 430–439 | 659,945 | 109,999 | 5.92876 | 5.92876 | 5.92910 | -0.00034 |
| 380–439 | 440–449 | 659,944 | 110,000 | 5.74393 | 5.74393 | 5.74468 | -0.00075 |

Across the same scored cases, pool the loss sums and divide by the number of rows in the corresponding slice. All values are in basis points.

| Slice | Scored rows | Current-row MAE | Lag and mask MAE | Baseline minus candidate |
| --- | ---: | ---: | ---: | ---: |
| All rows | 329,999 | 5.60843 | 5.60902 | -0.00060 |
| Seconds 0–290 | 179,999 | 6.13828 | 6.13833 | -0.00005 |
| Seconds 300–540 | 150,000 | 4.97261 | 4.97386 | -0.00125 |

**Decision.** Keep the current-row baseline for this recipe. The lag had a slightly worse overall MAE in each forward window. Its pooled change was approximately **−0.00060 bps** on the improvement scale, well below the 0.05 bps pilot criterion. The mask-only variant had the same recorded MAE as the baseline in all three windows. This says what happened under the fixed settings. It does not establish equivalence or rule out predictive value under other lag representations, model classes or fitting budgets.

**Limits and next evidence.** Earlier EDA used this archive, so the comparison is development evidence even with correctly ordered fits. The three windows and their shared training histories are inadequate for a strong equivalence or procedure-level risk claim. Rowwise intervals would also ignore shared shocks and overlapping label horizons. A materially different, justified lag hypothesis would need fresh forward evidence, availability replay, a prespecified practical margin and uncertainty that respects day-level and serial dependence. Keep the phase slices because pooled gains can hide harm near the release.

## Reproduce

From the repository root, run the [case runner](../../analysis/wiki_phase2.py) on an authorized local copy of the [competition training CSV](https://www.kaggle.com/competitions/optiver-trading-at-the-close/data). It prints coverage, indices and aggregate losses. No competition records are distributed with this page.

The input used here has SHA-256 `d7ca1efc81ed3b16764cd235486a3bcff3c0330c7e22b04325843f7356028f14`.

```powershell
uv run --locked --group eda python -m analysis.wiki_phase2 --data data/raw/train.csv
```
