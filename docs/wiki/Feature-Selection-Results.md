# Feature selection · four-window results and reproduction

[Feature selection](Feature-Selection.md) · [Methods and assumptions](Feature-Selection-Theory.md) · [Allocation and matched seeds](Feature-Selection-Ensembles.md)

**Primary comparison.** Hold 90% of the existing forecast fixed. Can a different feature selection improve the remaining 10%? Across the evaluated recipes, keeping S8 on the original 101 gave the lowest pooled MAE at that weight, **6.095948 bp**. Changing the allocation was more promising than replacing that panel.

## Full-history refits

All entries use every finite target in the previous 120 days. The same 1,319,944 labels determine every pooled score. The three model controls are distinct. The † rows reuse the existing JEPA study's supervised predictions. Mean rows average forecasts over seeds 2026, 2027 and 2028 before taking absolute error. Other S8 and A5 rows use seed 2026. The tree uses the repository's fixed seed.

| Learner and panel | 330–359 | 360–389 | 390–419 | 420–449 | Pooled | In 10% slot |
|---|---:|---:|---:|---:|---:|---:|
| S8 original 101 † | 6.151204 | 6.389966 | 6.312142 | 5.593742 | 6.111752 | **6.095948** |
| S8 stability 101 | 6.164458 | 6.404596 | 6.327757 | 5.593161 | 6.122482 | 6.097323 |
| S8 tree 101 | 6.173613 | 6.441617 | 6.353543 | 5.617700 | 6.146606 | 6.098600 |
| S8 original + 49 | 6.150094 | 6.404560 | 6.319695 | 5.610582 | 6.121221 | 6.096815 |
| S8 original 101 mean | 6.147100 | 6.384068 | 6.307320 | 5.587700 | **6.106536** | 6.096120 |
| S8 original + 49 mean | 6.136894 | 6.389011 | 6.312910 | 5.600727 | 6.109874 | 6.096585 |
| A5 original 101 | 6.152575 | 6.384015 | 6.314614 | 5.594245 | 6.111351 | 6.096557 |
| A5 tree 101 | 6.167708 | 6.421198 | 6.347634 | 5.616108 | 6.138150 | 6.098404 |
| A5 original + 49 | 6.151606 | 6.400249 | 6.321924 | 5.603895 | 6.119407 | 6.097297 |
| CatBoost original 101 | 6.256523 | 6.485325 | 6.420801 | 5.661208 | 6.205953 | 6.099626 |
| CatBoost tree 101 | 6.257633 | 6.485965 | 6.421140 | 5.659356 | 6.206012 | 6.099657 |
| CatBoost original + 49 | 6.256478 | 6.485206 | 6.418948 | 5.658678 | 6.204816 | 6.099622 |
| CatBoost stacked 101 | 6.236156 | 6.460860 | 6.392017 | 5.631086 | 6.180018 | 6.099418 |

The 128-tree comparison is deliberately paired and smaller than the archived full CatBoost anchor. It uses 64 borders, learning rate 0.065, depth 6 and native categorical fields. Stacking permits 15–20 previous-model fields in the selected 101. The apparent 0.025935 gain includes their upstream training. For the independent 150, the gain of 0.001137 had a paired five-day interval of [0.000654, 0.001569] and 78 winning days. Its first two windows each saved less than 0.00013. Repeat this comparison on the full tree recipe before changing the anchor.

![Standalone MAE gains by learner and window against each learner's original 101](assets/selection/refits.png)

[Interactive figure](assets/selection/refits.html)

S8 is a fully supervised causal TCN, using eight epochs of complete date batches, weighted Huber loss with transition 6, gradient clipping and the original [one-cycle schedule](../../analysis/jepa_train.py). For S8, the original 101 beat all 1,384 at eight epochs (6.111752 vs 6.134713). Four epochs gave the opposite pooled ordering (6.121343 vs 6.115789). Training duration and representation interact. This two-checkpoint comparison includes training-schedule differences.

A5 is configuration A of the [tuning study](Neural-Configuration-Study.md), trained for five epochs with Huber 6 and 40 snapshots per batch. Its fixed sequence stream remains active when the tabular inputs change. Panel-specific masks, embeddings and input-layer widths can change parameter counts. The comparison measures the actual feature swap under fixed training settings. No architecture was retuned for each subset.

## Reading the ensemble evidence

![Paired 95 percent intervals for the fixed allocation against the original S8 component](assets/selection/mix.png)

[Interactive figure](assets/selection/mix.html)

| Allocation to archived CatBoost / archived Huber A5 / original S8 | 330–359 | 360–389 | 390–419 | 420–449 | Pooled |
|---|---:|---:|---:|---:|---:|
| 45 / 45 / 10 | 6.130994 | 6.369667 | 6.302793 | 5.580383 | 6.095948 |
| 40 / 40 / 20 | 6.129207 | 6.368182 | 6.300213 | 5.578330 | **6.093972** |

Both use the original 101-field S8, seed 2026. The weighting result is exploratory. The [allocation study](Feature-Selection-Ensembles.md#50--matched-seeds-and-allocation) covers the other seeds and the cost of searching. No later date, leaderboard score or live inference timing enters this result. See the separate [fixed comparison on dates 450–480](Feature-Selection-Forward.md).

## What was actually run?

- 1,384 individual screens per history, 12 pairs at two support penalties, seven synthetic control distributions, 32 within-timestamp permutations and five perturbations.
- 281 `path` forecasts including projected readouts, source deletions, budget controls and one mean of specialists. Seventeen `wrap` outcomes include the static baseline, five searches and eleven single removals.
- 104 new full-history model fits, **72 S8, 20 CatBoost and 12 A5**. Six saved S4/S8 controls per origin were reevaluated. Three S8 means per origin bring the total to **333 forecast recipes per window** or 1,332 window comparisons. Several recipes yield equivalent subsets. Counts measure coverage of the grid.
- The reporter checked every original target and row key, recomputed errors, verified the existing reference and tested weighted centering. Among the 104 new fits, maximum absolute weighted mean was below $1.5\times10^{-7}$ bp. The allocation script reconstructs blends as an anchor plus an increment and reconciles their loss sums.

## Evidence directory

Files contain aggregates, coefficients used as rankings and feature IDs. They exclude competition rows, per-row forecasts, trained weights and model files. Download the HTML figures and open with access to the Plotly CDN for hover details. PNGs work offline.

| Files | Interpretation |
|---|---|
| [Summary](assets/selection/summary.csv) · [Windows](assets/selection/windows.csv) · [Daily](assets/selection/daily.csv) | `gain` is control minus candidate MAE, `blend_gain` is 6.095948 minus the 10% blend. Daily `loss`, `blend` and `reference` are sums. Divide by the sum of `n`. `error_cosine` compares candidate and equal-anchor residuals without centering. |
| [Ranks](assets/selection/ranks.csv) · [Subsets](assets/selection/subsets.csv) | Join space-separated IDs to `id` within `start`. `representative` is a name and `neighbor` is an ID. `train`, `gain` and `days` here refer to the single-field diagnostic against zero. Missing permutation columns mean unmeasured. |
| [Fits](assets/selection/fits.csv) · [Inner search](assets/selection/wrappers.csv) | New fit support, training time, parameters where available, and nested score by split. Times have different setup boundaries and are descriptive. Wrapper membership is by group. Projected readers use the full named basis. Seed means inherit component memberships. |
| [Aliases](assets/selection/equivalence.csv) · [Formula identities](assets/selection/identities.csv) · [Spectrum](assets/selection/spectrum.csv) | Forward discrepancies and training numerical rank diagnostics |
| [Interactions](assets/selection/pairs.csv) · [Permutation](assets/selection/permutation.csv) | Uncentered pair losses, conditional information and historical group shuffles |
| [Months](assets/selection/months.csv) · [Stability](assets/selection/stability.csv) · [Segments](assets/selection/segments.csv) · [Stocks](assets/selection/stocks.csv) | Training-quarter rankings and forward error sums. Segments overlap. Spread and noise boundaries are training quartiles, major means weight ≥2%. |
| [Shadows](assets/selection/shadow.csv) · [Noise](assets/selection/noise.csv) · [Stress](assets/selection/stress.csv) | Reference scores and selection sensitivity |
| [Bands](assets/selection/bands.csv) · [Policy](assets/selection/policy.csv) · [Allocation](assets/selection/allocation.csv) · [Matched](assets/selection/matched.csv) | Fixed-slot bands, replay, window-level mixture sums and 44 matched contrasts. `matched` in the allocation file is the original S8 loss at equal weight. The matched table has a separate family of simultaneous comparisons. |

### Retrieve a panel

~~~python
import polars as pl

folder = "docs/wiki/assets/selection"
sets = pl.read_csv(f"{folder}/subsets.csv")
ranks = pl.read_csv(f"{folder}/ranks.csv", infer_schema_length=None)
panel = (
    sets.filter(pl.col("arm") == "cb_plus", pl.col("start") == 390)
    .with_columns(pl.col("ids").str.split(" ").alias("id"))
    .explode("id")
    .with_columns(pl.col("id").cast(pl.Int64))
    .join(ranks, on=["start", "id"], how="left", maintain_order="left")
    .select("id", "name", "kind", "family", "tree")
)
assert panel.height == panel["id"].n_unique() == 150
~~~

## Reproduce the study

Run from the project root with Python 3.12, the EDA, CatBoost and dev groups installed, and a compatible CUDA GPU for the neural runs. Use a clean `artifacts/selection` output location when changing data, features or code. Stages reuse existing completion files without hashing their dependencies. The first two commands use only the repository's public evidence. Plotly static export requires Kaleido and a compatible browser.

~~~powershell
uv run --locked --no-sync python -m pytest -q tests/test_selection.py tests/test_selection_evidence.py --no-cov
uv run --locked --no-sync python -m analysis.selection_charts
~~~

For a fresh experiment follow [archive preparation](Neural-Configuration-Study.md#reproduce-the-study), [Huber A5 and wide controls](Outliers-and-Robust-Learning.md#reproduce-the-study) and [S4/S8 controls](JEPA-Experiments.md#reproduce-the-study). Required inputs include the original training CSV, processed snapshots, fold-specific weights, neural-tuning matrices and contexts, outlier wide tables, the full tree and Huber forecasts and the six supervised JEPA controls per window. The subset study reads them locally. GPU reductions and ties may vary slightly across systems.

~~~powershell
$torch = "https://download.pytorch.org/whl/cu128/torch-2.10.0%2Bcu128-cp312-cp312-win_amd64.whl"
$env:POLARS_MAX_THREADS = "4"
$env:OMP_NUM_THREADS = "3"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "3"
uv run --locked --no-sync python -m analysis.selection_inventory
uv run --locked --no-sync python -m analysis.selection_scores
uv run --locked --no-sync --with $torch python -m analysis.selection_rank
uv run --locked --no-sync python -m analysis.selection_paths
uv run --locked --no-sync python -m analysis.selection_diagnostics
uv run --locked --no-sync python -m analysis.selection_extension
uv run --locked --no-sync python -m analysis.selection_sensitivity
uv run --locked --no-sync python -m analysis.selection_wrappers
uv run --locked --no-sync python -m analysis.selection_tree
uv run --locked --no-sync --with $torch python -m analysis.selection_temporal --phase controls
uv run --locked --no-sync --with $torch python -m analysis.selection_temporal --phase selected
uv run --locked --no-sync --with $torch python -m analysis.selection_temporal --phase selected --keep tree plus --seeds 2027 2028
uv run --locked --no-sync --with $torch python -m analysis.selection_a5
uv run --locked --no-sync python -m analysis.selection_report
uv run --locked --no-sync python -m analysis.selection_allocation
uv run --locked --no-sync python -m analysis.selection_charts
uv run --locked --no-sync --with $torch python -m pytest -q
~~~

[Panel definition](../../analysis/selection_data.py) · [Membership checks](../../analysis/selection_inventory.py) · [Field screens](../../analysis/selection_scores.py) · [Rankings](../../analysis/selection_rank.py) · [Paths](../../analysis/selection_paths.py) · [Projections](../../analysis/selection_extension.py) · [Sensitivity](../../analysis/selection_sensitivity.py) · [Diagnostics](../../analysis/selection_diagnostics.py) · [Nested search](../../analysis/selection_wrappers.py) · [Stability](../../analysis/selection_stability.py)

[CatBoost](../../analysis/selection_tree.py) · [S8](../../analysis/selection_temporal.py) · [A5](../../analysis/selection_a5.py) · [Analysis](../../analysis/selection_report.py) · [Allocation](../../analysis/selection_allocation.py) · [Figures](../../analysis/selection_charts.py) · [Method tests](../../tests/test_selection.py) · [Evidence tests](../../tests/test_selection_evidence.py)
