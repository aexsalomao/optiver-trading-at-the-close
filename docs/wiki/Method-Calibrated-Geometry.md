# M4-04 · Calibrated multiscale geometry

[← Method cards](Feature-Space-Methods.md) · [P04 · Metric and latent structure](P04-Metric-Latent-and-Multiscale-Structure.md) · [Case studies and benchmarks](Feature-Space-Cases.md)

**Type and status** Diagnostic and benchmark · Phase 4 advanced draft. **Owner** P04, scale- and metric-dependent geometry. **Prerequisites** [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md), [P04](P04-Metric-Latent-and-Multiscale-Structure.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** A declared metric, neighborhood design, plausible structural reference and verified independent units. **Applies to** Local dimension hypotheses, neighborhood methods and projection decisions. **Reviewed** 2026-12-10.

A locally dominant axis can indicate low-dimensional geometry at one scale. It can also result from units, measurement noise, sparse neighborhoods, boundaries or repeated sources. Report how it changes over meaningful scales and compare against a null matched to a specific alternative explanation. A passive scatterplot, global PCA or an uncalibrated neighborhood curve alone cannot establish a manifold. [Little et al. on multiscale SVD, noise and curvature](https://dspace.mit.edu/entities/publication/89227261-14ab-492e-86db-9ac1a325a97f)

## Specify a reference that could falsify the interpretation

1. **Fix the representation and metric.** State units, scaling and whether coordinates are learned; separate a parent or entity before constructing related views. Fix neighborhood sizes or radii and keep queries apart from their reference observations for new-unit use. Record typical neighbor distances and support changes in applied cases. A fixed neighbor count can correspond to very different radii across groups.
2. **Define the diagnostic and baseline.** Compare global variance concentration with a local curve. At each scale, center each query's reference neighborhood and compute the largest eigenvalue's share of local variance. If total local variation vanishes, flag the neighborhood as unresolved. Report how often a predeclared threshold is met.
3. **Calibrate the entire search.** Choose a reference that preserves relevant nuisance properties. Independently permuting columns is suitable for the independent-coordinate null in this IID fixture. It preserves each sample marginal and breaks cross-coordinate arrangement. It is generally inappropriate for grouped, temporal or structurally constrained data unless the chosen transformations preserve their null law. Depending on the question, a source-aware null, a matched anisotropic cloud or a simulation with known observation noise may be more defensible. Repeat the complete search over scales for each null draw.
4. **Separate detection and use.** An unusual curve relative to a chosen null supports a narrower geometric finding. It neither estimates an exact intrinsic dimension nor proves a downstream model improvement. Use independent-source stability, model comparison and the task cost before replacing a raw representation. Exact neighbor search can be costly; check retrieval fidelity against a reference subset when approximating it.

## Benchmark: a noisy ring and an independent anisotropic cloud

Each fixture has 512 independent reference draws and 128 independent query draws in three coordinates. In the first, latent points lie on the unit circle in the first two coordinates and independent Gaussian noise with standard deviation 0.02 perturbs all three coordinates. The observed distribution is therefore not supported exactly on a one-dimensional manifold. In the failure fixture, $X_1$ is uniform on $[-1,1]$ and the other two coordinates are independent Gaussian noise of standard deviation 0.02, independent of $X_1$. Both use Euclidean distance without rescaling.

At each queried neighborhood size $k$, the reported fraction is the share of the 128 queries whose first local axis accounts for at least 90% of centered neighborhood variance. For each of 99 matched null draws, independently permute each coordinate within the reference and query sets, then recompute neighbors and the whole curve. The descriptive envelope is the 95th percentile of the **maxima over all four scales**, using the higher order-statistic convention. The Monte Carlo p-value compares the observed maximum with those null maxima using the add-one formula; its minimum here is 0.01. This only calibrates the fixed four-scale search against this conditional coordinate-permutation reference. It does not account for trying other metrics, statistics or datasets.

| Neighbors | Noisy ring, observed | Ring matched null, mean | Independent cloud, observed | Cloud matched null, mean |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.8% | 2.7% | 0.0% | 0.1% |
| 32 | 94.5% | 0.2% | 0.0% | 0.0% |
| 96 | 100.0% | 0.0% | 100.0% | 99.4% |
| 320 | 0.0% | 0.0% | 100.0% | 100.0% |

The global first-axis fraction was **51.24%** for the noisy ring and **99.76%** for the anisotropic cloud. The ring exceeds its max-null benchmark of **5.47%** at 32 and 96 neighbors ($p=0.01$ for the maximum statistic), but not at the finest or broadest scale. This is consistent with noise at small scales and curvature at large scales. The independently generated cloud looks at least as one-dimensional at broad scales, yet its max-null benchmark is **100%** and its Monte Carlo $p=1$. Its marginal scale disparity suffices to explain the apparent finding under the reference.

**Decision.** For this demonstration, follow up a possible geometry only when at least two adjacent predeclared scales exceed the max-null benchmark and the scan is unusual at the 0.05 level. The ring supports follow-up on an intermediate-scale, locally one-axis representation. It does not establish dimension one for the noisy law. The anisotropic result gives no evidence beyond the declared independent marginals. Do not convert either curve into a projection or feature-removal decision without an out-of-source comparison relevant to the task. See the [parent-source case](Case-Source-Grouped-Representation.md) for why neighbor provenance also matters.

## Reproduce

Use the [Phase 4 runner](../../analysis/wiki_phase4.py). It prints the fixed-seed curves, the null means and the scale-search calibration.

```powershell
uv run --locked python -m analysis.wiki_phase4
```
