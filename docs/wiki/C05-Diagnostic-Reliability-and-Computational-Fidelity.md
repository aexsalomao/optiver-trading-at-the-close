# C05 · Diagnostic reliability and computational fidelity

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Diagnostic guide · draft. **Owner** C05, uncertainty and fidelity of empirical diagnostics. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md) and [C04](C04-Identification-and-Sensitivity.md), plus the sampling design. **Evidence** Observed sample, design metadata, search history, and numerical comparison or error bound when relevant. **Applies to** Empirical diagnostics across independent, grouped, temporal, wide and approximate computation regimes. **Reviewed** 2026-12-10.

A diagnostic is reliable for a decision when its estimand, precision, sensitivity and computational accuracy support the distinction the decision needs. An exact calculation can still describe the wrong population. A consistent estimator can still be too noisy for the available sample.

## Reliability record

| Check | Record and interpretation |
| --- | --- |
| Estimand and comparison | Document the object, encoding, unit, target population, effect size and comparator. Use [C04](C04-Identification-and-Sensitivity.md) if the question requires unobserved information. |
| Independent information | Report rows, eligible cases and relevant events, groups or periods. Record the dependence model and weights. Repeated rows within a few groups do not supply independent replications. |
| Bias and resolution | State the estimator assumptions and likely biases from sparse cells, selection, missingness, heavy tails or regularization. Check how much precision is needed to distinguish decisions. |
| Uncertainty and search | Explain how intervals or null calibration reflect the design, and disclose features, slices, transformations and thresholds tried. Calibrate the selection rule or seek confirmation on untouched units. |
| Sensitivity | Repeat over choices that could plausibly change the result, such as scales, masking, model assumptions, periods and anomalous groups. Give the decision-relevant range. |
| Numerical fidelity | Record precision, tolerance, method, fit scope and random seeds. Compare to a trusted calculation on suitable cases, or check an error bound, residual or exact known-truth fixture. |

Choose uncertainty at the estimand's level. A grouped outcome may require whole-group resampling with enough exchangeable groups. A time series can need blocks or a process model that reflects its dependence. Check plausible block lengths and report how few independent blocks actually inform the contrast. A row permutation needs its own exchangeability argument. More resampling repetitions reduce Monte Carlo error; they do not increase the number of independent observation units.

## Worked example: the largest correlation

Twenty candidate features are generated independently as noise. The analyst screens every pair and reports the pair with the largest absolute sample correlation. There are 190 comparisons. The marginal null for one named pair does not calibrate the largest value selected from all 190, even when the columns are independent in the population. Pair statistics sharing a column can themselves be dependent.

For a known-truth fixture, generate datasets with the same $n$, $p$, marginal distributions and null model, then rerun all preprocessing, screening and pair selection on every replicate. Compare the observed maximum to the replicate maxima. If using this procedure on real data, justify the null relative to actual group structure, missingness and dependence. To confirm a named pair, freeze the hypothesis and examine independent observations under the intended design. If the original search also tried subgroups or scales, include those choices in the calibration or treat them as exploration.

## Worked example: approximation at a decision boundary

Suppose a compressed representation is proposed to retain 90% of the squared singular-value mass under a declared centering and scale. A fast approximation reports 90.2%. If a credible approximation error bound for that fraction is ±0.5 percentage points, exact retention could be below the threshold. Increase fidelity or report the result as unresolved. A direct decomposition on a representative subset can expose approximation failures, but does not by itself bound full-data error. Even a verified 90% fraction establishes reconstruction under the declared metric. Predictive quality still requires a task comparison.

## Report the strength of evidence

- **Descriptive.** The result documents these records or fitted artifacts under the stated computation.
- **Fit for the comparison.** Its effect, uncertainty and sensitivity resolve the declared contrast in the intended regime.
- **Inconclusive.** Materially different conclusions remain plausible. Report the sample or compute limit and what evidence could resolve it.
- **Assumption-dependent.** The claim changes under credible alternatives. Carry forward the relevant sensitivity results.

**Related** [D01](D01-Choose-a-Feature-Intervention.md) for deciding whether the diagnostic merits action and [D02](D02-Validation-and-Comparative-Evidence.md) for validating a proposed feature change.

**References** Morris, White and Crowther, [*Using Simulation Studies to Evaluate Statistical Methods*](https://arxiv.org/abs/1712.03198), for known-truth study design. Benjamini and Hochberg, [*Controlling the False Discovery Rate*](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x), for controlling a specified discovery error rate under stated conditions.
