# P06 · Environments, overlap and shift

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md) · [D03 · Deployment evidence](D03-Deployment-Evidence-and-Reassessment.md)

**Type and status** Property and diagnostic guide · Phase 3 draft. **Owner** P06, comparison of environments and limits of transport. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C03](C03-Sampling-Observation-and-Dependence-Units.md), [C04](C04-Identification-and-Sensitivity.md), [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md), [P02](P02-Joint-and-Conditional-Laws.md) and [P05](P05-Temporal-Spatial-and-Grouped-Processes.md) for indexed environments. **Evidence** Comparable source and target records, cohort composition, feature availability and label coverage for claims about outcomes. **Applies to** Time, sites, pipelines, instruments and deployment populations. **Reviewed** 2026-12-10.

A shift claim needs a reference environment, a comparison environment and a description of what differs. Fix units, schema or feature version, eligibility, context and outcome maturity first. A change in the mix of sites can alter pooled distributions without changing their within-site distributions. Conversely, two environments with identical marginal distributions of each feature can have different joint support.

## What changed and what stays comparable?

| Claim | Meaning and evidence boundary |
| --- | --- |
| Observable input or mask shift | An effect in the distribution of recorded inputs or availability flags. Check within-stratum versus pooled differences, plausible seasonality, instrumentation and what is actually eligible. Labels are unnecessary for this claim. |
| Covariate shift | A model in which the input distribution changes and $P(Y\mid X)$ stays invariant on relevant support. An input test alone cannot establish that invariance. |
| Label shift | A model in which class proportions change while $P(X\mid Y)$ stays stable. Label-shift estimation from predictions needs additional conditions, including an identifiable class mixture for the chosen predictor. |
| Conditional or concept shift | A change in $P(Y\mid X)$ for a declared target and context. Equal input distributions and equal prevalence do not ensure equality of the conditional law. Use appropriate mature labels or an explicit identification strategy. |
| Outcome observation shift | The timing or selection of labels changes. The observed label distribution can move even if the full-data risk stays the same. Check [C04](C04-Identification-and-Sensitivity.md) before extrapolating from labelled cases. |

Start with effect sizes and eligible denominators by environment and among relevant strata. For joint comparisons, choose a relevant distance, kernel or out-of-sample domain classifier with fitted-state and split boundaries in place. Choose a null and uncertainty procedure that respect grouping or temporal dependence. Distinguishing two samples does not by itself identify a cause, indicate a predictive problem or justify retraining. Check whether the result survives comparison at matched calendar phases and source versions.

## Overlap and risk transport

Record target regions with sufficient reference support, target regions with few comparable records, and regions with no support. Compare counts, weight tails and sensitivity to clipping or an overlap restriction. If using weights, disclose the weighted population and report weight concentration, such as $(\sum_i w_i)^2/\sum_i w_i^2$ as an unequal-weight diagnostic. Dependence can further limit effective information.

Under covariate shift for a frozen prediction rule and an unchanged loss and measurement contract, target risk can be written as a reference expectation weighted by the target-to-reference input density ratio, provided the target input law is absolutely continuous with respect to the reference input law and the expectation is well-defined. Extreme estimated ratios, missing labels, strong dependence or lack of common support can make this practically unreliable. A covered-support risk, a bound or a targeted label audit may be more informative than a single transported estimate. An overlap restriction or clipping can change the target or introduce bias; state the resulting contrast.

In the [delayed-label case](Case-Rare-Events-and-Delayed-Labels.md), both cohorts have the same inputs, alert rates and mature event prevalence. Future labels reveal that positives have moved from the alerted group to the unalerted group. At day seven, missing labels leave a wide range of possible recall. This case separates a property of the observable inputs, a property of the eventual outcome law, and an operational decision. Use [D03](D03-Deployment-Evidence-and-Reassessment.md) to decide what to monitor or investigate.

**References** [Rabanser, Günnemann and Lipton on comparing shift detectors](https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html) and [Lipton, Wang and Smola on label-shift identification](https://proceedings.mlr.press/v80/lipton18a.html).
