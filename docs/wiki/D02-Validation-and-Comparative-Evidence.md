# D02 · Validation and comparative evidence

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Diagnostic and decision guide · draft. **Owner** D02, evaluation design and interpretation of comparative risk. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C04](C04-Identification-and-Sensitivity.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). Use [D01](D01-Choose-a-Feature-Intervention.md) when evaluating a proposed feature decision. **Evidence** Deployment contract, protected evaluation units, comparable predictions and admissible labels. **Applies to** Fixed artifacts and training procedures, with independent, grouped or chronological evaluation. **Reviewed** 2026-12-10.

A comparison should estimate the gain of a specified artifact or procedure for a specified deployment population. Write that target and protect the evaluation units before diagnostics influence feature selection, transformation, tuning or early stopping.

## Choose the evaluation target and split

| Question | Target | Evaluation design |
| --- | --- | --- |
| Which of these already-fitted artifacts works better? | Risk difference for the frozen fits on new eligible units. | Freeze artifacts and thresholds; run both on the same protected units. Uncertainty across future observations for these fits does not account for training variation. |
| Which procedure should we rerun as data arrive? | Expected risk difference across fits of the full feature, training and tuning procedures, at a stated training size, design and deployment setting. | Repeat the complete procedures in outer evaluations. Rerun data-dependent model and transform choices within each outer training window. Where selection is needed, tune using admissible inner data. |

Choose the protection unit by deployment scenario. Split at the patient, stock group, site or source asset when the task needs new units. Use forward splits when deployment predicts later times, even for familiar entities. Derived examples such as crops or overlapping windows inherit their parent dependence. In temporal cases verify which labels have matured before fitting, and check interval overlap using the actual prediction and outcome windows. Exclude overlapping or unavailable training information if it violates the comparison. A fixed gap by row count cannot replace that check.

## Run a paired comparison

1. **Before fitting**, record eligibility, fallbacks, target, weighting, smallest worthwhile effect, important strata and resource budget. Document which candidate choices consumed development data and freeze the comparison plan.
2. **Inside each fit**, repeat the declared selection procedure; fit imputers, scalers, encoders and feature selection using admissible training data. Keep early stopping and tuning inside development or inner data. Use [C01 replay](C01-Observation-Task-and-Information-Contracts.md#replay-a-historical-prediction) for features derived from time-dependent state.
3. **On protected units**, run both pipelines under equal information and comparable tuning when those are part of the contrast. Record differences in budget or access if deliberately varied. Keep the denominator fixed for the target comparison. If a method cannot predict some eligible rows, evaluate its specified fallback or account for abstention and coverage in the loss. Complete-case-only performance answers a narrower question.
4. **After scoring**, report the effect and uncertainty, cost, coverage, prespecified slices, and an interpretation tied to the decision. If supporting evidence is missing for part of the target population, bound or narrow the claim using [C04](C04-Identification-and-Sensitivity.md).

## Compute and interpret the paired effect

For case $i$, define the difference as baseline loss minus candidate loss, $d_i=\ell(y_i,\widehat y_{B,i})-\ell(y_i,\widehat y_{C,i})$. Positive values favor the candidate. Estimate the mean difference at the declared weights. For row-weighted MAE, aggregate all eligible row-level absolute-error differences (weighted if required). If the target instead gives equal weight to each trading day, form each day's mean difference, then average the days. Unequal daily row counts can make those two contrasts differ.

Quantify uncertainty using the dependence and weighting of that contrast. For day-based evaluation, keep contemporaneous stocks together when analyzing matched differences. Examine serial dependence across days before choosing a day or block analysis and report the available replication. When making a procedure-level claim, shared training sets and overlapping folds may contribute additional dependence. Treating fold scores as independent repetitions is generally unjustified. Specify whether the interval covers variation over evaluation units for the fitted artifacts or uncertainty for the full training procedure. If the latter cannot be quantified with the design, state the limit. Send estimator or approximation questions to [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md).

## Worked example: a positive but inconclusive gain

In a hypothetical paired study, the baseline's MAE is 5.10 bps and the candidate's is 5.04 bps on the same eligible rows. The point estimate is a **0.06 bps improvement**. Suppose the prespecified uncertainty procedure, at an appropriate dependence unit, gives an interval of **−0.02 to 0.14 bps**. If the minimum worthwhile gain is 0.05 bps, the study is inconclusive: the interval contains both degradation and worthwhile improvement. Retaining the baseline pending more independent evaluation is consistent with this evidence. This comparison does not show equivalence. An equivalence claim would require a separately justified margin and an uncertainty procedure that supports it.

For the Optiver project, the [initial last-30-day holdout](Validation-and-Baselines.md) informs early stopping. Treat its reported MAE as development evidence. Evaluate feature choices using fresh forward periods under the declared evaluation design. Record the 60-second label horizon, complete-day grouping, scoring denominator, and phase coverage, with no use of future releases. The numbers above are illustrative and are not an Optiver score.

**References** Cawley and Talbot, [*On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*](https://www.jmlr.org/papers/v11/cawley10a.html), for selection bias. Roberts et al., [*Cross-Validation Strategies for Data with Temporal, Spatial, Hierarchical, or Phylogenetic Structure*](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file), for evaluation under structured sampling. Bengio and Grandvalet, [*No Unbiased Estimator of the Variance of K-Fold Cross-Validation*](https://jmlr.csail.mit.edu/papers/volume5/grandvalet04a/grandvalet04a.pdf), for limits of variance estimation from folds alone.
