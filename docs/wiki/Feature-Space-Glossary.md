# Feature space glossary

[← Feature space wiki](Feature-Space.md)

Use the qualifiers below when writing a diagnostic or comparing features. The [chapter registry](Feature-Space.md#chapter-registry) identifies planned owners.

## Data and the prediction boundary

| Term | Working definition |
| --- | --- |
| Observation unit | The thing a record describes, such as a stock at an auction timestamp. Distinguish it from the unit sampled, resampled or used to measure generalization. [C01](C01-Observation-Task-and-Information-Contracts.md) |
| Parent source | The original item from which several records or views were derived, such as an image underlying multiple crops. A candidate for the split unit when generalizing to new originals. [P04](P04-Metric-Latent-and-Multiscale-Structure.md) |
| Eligibility | The condition for belonging in a study or metric denominator. An eligible record can have an unavailable feature or an unobserved outcome. |
| Event time / availability time | When the underlying event occurred versus when its recorded value could first be consumed. Revised values have their own availability times. [C01](C01-Observation-Task-and-Information-Contracts.md#replay-a-historical-prediction) |
| Information set | The values and legitimately fitted state available to the prediction procedure at its cutoff. Specify sources, clocks, allowed history and batch scope. [C01](C01-Observation-Task-and-Information-Contracts.md) |
| As-of replay | Reconstructing the inputs and state that an actual historical prediction could have used, with the source version then available. |
| Leakage | Use of information for feature construction, fitting, tuning or evaluation outside the declared boundary. Using a future release in an input and selecting features after repeated test-set inspection are distinct forms. [C01](C01-Observation-Task-and-Information-Contracts.md) · [D02](D02-Validation-and-Comparative-Evidence.md) |
| Missingness / censoring / truncation | An eligible field is unobserved; only a restriction on a value is observed; or some cases are absent from the records by design. Record structural absence, impending release and collection failure separately where known. [C04](C04-Identification-and-Sensitivity.md) |

## From an observation to a claim

| Term | Working definition |
| --- | --- |
| Sample property | A feature of the specified finite array or records, such as the rank of a particular encoded matrix. A population claim needs a sampling or process model. |
| Estimand / estimator / estimate | The target quantity; the rule for inferring it; and the value produced on the data. [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) |
| Identification | Whether the estimand is uniquely determined by the observable law under stated assumptions. A range rather than a point may be identified. [C04](C04-Identification-and-Sensitivity.md) |
| Estimability | Whether a particular design and sample supply enough information for the needed precision. Identification alone does not ensure this. [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) |
| Dependence / conditional independence | Dependence means a specified joint law fails to factor into its marginals. Conditional independence requires factorization given the specified conditioning variables, almost surely under their distribution. Zero Pearson correlation generally establishes neither independence nor a causal result. [P02](P02-Joint-and-Conditional-Laws.md) |
| Support / overlap | The region a law can occupy, and the region where relevant populations or groups can be meaningfully compared. Exact overlap and practical overlap differ when a region has very little data. [P06](P06-Environments-Overlap-and-Shift.md) |
| Distribution shift | A change in a specified law across environments. Name whether inputs, outcomes, their relationship, or the outcome observation process changed. [P06](P06-Environments-Overlap-and-Shift.md) |
| Sensitivity analysis | Repeating a claim under specified alternative assumptions, designs or computations. Report which assumptions change the decision. [C04](C04-Identification-and-Sensitivity.md) · [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) |
| Effective sample size | An estimand- and design-specific summary of precision relative to a declared reference sampling scheme. It is not simply the number of rows after filtering. [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) |
| Diagnostic | An observable check or estimate combined with a comparison or reference and explicit result language. A bare statistic need not diagnose its cause. |

## Representation and learning

| Term | Working definition |
| --- | --- |
| Nominal dimension / rank | The encoded coordinate count; and the number of linearly independent directions in a finite matrix. Numerical rank adds a tolerance and scaling convention. [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md) |
| Effective rank / intrinsic dimension | Effective rank describes spectral concentration under a declared formula. Intrinsic dimension describes degrees of freedom in a specified geometric model and scale. Neither is the nominal coordinate count. [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md) for spectrum; [P04](P04-Metric-Latent-and-Multiscale-Structure.md) for intrinsic dimension. |
| Predictive dimension | The amount of representation needed to meet a stated loss tolerance within a declared map family, environment and budget. [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) |
| Predictive information | A precise information-theoretic quantity about a target when defined, such as conditional mutual information, or a looser phrase that should be replaced by the actual estimand. Predictive risk and measured importance are different quantities. [P02](P02-Joint-and-Conditional-Laws.md) · [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) |
| Redundancy | A relation defined relative to a target and criterion, such as exact duplication, reconstruction under a specified distortion, or negligible incremental risk reduction given other features. [P02](P02-Joint-and-Conditional-Laws.md) for structure; [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) for risk. |
| Feature importance | An overloaded term. Name whether the result measures fitted-model reliance under a perturbation, refit gain given a baseline, or the value of acquiring a source. [D01](D01-Choose-a-Feature-Intervention.md) |
| Inductive bias | Constraints or preferences the learning procedure places on functions, such as axis-aligned splits or coordinate penalties. The same information can be easier to use under a different feature map. [L02](L02-Inductive-Bias-Sample-Efficiency-and-Optimization.md) |

## Comparing actions

| Term | Working definition |
| --- | --- |
| Fixed-fit risk / procedure risk | Expected loss of a specific frozen artifact versus expected loss over new fits from a stated training and selection procedure at a stated training size and design. [D02](D02-Validation-and-Comparative-Evidence.md#choose-the-evaluation-target-and-split) |
| Paired comparison | Baseline and candidate supply losses on the same evaluation units. Analyze their differences at an appropriate dependence unit. [D02](D02-Validation-and-Comparative-Evidence.md#compute-and-interpret-the-paired-effect) |
| Label maturity | The amount of outcome history observable at a defined age for a prediction cohort, measured against a label horizon and collection contract. Time alone may leave some outcomes unobserved. [D03](D03-Deployment-Evidence-and-Reassessment.md) |
| Minimum worthwhile improvement | The smallest gain that would justify the candidate's cost and downside given the task. Set it before reading protected results. [D01](D01-Choose-a-Feature-Intervention.md#decision-record) |
| Inconclusive result | The evidence does not distinguish between materially different decisions at the required precision. This differs from showing no meaningful difference under a justified equivalence margin. [D02](D02-Validation-and-Comparative-Evidence.md#worked-example-a-positive-but-inconclusive-gain) |
