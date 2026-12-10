# Feature space analysis and engineering

[← Project overview](Home.md) · [Glossary](Feature-Space-Glossary.md) · [Method cards](Feature-Space-Methods.md) · [Case studies](Feature-Space-Cases.md)

This reference starts with the information a system can use, then asks what a diagnostic establishes and which decision it could change. The chapter registry follows the [wiki architecture](../../documents/deep-dive-eda-architecture.md). Phase 4 adds [advanced method benchmarks](Feature-Space-Cases.md#phase-4-method-benchmarks) with simple baselines, failure regimes and reproducible comparisons.

## Find an answer

| Question | Start here |
| --- | --- |
| A historical feature value exists. Was it available when a prediction had to be made? | [C01 · Audit a prediction at the cutoff](C01-Observation-Task-and-Information-Contracts.md#worked-example-an-unavailable-feature) |
| Labels are missing for some eligible cases. Can I estimate risk for everyone? | [C04 · Bound the missing-label result](C04-Identification-and-Sensitivity.md#worked-example-two-compatible-label-laws) |
| I found a striking effect after searching many features. What evidence could confirm it? | [C05 · Assess reliability after a search](C05-Diagnostic-Reliability-and-Computational-Fidelity.md#worked-example-the-largest-correlation) |
| A diagnostic suggests dropping or changing a feature. What should I compare? | [D01 · Define the decision and alternatives](D01-Choose-a-Feature-Intervention.md#decision-record) |
| A feature ablation improved MAE. Is the gain large and reliable enough to keep it? | [D02 · Interpret a paired gain](D02-Validation-and-Comparative-Evidence.md#worked-example-a-positive-but-inconclusive-gain) |
| All the pairwise checks look harmless. Could a useful joint pattern still be present? | [Parity and XOR](Case-Parity-and-XOR.md) → [P02 · Joint laws](P02-Joint-and-Conditional-Laws.md) |
| The top component explains almost all the variance. Can I discard the rest? | [Low-variance signal](Case-Low-Variance-Signal.md) → [P03 · Spectrum and conditioning](P03-Linear-Geometry-Spectrum-and-Conditioning.md) |
| Does a same-session lag survive timing checks and improve a forward comparison? | [Optiver auction lag](Case-Optiver-Auction-Lag.md) → [P05 · Indexed processes](P05-Temporal-Spatial-and-Grouped-Processes.md) |
| Two probes give almost identical rankings. Can one replace the other? | [Small measured sample](Case-Small-Measured-Sample.md) → [C02 · Record integrity and measurement](C02-Record-Integrity-and-Measurement.md) |
| Is my embedding recovering useful structure or finding other views of the same source? | [Source-grouped representation](Case-Source-Grouped-Representation.md) → [P04 · Metric and latent structure](P04-Metric-Latent-and-Multiscale-Structure.md) |
| The alert rate is unchanged and many labels are pending. Can we judge model risk? | [Rare events and delayed labels](Case-Rare-Events-and-Delayed-Labels.md) → [P06 · Shift](P06-Environments-Overlap-and-Shift.md) → [D03 · Reassessment](D03-Deployment-Evidence-and-Reassessment.md) |
| My covariance is singular. Which structure is safe to impose? | [Covariance shrinkage](Method-Covariance-Shrinkage.md) |
| Which dependencies survive conditioning on the other features? | [Structured dependence](Method-Structured-Dependence.md) |
| Does the apparent local dimension survive a matched scale baseline? | [Calibrated geometry](Method-Calibrated-Geometry.md) |

For a new project, fill out [C01](C01-Observation-Task-and-Information-Contracts.md) and protect the [D02 evaluation](D02-Validation-and-Comparative-Evidence.md#choose-the-evaluation-target-and-split) before profiling data that might influence the feature pipeline. Use [C04](C04-Identification-and-Sensitivity.md) to check whether the claim is identifiable, [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) to judge the evidence, and [D01](D01-Choose-a-Feature-Intervention.md) to record the alternatives and proposed experiment. The [Optiver feature profile](Feature-EDA.md), [target definition](Prediction-Target.md) and [baseline protocol](Validation-and-Baselines.md) are project examples.

## Chapter registry

IDs are stable. Draft chapters have an initial reference page. Planned chapters have an owner here and can be cited by ID until a page exists.

| Part | ID | Canonical question | Status |
| --- | --- | --- | --- |
| I · Contracts and evidence | [C01](C01-Observation-Task-and-Information-Contracts.md) | What are the unit, task, and available information? | Draft |
| I | [C02](C02-Record-Integrity-and-Measurement.md) | Which variation comes from records, instruments, or measurement? | Draft |
| I | [C03](C03-Sampling-Observation-and-Dependence-Units.md) | Who is sampled and what is observed or missing? | Draft |
| I | [C04](C04-Identification-and-Sensitivity.md) | Which claims are identified and which depend on assumptions? | Draft |
| I | [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) | Is the diagnostic reliable enough for the intended decision? | Draft |
| II · Observable feature structure | [P01](P01-Marginal-Laws-Support-and-Constraints.md) | What do marginal laws, support and constraints show? | Draft |
| II | [P02](P02-Joint-and-Conditional-Laws.md) | What joint or conditional structure is present? | Draft |
| II | [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md) | Which linear directions, spectra and conditioning matter? | Draft |
| II | [P04](P04-Metric-Latent-and-Multiscale-Structure.md) | What structure depends on the metric, scale or latent model? | Draft |
| II | [P05](P05-Temporal-Spatial-and-Grouped-Processes.md) | How do time, space and groups change the analysis? | Draft |
| II | [P06](P06-Environments-Overlap-and-Shift.md) | What changes across environments and where is there overlap? | Draft |
| III · Learning and representations | [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) | What is relevant for this target, loss and baseline? | Draft |
| III | [L02](L02-Inductive-Bias-Sample-Efficiency-and-Optimization.md) | What can this model class and training budget learn from the representation? | Draft |
| III | [L03](L03-Feature-Maps-and-the-Price-of-Information.md) | What does a feature map change, preserve or cost? | Draft |
| IV · Decisions and verification | [D01](D01-Choose-a-Feature-Intervention.md) | Which feature intervention is worth testing? | Draft |
| IV | [D02](D02-Validation-and-Comparative-Evidence.md) | What comparison would justify a decision? | Draft |
| IV | [D03](D03-Deployment-Evidence-and-Reassessment.md) | What should trigger reassessment in deployment? | Draft |

### Page conventions

A page records its stable ID, type, status, claim owner, evidence required, prerequisites, applicable regimes, review date and sources. Use the [glossary](Feature-Space-Glossary.md) for short definitions. The owning chapter carries the full argument. Use descriptive links in prose and name the relationship when it helps.

| Link | Meaning |
| --- | --- |
| **Prerequisite** | A concept or contract the reader needs before using the page. |
| **Defines** | The canonical page for an object, property, or estimand. |
| **Estimates** or **tests** | The statistical target addressed by the method. |
| **Intervenes on** | The feature, observation process, or model behavior an action changes. |
| **Validated by** | The protocol used to evaluate a claim or intervention. |
| **Case** | A worked example or known-truth fixture. |

Mark claims as mathematical results, established methods under stated conditions, empirical findings, model-dependent hypotheses, or open questions. An illustrative number should say which fixture produced it. Case and study references belong with the claims they support.
