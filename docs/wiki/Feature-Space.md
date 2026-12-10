# Feature space analysis and engineering

[← Project overview](Home.md) · [Glossary](Feature-Space-Glossary.md)

This reference starts with the information a system can use, then asks what a diagnostic establishes and which decision it could change. The chapter registry follows the [wiki architecture](../../documents/deep-dive-eda-architecture.md). Phase 1 covers the path from defining a feature proposal to deciding whether the evidence supports it.

## Find an answer

| Question | Start here |
| --- | --- |
| A historical feature value exists. Was it available when a prediction had to be made? | [C01 · Audit a prediction at the cutoff](C01-Observation-Task-and-Information-Contracts.md#worked-example-an-unavailable-feature) |
| Labels are missing for some eligible cases. Can I estimate risk for everyone? | [C04 · Bound the missing-label result](C04-Identification-and-Sensitivity.md#worked-example-two-compatible-label-laws) |
| I found a striking effect after searching many features. What evidence could confirm it? | [C05 · Assess reliability after a search](C05-Diagnostic-Reliability-and-Computational-Fidelity.md#worked-example-the-largest-correlation) |
| A diagnostic suggests dropping or changing a feature. What should I compare? | [D01 · Define the decision and alternatives](D01-Choose-a-Feature-Intervention.md#decision-record) |
| A feature ablation improved MAE. Is the gain large and reliable enough to keep it? | [D02 · Interpret a paired gain](D02-Validation-and-Comparative-Evidence.md#worked-example-a-positive-but-inconclusive-gain) |

For a new project, fill out [C01](C01-Observation-Task-and-Information-Contracts.md) and protect the [D02 evaluation](D02-Validation-and-Comparative-Evidence.md#choose-the-evaluation-target-and-split) before profiling data that might influence the feature pipeline. Use [C04](C04-Identification-and-Sensitivity.md) to check whether the claim is identifiable, [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) to judge the evidence, and [D01](D01-Choose-a-Feature-Intervention.md) to record the alternatives and proposed experiment. The [Optiver feature profile](Feature-EDA.md), [target definition](Prediction-Target.md) and [baseline protocol](Validation-and-Baselines.md) are project examples.

## Chapter registry

IDs are stable. Draft chapters have an initial reference page. Planned chapters have an owner here and can be cited by ID until a page exists.

| Part | ID | Canonical question | Status |
| --- | --- | --- | --- |
| I · Contracts and evidence | [C01](C01-Observation-Task-and-Information-Contracts.md) | What are the unit, task, and available information? | Draft |
| I | C02 | Which variation comes from records, instruments, or measurement? | Planned |
| I | C03 | Who is sampled and what is observed or missing? | Planned |
| I | [C04](C04-Identification-and-Sensitivity.md) | Which claims are identified and which depend on assumptions? | Draft |
| I | [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) | Is the diagnostic reliable enough for the intended decision? | Draft |
| II · Observable feature structure | P01 | What do marginal laws, support and constraints show? | Planned |
| II | P02 | What joint or conditional structure is present? | Planned |
| II | P03 | Which linear directions, spectra and conditioning matter? | Planned |
| II | P04 | What structure depends on the metric, scale or latent model? | Planned |
| II | P05 | How do time, space and groups change the analysis? | Planned |
| II | P06 | What changes across environments and where is there overlap? | Planned |
| III · Learning and representations | L01 | What is relevant for this target, loss and baseline? | Planned |
| III | L02 | What can this model class and training budget learn from the representation? | Planned |
| III | L03 | What does a feature map change, preserve or cost? | Planned |
| IV · Decisions and verification | [D01](D01-Choose-a-Feature-Intervention.md) | Which feature intervention is worth testing? | Draft |
| IV | [D02](D02-Validation-and-Comparative-Evidence.md) | What comparison would justify a decision? | Draft |
| IV | D03 | What should trigger reassessment in deployment? | Planned |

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
