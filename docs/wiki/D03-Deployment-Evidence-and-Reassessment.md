# D03 · Deployment evidence and reassessment

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md) · [Method cards](Feature-Space-Methods.md)

**Type and status** Decision guide · Phase 3 draft. **Owner** D03, serving verification, monitoring and operational reassessment. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C04](C04-Identification-and-Sensitivity.md), [P06](P06-Environments-Overlap-and-Shift.md) and [D02](D02-Validation-and-Comparative-Evidence.md). **Evidence** Serving logs, model and feature versions, eligibility, outcome clocks, coverage and re-evaluation design. **Applies to** Deployed features, delayed or selectively observed labels and policy feedback. **Reviewed** 2026-12-10.

Define what a monitor can establish and which action it is allowed to trigger. A source outage, an input drift alert and worse mature outcome risk require different responses. Reuse the observation contract for the live system and log the conditions under which it ceases to apply.

## Specify observable monitors and actions

| Monitor | Required denominator and comparator | Eligible action |
| --- | --- | --- |
| Serving contract | Eligible predictions and failure cases, broken down by version, time, source and fallback. Replay feature values, masks, state and row order against the expected pipeline. | For a verified contract violation, route to the source owner and a validated fallback or rollback. Confirm replay before restoring the feature. |
| Input coverage and shift | Comparable eligible input cohorts, clock and source versions, relevant strata, joint overlap and a practical effect threshold. | Check composition, data quality or source change. Escalate to a label audit if a risk question remains. |
| Label observation and maturity | Prediction cohort with one outcome definition and observation cutoff. Count eligible rows, observed labels, pending labels, excluded rows and positive events by relevant group. | Investigate a delay or collection failure. Defer risk claims or use bounds until supported. |
| Mature outcome risk | Matched outcome windows, relevant denominators and counts, decision loss and baseline. Report uncertainty and important slices. | When a decision-relevant change is supported, reopen [D01](D01-Choose-a-Feature-Intervention.md) and validate alternatives through [D02](D02-Validation-and-Comparative-Evidence.md). |

For every production monitor, record its owner, schedule, reference, metric, guardrail, false-alarm treatment and fallback. If testing repeatedly across time and slices, use a justified sequential plan, confirmation or a stated false-alert budget. An isolated threshold crossing, especially from a small cohort or during expected seasonality, can be a reason to investigate without sufficient evidence to change the model. Log the investigation and the conditions for escalation or closure.

## Choose cohorts by prediction time and evaluate label maturity

Define the prediction window and label horizon, then track age since prediction and the label's actual availability. Compare cohorts of equal maturity or restrict outcome decisions to cohorts that meet a declared coverage and delay contract. If age alone does not make the remaining labels observable, keep their status explicit and use [C04](C04-Identification-and-Sensitivity.md) for bounds or selection sensitivity. Counts matter for rare events: report true positives and missed outcomes as well as rates. An unavailable outcome must not contribute a negative label.

The [rare-event case](Case-Rare-Events-and-Delayed-Labels.md) has identical input and alert distributions, yet mature recall changes. At the early cutoff, only 1,486 of 2,000 labels are available and the observed labels cannot separate substantial degradation from adequate recall. The case sets a maturity gate for deciding when to compare losses, then assigns investigation and prospective comparison as steps before an operational policy change.

## Check whether the deployed policy changes the data

Actions can change exposure, outcomes or which labels will be collected. Shadow scoring can verify serving behavior and compare predictions against outcomes visible under the current policy. It generally cannot reveal outcomes under an action that never occurred. Off-policy evaluation needs a defensible causal identification argument, sufficient logged support and the relevant outcome observation; observed propensities alone do not remove unmeasured confounding. If those conditions are unavailable, limit the claim, design a representative audit, or seek a prospective comparison appropriate to the intervention.

Record the deployment contract, monitor snapshot, decision evidence, current action, owner and trigger for reopening. A rollback for a verified serving fault, a diagnostic audit of delayed labels, and a candidate model comparison should leave separate evidence records.

**Reference** [Perdomo et al., *Performative Prediction*](https://proceedings.mlr.press/v119/perdomo20a.html), for settings where predictions affect the future data distribution.
