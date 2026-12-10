# D01 · Choose a feature intervention

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Decision guide · draft. **Owner** D01, choice of feature intervention. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C04](C04-Identification-and-Sensitivity.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** A diagnostic result, plausible alternatives, an admissible baseline and a declared task. **Applies to** Feature repair, recoding, construction, acquisition, compression and removal. **Reviewed** 2026-12-10.

A diagnostic can motivate an intervention when there is a credible mechanism linking the observation to loss, cost or reliability. Record competing explanations and include retaining the baseline as an option. A missing value, high correlation or small singular value alone gives little guidance about whether a feature should change.

## Decision record

Fill one record for each distinct decision. Group variants that test the same mechanism.

| Field | What to record |
| --- | --- |
| Decision and baseline | What would change, for whom, on which eligible data, and relative to which existing procedure. Include keeping the baseline. |
| Claim and evidence | The object or estimand, diagnostic, comparator, uncertainty and sampling units. If identifying the claim needs assumptions, describe the result under plausible alternatives. |
| Competing explanations | Sources that could produce the same signal, the checks that can distinguish them, and any reason to stop before fitting. |
| Mechanism and falsifier | Specify the learner and how the proposed change could affect information, model expressibility, optimization, cost or resilience. Name a pattern that would contradict that explanation. |
| Candidate and downsides | State needed inputs and fitted state, availability, affected cases and what could be lost, such as a rare condition or a backup signal. |
| Experiment and threshold | Define holdout unit, paired comparison, matching of tuning and resources, primary effect, minimum worthwhile gain and constraints on slices or latency. Set these before evaluation. |
| Decision and next evidence | Choose retain, replace, reject or defer. Record evidence that would reopen the decision, including collection required to resolve uncertainty. |

Keep **fitted reliance**, **refitted performance** and **acquisition value** separate. Perturbing a feature in a fitted model tests reliance under that perturbation, which may generate unrealistic combinations. Removing or adding it and refitting tests a training procedure. Changing whether a measurement is collected can change coverage, outcome observation or policy, and can require a new design.

## Apply the worksheet

| Finding | Competing explanations and follow-up | Conditional action and reason to keep the baseline |
| --- | --- | --- |
| Two valid features are nearly duplicates | Check lineage, units, outage patterns and predictive differences within groups. Regularized models may change when collinear columns are removed because their effective penalties change. | Compare grouped removal, aggregation or a retuned regularized fit. Keep both if they offer resilience to source failures or removal produces no worthwhile cost saving. |
| A missingness indicator is predictive | Check release timing, eligible groups and collection policy. A mask can be a proxy for who was measured, a stable phase signal or a recording failure. | Test the indicator with a serving replay and policy-relevant slices. Retain the baseline if the candidate depends on a mask policy that does not generalize. [C04](C04-Identification-and-Sensitivity.md) |
| A projection removes a small-variance direction | Check scaling, numerical noise, measurement resolution and supervised relevance. A small-variance contrast may carry the signal. | Compare a full regularized design, projection and protected contrast. Keep the full representation when the projection loses signal or offers too little cost benefit. |

## Example proposal: a 30-second auction lag

Use the Optiver [current-row baseline](Validation-and-Baselines.md) as the comparator and add a 30-second same-stock, same-day WAP lag. The hypothesis is that a recent movement helps the learner track the auction state. The [feature profile](Feature-EDA.md) documents the expected missing lag at seconds 0, 10 and 20. A cross-day join or backward fill from later snapshots could manufacture a gain. An improvement confined to rows with unavailable lag values would also be inconsistent with the proposed lag-value mechanism and could reflect the mask or model fitting effects.

Specify an unavailable-history path and evaluate the full eligible cohort. Compare the baseline, a baseline with only a lag-availability indicator if needed to test the mask explanation, and the candidate with the actual lag when available. Use paired forward evaluations by day, with auction-phase slices and comparable tuning. Set a minimum worthwhile MAE reduction in basis points and an acceptable latency and early-auction error limit before seeing protected results. If there is no trustworthy replay or the resulting uncertainty spans both harm and a worthwhile gain, keep the baseline for now and record what would resolve the issue.

**Validated by** [D02](D02-Validation-and-Comparative-Evidence.md). The [Optiver case study](Case-Optiver-Auction-Lag.md) reports the measured forward development comparison for this proposal.

**Reference** Guyon and Elisseeff, [*An Introduction to Variable and Feature Selection*](https://jmlr.org/papers/volume3/guyon03a/guyon03a.pdf), for feature-selection objectives and method families.
