# C04 · Identification and sensitivity

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Decision guide · draft. **Owner** C04, identification from an observation design. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), plus the sampling and measurement description for the case. **Evidence** Eligibility, observed values and masks, design assumptions, and any external measurements. **Applies to** Missing or selective outcomes, censoring, measurement error and transfer. **Reviewed** 2026-12-10.

A quantity is **identified** if every data-generating law consistent with the observable law and the assumptions gives it the same value. A quantity is **partially identified** when the evidence and assumptions restrict it to a set. These are questions about what an ideal, indefinitely large sample could reveal. [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) addresses what a finite sample can resolve.

## State the claim before estimating it

| Claim | Evidence it calls for |
| --- | --- |
| Coverage among eligible records | Observed masks and an eligible denominator. If entire cases can be absent, establish how the eligible population was enumerated. |
| Outcome risk among cases with labels | The observed-label law, a declared population and the task loss. Extending the estimate to everyone changes the target. |
| Outcome risk among all eligible cases | Labels for a defensible sample of missing cases, a justified identification assumption, or explicit bounds. |
| The effect of collecting a feature or changing a policy | An intervention or an identification argument for the changed decisions and outcomes, with support for the target policy. |
| The distribution of a latent true value | A defensible measurement error or censoring model and evidence such as instrument validation, repeat observations or known detection limits. |

Write down what is observed, what the claim concerns, and an alternative mechanism that gives the same observed data. If the alternatives imply different actions, state which additional assumption or evidence would separate them. For censoring, encode the observed interval or limit. For truncation, document which cases never entered the observed sample. A missing-value code alone does not tell you which mechanism applies.

## Worked example: two compatible label laws

Consider 100 eligible cases with a binary outcome. The label is observed for 50 cases. Among them, 30 are positive. Neither the missing mask nor the observed labels tell us the outcomes in the other 50.

| Completion of the missing outcomes | Positives among all 100 | Event rate |
| --- | ---: | ---: |
| None of the unobserved cases are positive | 30 | 30% |
| All unobserved cases are positive | 80 | 80% |

Both completions exactly match the records. For these 100 cases the sharp event-rate bounds are **30% to 80%** under the assumption that the observed labels are correct and the other labels are binary. A decision that changes at 60% cannot be recovered from these records alone. These are completion bounds for the finite cohort. Population bounds also require a sampling argument and uncertainty around the relevant proportions.

A useful sensitivity parameter is $q=\Pr(Y=1\mid R=0)$, the event rate in the unobserved group. For the example, the implied overall rate is $0.30+0.50q$. It exceeds 60% when $q>0.60$. A representative label audit within the missing group would inform $q$. A record-only regression that predicts which labels are missing can describe selection, but it cannot measure $q$.

## Decide how to proceed

- **Use a transparent assumption if supported.** For example, if label observation is independent of the outcome given fully observed context $Z$, estimate outcomes from observed cases within $Z$ and standardize over the eligible distribution of $Z$. This requires adequate support for observed labels in the target strata and a credible way to estimate conditional outcomes. Comparisons among observed records can help assess support. They cannot confirm what the unobserved outcomes would have been.
- **Report an assumption range when the design is weak.** Show how the target or decision varies over plausible outcome rates, censoring models or measurement errors. Keep uncertainty under each specified model separate from uncertainty about the model itself.
- **Collect targeted evidence if it could change the decision.** Examples are randomized label audits among missing cases, replicate instruments, or a prospective comparison. Record who can be sampled and who still lies outside the design.
- **Narrow the claim or defer if the decision remains unresolved.** A reliable description of the observed labels can still be useful. If evaluating the risk of a pipeline on all eligible cases, flag which contribution is unobserved and carry the relevant bounds or sensitivity analysis into [D02](D02-Validation-and-Comparative-Evidence.md).

A predictive missingness flag can reflect the collection policy. Its value may change if a measurement becomes universal, unavailable or associated with a different outcome. If a candidate changes the policy, use [D01](D01-Choose-a-Feature-Intervention.md) to state the intervention and what a retrospective comparison can establish.

**References** Manski, [*Partial Identification of Probability Distributions*](https://link.springer.com/book/10.1007/b97478), for identification regions. Little and Rubin, [*Statistical Analysis with Missing Data*](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119482260), for missing-data assumptions. Hernán and Robins, [*Causal Inference: What If*](https://miguelhernan.org/whatifbook), for selection and identification of interventions.
