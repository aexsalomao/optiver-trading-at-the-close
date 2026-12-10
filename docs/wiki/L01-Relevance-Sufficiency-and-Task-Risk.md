# L01 · Relevance, sufficiency and task risk

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Estimand guide · Phase 2 draft. **Owner** L01, target relevance and task risk. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C04](C04-Identification-and-Sensitivity.md), [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) and [P02](P02-Joint-and-Conditional-Laws.md). **Evidence** Admissible outcomes, a defined loss, feature information sets and the deployment population. **Applies to** Supervised prediction and explicitly defined unsupervised objectives. **Reviewed** 2026-12-10.

A feature's relevance is relative to your target, other information and loss. A variable can be useless on its own and indispensable once another variable is available. It can also appear useful alone and bring little incremental benefit to an existing learner.

| Question | Estimand or comparison |
| --- | --- |
| What does a feature say about the target alone? | Marginal association, information or the risk of an explicit univariate learner, compared with a label-frequency or other baseline. |
| What could new information add ideally? | The difference in optimal population risks using the baseline information set and its expansion, under the declared loss and environment. |
| What did this fitted model use? | Loss or predictions under a specified perturbation with the fitted state fixed. Check that perturbed feature combinations have meaningful support. |
| Would a model trained with this feature perform better? | Paired refit risk difference using comparable tuning and protected evaluation. |
| Would collecting a source improve the system? | Risk, coverage and cost under an acquisition policy; changes to who is measured or labelled may require a different design. |

For finite-class prediction with log loss, Bayes risk given $Z$ is conditional entropy $H(Y\mid Z)$. Its reduction when $W$ is added is $I(Y;W\mid Z)$ in the same log units. The identity concerns optimal conditional probabilities, not the gain of a particular fitted procedure. A different loss asks a different question. For unsupervised representations, define a reconstruction, stability or external objective before calling one representation more useful.

In the [XOR case](Case-Parity-and-XOR.md#supervised-task-xor), either feature alone gives the same class probabilities as the no-feature baseline. Adding the second feature gives one bit of conditional information given the first. [L02](L02-Inductive-Bias-Sample-Efficiency-and-Optimization.md) explains why an additive model can still fail with both bits present.

**References** Cover and Thomas, [*Elements of Information Theory*](https://www.wiley.com/en-us/elements-of-information-theory-2nd-edition-p-9780471241959), for conditional entropy and information. See [Gneiting and Raftery](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) for proper scoring rules.
