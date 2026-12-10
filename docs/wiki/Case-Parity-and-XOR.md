# Case · Parity in the feature space and XOR as a target

[← Case studies](Feature-Space-Cases.md) · [P02 · Joint and conditional laws](P02-Joint-and-Conditional-Laws.md) · [L01 · Task risk](L01-Relevance-Sufficiency-and-Task-Risk.md)

**Type and status** Known-truth case · reproduced. **Owner** P02 for joint support and L01 for target relevance. **Evidence** Exact finite law and held-out synthetic predictions. **Prerequisites** [Joint cell audit](Feature-Space-Methods.md#m3-01-joint-cell-and-parity-audit) and [D02](D02-Validation-and-Comparative-Evidence.md). **Applies to** Discrete dependence, interaction screening and basis design. **Reviewed** 2026-12-10.

## Unsupervised question: is the feature triple independent?

Let $A$ and $B$ be independent fair bits and define $C=A\oplus B$. The rows below are the **entire** support, each with probability $1/4$.

| $A$ | $B$ | $C$ |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The audit found counts $(1,1,1,1)$ for cells $00,01,10,11$ in **each** pair $AB$, $AC$ and $BC$. Each pair is exactly independent. Half the triple combinations are impossible, and $C$ is exactly reconstructible from $(A,B)$. These are facts about the defined law. In a real dataset, sparse cells or selective observation can also leave empty combinations.

## Supervised task: XOR

Define a new problem with inputs **only** $A,B$ and target $Y=A\oplus B$. Including a copy of the earlier variable $C$ as an input would reveal the target. Under the fair-bit law $I(Y;A)=I(Y;B)=0$ and $I(Y;B\mid A)=1$ bit. The best additive least-squares predictor is $1/2$ because the training design balances all four states. The lifted basis supplies $AB$, permitting the rule $A+B-2AB$.

The runner fits both prespecified learners on 64 balanced training cases. It scores 4,096 independent draws from the defined bit law using a separate fixed random seed. They occupy the same four possible states by design. This experiment compares accessibility within known support, with no claim about generalization to new feature combinations.

| Procedure | Test mean squared probability error |
| --- | ---: |
| Intercept plus $A,B$ | 0.2500 |
| Intercept plus $A,B,AB$ | 0 to floating-point precision |

**Decision.** Retain both bits and test a targeted product when the mechanism is plausible. A marginal relevance filter would discard them here. In real data, compare the addition against a protected additive baseline after screening, and verify coverage of relevant joint cells. If the improvement is confined to a searched, sparse group, collect more evidence or keep the simpler procedure.

## Reproduce

From the repository root, run the [case runner](../../analysis/wiki_phase2.py). It asserts the exact pair counts and both losses within numerical tolerance.

```powershell
uv run --locked --group eda python -m analysis.wiki_phase2
```
