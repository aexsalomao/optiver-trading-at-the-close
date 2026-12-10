# L02 · Inductive bias, sample efficiency and optimization

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Concept and diagnostic guide · Phase 2 draft. **Owner** L02, accessibility of structure to a learner. **Prerequisites** [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) and [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md). **Evidence** Learner, feature map, fitting budget and comparative predictions. **Applies to** Model and representation comparisons. **Reviewed** 2026-12-10.

A representation can preserve all available information while changing the functions a learner can express, the shrinkage applied to those functions and the effort required to fit them. Diagnose which mechanism could explain a change before attributing it to “better features.”

- **Approximation.** Ask whether the class contains a reasonable rule. An additive score on two bits cannot express XOR; the linear model with their product can. Compare deliberately restricted and lifted baselines.
- **Estimation.** A feature map changes how coefficients, interactions and penalties use finite data. Compare learning curves or independent groups under the same evidence contract. Better fit on training data can come from access to noise.
- **Optimization.** Compare solved objectives or residuals as well as runtime and test loss. A rescaling can change convergence. If a penalty is applied in the new coordinates, a converged fit can also change because the objective changed.

For isotropic ridge, an aggregate coefficient $b$ on two identical columns can be split equally, with minimum squared penalty $b^2/2$ rather than $b^2$. Thus an exact duplicate can change the fitted response even though the information set and unpenalized linear span are the same. The [low-variance case](Case-Low-Variance-Signal.md#exact-duplicates-change-ridge) checks this numerically. Decide if changing the effective penalty is part of the hypothesis. If the goal is a fair refit comparison, give both feature sets a comparable training-only tuning opportunity.

The [XOR fixture](Case-Parity-and-XOR.md) holds raw information fixed and changes the basis. The [low-variance fixture](Case-Low-Variance-Signal.md) also checks what happens when a projection actually removes information. The two experiments address different mechanisms.

**Reference** Hastie, Tibshirani and Friedman, [*The Elements of Statistical Learning*](https://link.springer.com/book/10.1007/978-0-387-84858-7), for basis expansion and regularization.
