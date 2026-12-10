# P02 · Joint and conditional laws

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Property guide · Phase 2 draft. **Owner** P02, feature dependence, information and reconstruction. **Prerequisites** [P01](P01-Marginal-Laws-Support-and-Constraints.md), [C04](C04-Identification-and-Sensitivity.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** Joint observations or a defensible observation model, support and conditioning variables. **Applies to** Feature families and interactions. **Reviewed** 2026-12-10.

For two variables $A$ and $B$, independence means their joint law factors into the product of the marginal laws. Conditional independence makes the same factorization given the specified context. Zero Pearson correlation describes one type of linear association when variances exist. In general it does not establish either form of independence. A dependence measure also cannot establish the causal mechanism that produced the law.

## Match the check to the question

| Question | Start with | Limit |
| --- | --- | --- |
| Are discrete combinations under- or overrepresented? | Joint counts and support, then stratum-specific counts. | A missing joint cell can reflect a deterministic constraint, sampling variability or selection. |
| Is association approximately linear or monotone? | Scatter or conditional plots, covariance or rank association on a stated subset. | Pooled associations can reflect groups. Misspecification or weak overlap can dominate conditional estimates. |
| Can one feature be reconstructed from others? | Test a proposed identity or compare out-of-sample reconstruction against a marginal baseline and declared distortion. | Reconstruction establishes redundancy relative to the other features and precision. It says little about operational backups or task value. |
| Could interactions matter when pairs look null? | Check targeted joint patterns and use known counterexamples. Calibrate any search over subsets. | Sparse joint support and many candidate subsets limit inference. See [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). |

Record the contributing sample for each pair. Pairwise-complete covariances estimated on different subsets need not form a positive semidefinite matrix. Before interpreting their eigenvectors, check common support and whether a common-row or explicitly modelled estimate targets the question. A numerical PSD repair changes what the entries represent. See [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md).

In the [parity case](Case-Parity-and-XOR.md), $A$ and $B$ are independent fair bits, and $C=A\oplus B$. Every pair is independent in the defined population. Only four of the eight triple states can occur. This proves that even exact pairwise independence can coexist with deterministic joint dependence. The separate supervised XOR case belongs to [L01](L01-Relevance-Sufficiency-and-Task-Risk.md).

The [structured dependence benchmark](Method-Structured-Dependence.md) compares Pearson and partial correlations with a sparse Gaussian precision estimate. It recovers a known conditional graph, then shows a nonlinear relationship that a Gaussian edge screen misses.

**Reference** [Distance covariance and dependence testing](https://arxiv.org/abs/0803.4101) gives one example of a generalization beyond linear correlation. Its estimation and testing conditions still matter.
