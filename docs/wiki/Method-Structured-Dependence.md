# M3-02 · Structured dependence with a Gaussian graph

[← Method cards](Feature-Space-Methods.md) · [P02 · Joint and conditional laws](P02-Joint-and-Conditional-Laws.md) · [Case studies and benchmarks](Feature-Space-Cases.md)

**Type and status** Estimator and benchmark · Phase 4 advanced draft. **Owner** P02, conditional dependence and graph interpretation. **Prerequisites** [P02](P02-Joint-and-Conditional-Laws.md), [C04](C04-Identification-and-Sensitivity.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** Joint observations on a common population, defined conditioning variables, enough independent units and a plausible structural model. **Applies to** Sparse conditional association among numeric features. **Reviewed** 2026-12-10.

A graph is useful when the decision concerns which features remain related after conditioning on the others. A correlation heatmap describes marginal associations, including those transmitted through other features. In a nonsingular multivariate Gaussian law, an off-diagonal zero in the population precision matrix $\Theta=\Sigma^{-1}$ is equivalent to conditional independence of that pair given the remaining variables. The associated partial correlation is $-\Theta_{ij}/\sqrt{\Theta_{ii}\Theta_{jj}}$. This graph describes conditional associations among measured variables, with no direction or automatic causal interpretation. [Friedman, Hastie and Tibshirani, graphical lasso](https://arxiv.org/abs/0708.3517)

## Fit a graph and decide what to use it for

1. **State the conditioning set and the decision.** Candidate uses include grouping features for ablation or choosing which conditional relationships to investigate. Include groups, time or other admissible context where their omission would pool unlike regimes. Adding or removing conditioning variables changes the target; an omitted common factor can create edges.
2. **Compare marginal, unpenalized and structured fits.** For a usable sample covariance, its inverse supplies an unpenalized partial-correlation baseline. Graphical lasso maximizes Gaussian log likelihood with an $L_1$ penalty on off-diagonal precision entries. A stronger penalty can remove weak true edges as well as spurious connections. Estimate scaling and means in training, tune the penalty on independent admissible data and declare the reporting rule for edges. Dense inverse-covariance fitting can be costly at large $p$.
3. **Separate predictive fit from graph recovery.** Held-out density score assesses the Gaussian model and penalty on a specified population. It does not certify edge significance or exact support. With real data, inspect stability of prespecified edges across admissible samples, scales and penalties, and account for any search. For repeated entities or temporal blocks, preserve the dependence design rather than bootstrapping independent rows. Use known truth only in simulations or a credible external benchmark.
4. **Escalate carefully outside the model.** Conditional prediction with held-out nuisance fits or a conditional independence test can address a different, broader question. The result depends on support and assumptions about the conditional laws or nuisance models. A failed linear screen is a reason to consider alternatives, not evidence of independence. [Shah and Peters on conditional independence limits](https://arxiv.org/abs/1804.07203)

## Benchmark: marginal links versus a known chain

Generate a 16-coordinate Gaussian series across **feature indices** with covariance $\Sigma_{ij}=0.65^{|i-j|}$. Observations are independent draws; this is not a time-series split. The population precision graph connects adjacent features only, giving 15 true edges. Fit on 160 rows and choose graphical lasso's penalty from $0.01,0.03,0.06,0.10,0.20$ by Gaussian loss on 256 separate tuning rows. Use the training mean for fitting and scoring. Compare on 256 additional test rows for density scoring. Screen all unordered pairs at a common absolute association threshold of 0.10. Pearson is a deliberately simple marginal baseline for the **conditional** graph task. Edge recovery is scored against the known simulation graph, not against held-out test outcomes.

| Method and 0.10 screen | True edges found | Extra edges | Missed true edges | F1 |
| --- | ---: | ---: | ---: | ---: |
| Thresholded Pearson | 15 | 65 | 0 | 0.316 |
| Unpenalized partial correlation | 15 | 25 | 0 | 0.545 |
| Graphical lasso partial correlation | 15 | 0 | 0 | 1.000 |

Tuning selected $\alpha=0.06$. The protected Gaussian negative log likelihood was 1.2077 nats per coordinate for the unpenalized covariance and 1.1822 for the graphical lasso estimate. The sparse method recovered this chain in one simulated fit and had lower density loss. That result does not guarantee stable recovery under another sample size, graph type, threshold or distribution.

## Failure case: a missing nonlinear relationship

Let $A$ be standard normal and $B=A^2-1+\varepsilon$ with independent mean-zero Gaussian noise of standard deviation 0.2. The population covariance vanishes because the centered relationship is even in $A$, yet the conditional mean of $B$ depends on $A$. A population Gaussian precision screen has no edge between the two variables. In the fixture with 320 training and 320 test rows, training Pearson correlation was -0.0798. Test mean squared error fell from 1.6767 for an intercept and linear term to 0.0384 when the prespecified squared term was added. The quadratic comparison demonstrates accessible dependence for the declared prediction task. It does not constitute a general conditional independence test.

**Decision.** Use the sparse graph as a structured, testable description when the Gaussian approximation and conditioning set are credible and the graph resolves a concrete next step. Do not remove a feature solely because an edge is absent. Test proposed groups or interactions against a protected task baseline through [D01](D01-Choose-a-Feature-Intervention.md) and [D02](D02-Validation-and-Comparative-Evidence.md), or collect more evidence if plausible nonlinear effects are not resolved.

## Reproduce

The [Phase 4 runner](../../analysis/wiki_phase4.py) generates both settings and checks the population edge pattern.

```powershell
uv run --locked python -m analysis.wiki_phase4
```
