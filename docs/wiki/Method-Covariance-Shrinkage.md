# M4-03 · Covariance shrinkage

[← Method cards](Feature-Space-Methods.md) · [P03 · Spectrum and conditioning](P03-Linear-Geometry-Spectrum-and-Conditioning.md) · [Case studies and benchmarks](Feature-Space-Cases.md)

**Type and status** Estimator and benchmark · Phase 4 advanced draft. **Owner** P03, covariance and linear geometry. **Prerequisites** [P02](P02-Joint-and-Conditional-Laws.md), [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** A common population and observation rule for covariance entries, feature scale, effective sampling units and the intended matrix task. **Applies to** Wide or noisy numeric designs, covariance scoring and stabilized projections. **Reviewed** 2026-12-10.

Shrinkage is useful when the sample covariance estimates too many directions for the available data, or when a downstream calculation requires a stable positive-definite estimate. Its benefit depends on the target and error criterion. It adds assumptions about which parts of the covariance are safe to pull toward a simpler model.

## Select the target and comparison

For sample covariance $S$, a linear shrinkage estimator is $\widehat\Sigma=(1-\lambda)S+\lambda T$, with $0\le\lambda\le1$. In the Ledoit–Wolf estimator used here, $T=\mu I$ where $\mu=\operatorname{tr}(S)/p$ and the coefficient is estimated from the training sample. For PSD $S$, positive $\mu$ and $\lambda>0$, this gives a minimum eigenvalue of at least $\lambda\mu$. That is a mathematical conditioning guarantee, not a guarantee about accuracy for a particular population or loss. [Ledoit and Wolf, covariance shrinkage](https://www.econ.uzh.ch/dam/jcr%3Affffffff-961c-1dd9-ffff-ffffceb83f14/wellCond.pdf)

1. **Define the covariance scale.** Raw covariance answers a unit-dependent question. If correlation is the target, estimate scales on training and compare on the intended correlation or original-unit covariance scale. A diagonal target preserving individual sample variances gives different regularization from a scalar identity.
2. **Check the sample and observation process.** Record rank, masks and effective independent units. Pairwise-complete entries can refer to different distributions and produce an indefinite matrix. A stable inverse after repair does not establish the intended covariance. Use a coherent observation model or common eligible sample and document what it targets.
3. **Compare alternatives suited to the task.** Compare raw covariance for descriptive error, a diagonal estimate when exclusion of cross-covariances is plausible, and a shrinkage target supported by the design. Approximate or robust variants need checks for numerical error, outliers or non-independent rows. Use training-only centering, scaling and tuning, with protected comparison units.
4. **Test the downstream decision.** Choose a relevant measure, such as held-out Gaussian score, subspace stability around a cutoff, or paired predictive loss. For real data the population matrix is unobserved. Matrix error can only be scored against known truth or a justified reference. Gaussian density scoring can support a covariance comparison under its assumptions; feature utility requires separate task evidence.

A dense covariance estimate uses $O(p^2)$ storage. A direct Cholesky factorization for full Gaussian scoring uses $O(p^3)$ work, while a diagonal factorization only needs coordinate variances. Record those costs when selecting an estimate for a repeated pipeline.

## Benchmark and failure case

In each regime, run 32 independent trials with 24 training rows and 256 protected evaluation rows, each with 40 coordinates. The data are Gaussian and the population mean is known to be zero, so all procedures use the same zero mean. Replicates and held-out rows are generated independently from the law of their regime. In the correlated regime, covariance entry $(i,j)$ is $0.6^{|i-j|}$. In the diagonal regime, variances span 0.1 to 10 on a geometric grid and the coordinates are independent. All estimates within a trial see the same training rows. Report the mean relative Frobenius error $\lVert\widehat\Sigma-\Sigma\rVert_F/\lVert\Sigma\rVert_F$ and average Gaussian negative log likelihood per dimension on the protected rows, in natural-log units. Lower is better for both.

| Population | Estimate | Relative matrix error | Test NLL per coordinate |
| --- | --- | ---: | ---: |
| Correlated, equal variance | Sample covariance | 0.8953 | Unavailable (singular) |
| Correlated, equal variance | Sample diagonal | 0.7467 | 1.4421 |
| Correlated, equal variance | Ledoit–Wolf | 0.5734 | 1.3456 |
| Independent, unequal variance | Sample covariance | 0.8514 | Unavailable (singular) |
| Independent, unequal variance | Sample diagonal | 0.2925 | 1.4411 |
| Independent, unequal variance | Ledoit–Wolf | 0.5792 | 1.6958 |

The sample second-moment matrix had rank 24 in every trial. There is no nonsingular density for its full-dimensional Gaussian score, so the table leaves that loss unavailable. A pseudoinverse would change the scoring object. In the correlated regime, Ledoit–Wolf retained useful off-diagonal structure while regularizing the noisy spectrum. In the independent regime, the simpler sample diagonal kept the scale differences and won both comparisons. Strong pull toward a common variance was a poor match on those original units. The simulation reports means from these specific regimes without a claim of improvement in every replicate.

**Decision.** If stable scoring or inversion is the goal, rule out an unregularized singular estimate on that full space. Choose a regularized candidate only if it earns an advantage over a simpler credible structure under the declared score and computational budget. In the second regime, use the diagonal baseline. If low-variance predictive directions matter, run a separate downstream check, as in the [low-variance case](Case-Low-Variance-Signal.md). Abstain from a covariance conclusion when available units or missing-data evidence cannot support the comparison.

## Reproduce

The [Phase 4 runner](../../analysis/wiki_phase4.py) uses synthetic data and the locked repository environment.

```powershell
uv run --locked python -m analysis.wiki_phase4
```
