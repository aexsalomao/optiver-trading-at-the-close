# Case · Low-variance signal and exact duplicates

[← Case studies](Feature-Space-Cases.md) · [P03 · Spectrum](P03-Linear-Geometry-Spectrum-and-Conditioning.md) · [L02 · Inductive bias](L02-Inductive-Bias-Sample-Efficiency-and-Optimization.md)

**Type and status** Known-truth case · reproduced. **Owner** P03 for spectrum and L02 for regularization. **Evidence** Exact population calculations and held-out synthetic prediction. **Prerequisites** [Spectrum method card](Feature-Space-Methods.md#m4-01-spectrum-and-task-aware-projections) and [L01](L01-Relevance-Sufficiency-and-Task-Risk.md). **Applies to** Projection, scaling, collinearity and feature removal. **Reviewed** 2026-12-10.

## The large direction contains no target signal

Let $U$ and $V$ be independent fair signs and let $\varepsilon=0.01$. Embed them in two measurements $X_1=U+\varepsilon V$ and $X_2=U-\varepsilon V$ with target $Y=V$. Both marginals have variance $1+\varepsilon^2$. The covariance eigenvalues along the normalized sum and difference directions are $2$ and $2\varepsilon^2$. The unscaled design has full rank and condition number $1/\varepsilon=100$ for the balanced training fixture. The first component is proportional to $U$ and retains 99.990001% of the variance, while $(X_1-X_2)/(2\varepsilon)=V$ exactly.

The runner fits on 128 balanced training cases and scores 4,096 independent draws. SVD uses the training design, which has exact zero mean by construction. The full ridge comparison minimizes mean squared training error plus $0.001\lVert w\rVert_2^2$, with an unpenalized intercept. Its weak-direction response shrinks by $2\varepsilon^2/(2\varepsilon^2+0.001)=1/6$. That penalty is fixed to expose the mechanism; another training-selected penalty can change the result.

| Procedure | Test RMSE |
| --- | ---: |
| Top principal component plus ordinary least squares | 1.0000 |
| Both original features plus fixed ridge | 0.8333 |
| Known scaled difference plus ordinary least squares | 0 to floating-point precision |

## Exact duplicates change ridge

For a separate unit-variance predictor $U$ and target $U$, compare ridge at penalty $0.1$ with one column versus two identical copies. The minimum squared penalty for total slope $b$ across the copies is $b^2/2$, attained by splitting the slope equally. The runner recovers total slopes of **0.9091** for one column and **0.9524** for two. This is a change of parameterization and regularization with the same available input information. Removing a duplicate and keeping the original penalty need not be a fair test of its predictive value.

## Decision and failure mode

Do not use the cumulative-variance threshold to choose predictive features by itself. Consider a targeted contrast if the sign, scale and measurement process justify it. If both observed measurements have independent additive errors of variance $\sigma^2$, the scaled contrast adds error variance $\sigma^2/(2\varepsilon^2)$. The otherwise successful contrast can amplify instrument noise, rounding or changes in calibration. If the contrast is imprecise at the decision scale, prefer a robust baseline or obtain better measurements. To decide in an applied setting, tune inside training and compare protection of small directions, predictive loss and cost on independent units.

## Reproduce

From the repository root, the [case runner](../../analysis/wiki_phase2.py) verifies the exact expected RMSE values and duplicate ridge slopes within numerical tolerance.

```powershell
uv run --locked --group eda python -m analysis.wiki_phase2
```
