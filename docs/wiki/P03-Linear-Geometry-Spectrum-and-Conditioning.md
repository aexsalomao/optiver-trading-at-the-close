# P03 · Linear geometry, spectrum and conditioning

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Property guide · Phase 2 draft. **Owner** P03, linear geometry, rank, spectrum and sensitivity. **Prerequisites** [P01](P01-Marginal-Laws-Support-and-Constraints.md), [P02](P02-Joint-and-Conditional-Laws.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** The defined numeric design, preprocessing and, for generalization, independent comparison units. **Applies to** Linear structure and feature compression. **Reviewed** 2026-12-10.

For a declared centered numeric design $X$, write $X=U\Sigma V^\top$. Right singular vectors describe directions in the declared coordinates. Squared singular values divided by the chosen covariance normalizer describe the corresponding covariance spectrum. Centering, scaling, missing-value handling and weight conventions alter what that spectrum measures.

| Quantity | Interpretation |
| --- | --- |
| Exact rank | Number of nonzero singular directions in exact arithmetic. A centered design has rank at most $\min(n-1,p)$. |
| Numerical rank | Number of directions exceeding a stated precision or application tolerance in a stated scaling. |
| Condition number | For a full-column-rank design with Euclidean norms, largest over smallest singular value. On a rank-deficient design, state the null space separately and specify if a ratio concerns only the retained directions. |
| Variance retained | The fraction of squared singular values represented by the retained components under the chosen preprocessing. It measures reconstruction in that metric. |
| Stable rank | $\lVert X\rVert_F^2/\lVert X\rVert_2^2$ for nonzero $X$. It measures spectral concentration and can differ greatly from exact rank. |

Use direct SVD or a suitable QR method before attributing a large coefficient to collinearity or a solver problem. Forming normal equations for a full-column-rank design squares the Euclidean condition number. Check negative covariance eigenvalues against [P02's common-law and overlap checks](P02-Joint-and-Conditional-Laws.md) and numerical tolerance. In wide or dependent samples, unusually large sample directions can occur under noise; a null comparison needs the relevant design and preprocessing.

A diagnostic threshold on variance retained is a reconstruction criterion. For a predictive decision, compare a projected model, a full regularized model and plausible targeted contrasts using [D02](D02-Validation-and-Comparative-Evidence.md). The [low-variance signal case](Case-Low-Variance-Signal.md) retains over 99.99% of feature variance in the first component while losing the target, and shows how duplicate columns alter ridge's effective penalty. The [spectral method card](Feature-Space-Methods.md#m4-01-spectrum-and-task-aware-projections) gives checks for applying the diagnostic.

If conditioning or scoring depends on covariance estimation, the [shrinkage benchmark](Method-Covariance-Shrinkage.md) compares a sample matrix, a diagonal baseline and Ledoit–Wolf under both correlated and unequal-variance populations.

**Reference** Golub and Van Loan, [*Matrix Computations*](https://www.press.jhu.edu/books/title/10678/matrix-computations), for SVD, conditioning and numerical linear algebra.
