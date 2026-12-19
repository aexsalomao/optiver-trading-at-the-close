# 26–30 · How many fields and how many dimensions?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

**A budget of 101 is an existing benchmark, with no universal optimality claim.** These paths measure finite-sample learnability at a fixed training budget. The origin-specific actual memberships are in [subsets.csv](assets/selection/subsets.csv).

![MAE at fourteen field counts under four selectors and five random draws](assets/selection/budget.png)

[Interactive figure](assets/selection/budget.html)

## 26 · Cardinality sweep

Compare the same 14 budgets from 13 to 1,384, retaining stock and clock and permitting previous predictions and aliases. The 1,252 point on these curves is a count, distinct from the independent 1,252 panel.

| Fields | Tree | SHAP | MI | Stability | Mean random |
|---:|---:|---:|---:|---:|---:|
| 13 | 6.142904 | 6.141884 | 6.246184 | 6.141566 | 6.205218 |
| 35 | 6.139855 | 6.139980 | 6.145667 | 6.140323 | 6.184641 |
| 101 | 6.138836 | 6.138084 | 6.141301 | 6.138766 | 6.153485 |
| 200 | 6.138333 | 6.137814 | 6.140925 | 6.137735 | 6.148307 |
| 300 | 6.138145 | 6.138143 | 6.139117 | 6.137074 | 6.142747 |
| 750 | 6.137617 | 6.137617 | 6.137202 | 6.138276 | 6.138379 |
| 1,384 | 6.138514 | 6.138514 | 6.138514 | 6.138514 | 6.138514 |

The lowest displayed point came from stability at 300, only 0.001440 bp ahead of all fields. Many tree attributions are zero past the first few hundred ranks. Later points partly measure the manifest tie order. A strong 13-field selection can import the cost of running an entire previous model. Do not equate field count with inference cost.

## 27 · Random fields and hand-built controls

The random paths use five fixed permutations and nested prefixes. Their ribbon is a range over draws. It is not a confidence interval. Restricting the pool to independent representatives, the five 101-field draws averaged **6.182244** versus **6.176041** for the hand-built 101 and **6.166458** for the stability rule.

In the full S8 model the three independent numerical draws scored **6.131514**, **6.131100** and **6.132794**. Locking the first 13 fields and randomly adding 88 gave 6.133382. All four lost all four windows against the original 101 at **6.111752**. The smaller prefix of 35 scored 6.125515. The original 101 appear useful for what they encode, beyond their count.

## 28 · History available to the final regression

| Final regression history | Raw 13 | Original 101 | Independent | Full |
|---|---:|---:|---:|---:|
| 30 days | 6.215439 | 6.177478 | 6.171685 | 6.153527 |
| 60 days | 6.215040 | 6.176361 | 6.161963 | 6.143277 |
| 120 days | 6.215016 | 6.176041 | 6.157657 | 6.138514 |

The final fit on all 120 days helped the largest panels most. Encodings, basis construction and candidate definitions retain the full training history throughout. This ablation isolates the readout's use of older examples. It cannot answer how a true 30-day cold start performs.

## 29 · Regularization versus pruning

| Ridge penalty | Original 101 | Full | Exact representatives | Independent |
|---:|---:|---:|---:|---:|
| 0.05 | 6.171427 | 6.149649 | 6.149028 | 6.165690 |
| 0.5 | 6.176041 | 6.138514 | 6.138479 | 6.157657 |
| 5 | 6.197785 | 6.143409 | 6.145636 | 6.166448 |

The smaller hand-built set favored the light penalty. The full panel favored the middle one. At the strongest penalty, removing duplicate predictors cost **0.002227**. Give the compact baseline a fair penalty search inside the historical window before attributing a difference to field count.

## 30 · Projection versus selection

![Numeric cumulative variance and forward MAE of unsupervised and supervised projections](assets/selection/spectrum.png)

[Interactive figure](assets/selection/spectrum.html)

- **Numeric PCA** uses the 1,032 standardized, zero-filled continuous inputs, including prior outputs, with ridge 0.5 and the same sampled history. At 16, 32, 101, 250 and 1,032 dimensions, scores were 6.149175, 6.133272, 6.129572, 6.126502 and **6.124741**. The final point is equivalent to the full numeric ridge in rotated coordinates.
- **Response PCA** uses all 1,384 cross-fitted lookup columns. With the same penalty, 16, 32, 101 and 250 components scored 6.158712, 6.147045, 6.139985 and 6.139782. The full basis scored 6.138514.
- **Supervised subspace** takes $G=Z^\top Z/n$, $h=Z^\top y_{\rm clipped}/n$ and solves ridge in the orthogonalized span of $h,Gh,\ldots,G^{k-1}h$. For 1, 4, 8, 16 and 32 steps it scored 6.171338, 6.140893, 6.139764, 6.138512 and 6.138514. This Krylov approximation recovers the full solution rapidly.

The last experiment compresses a linear solve. All original feature generators remain necessary. The numeric result suggests retaining continuous resolution before investing in more complex compression. Its input and missingness conventions differ from the binned reader, so the 0.013773 bp gap does not isolate PCA as the cause.

[All 126 selector and budget combinations](assets/selection/summary.csv) · [Eigenvalues](assets/selection/spectrum.csv) · [Forward windows](assets/selection/windows.csv)

---

[Next · Stability](Feature-Selection-Stability.md) · [All 50 studies](Feature-Selection.md)
