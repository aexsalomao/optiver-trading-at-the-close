# 11–15 · Can a field be replaced?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

**Distinguish value equivalence, dependence and substitutability after refitting.** A feature can be predictable from its neighbors yet supply a convenient coordinate for a shallow tree or a linear model. Here we deliberately use the same reader for the pruning paths.

## 11 · Correlation pruning

Compute the absolute normalized inner product on the sampled training matrix after zero filling, standardization and clipping. For nominal fields use log level frequency, a lossy screen in which different states can tie. Retain stock and clock. Visit training representatives in decreasing tree importance and reject a field when its similarity to any retained field reaches the cutoff.

| Full universe, including model outputs | Fields by window, range | Forward MAE |
|---|---:|---:|
| All | 1,384 | 6.138514 |
| Exact representatives | 1,123–1,128 | 6.138479 |
| 0.995 | 982–986 | **6.138223** |
| 0.95 | 765–771 | 6.139091 |
| 0.80 | 518–533 | 6.143846 |

![Per-window gains after structural filters against the unpruned reader](assets/selection/pruning.png)

[Interactive figure](assets/selection/pruning.html)

A very high cutoff is worth considering for storage. At 0.80 the loss rose by 0.005332 bp relative to keeping everything. A small improvement in the last window would have hidden the harm in each of the first three. The best cutoff here is descriptive. Recheck on the intended learner before hard-coding it.

## 12 · Redundancy groups

Between 863 and 867 fields per origin had a neighbor at similarity ≥0.95. Start a group at the first unassigned field in manifest order and include its still-unassigned neighbors. This star rule avoids making correlations transitive. It can depend on which field arrives first. Choose the highest tree score per group, plus the two mandatory fields. The result used **768–773** fields and scored **6.139366**.

Group-level attribution can be more useful than a rank within a family of equivalent transforms. Keep the group ID and a fallback in the [rank table](assets/selection/ranks.csv). IDs identify a particular history. Rebuild the mapping before interpreting a change in cluster membership.

## 13 · Nonlinear reconstruction

We checked four recipes on the original wide values in the forward windows. A discrepancy counts when the two finite values differ by more than $10^{-6}$.

| Reconstruction | Comparisons | Discrepancies |
|---|---:|---:|
| Absolute signed auction share → unsigned share | 1,319,890 | 0 |
| Signed imbalance → signed log notional | 1,319,890 | 13 |
| Log of one plus nonnegative spread → log spread | 1,319,890 | 0 |
| Bid minus ask size divided by their sum → book pressure | 1,319,944 | 0 |

No missingness disagreements appeared. Signed log mismatches require tolerance review before treating the formulas as exact substitutes. The data justify deriving pressure once and sharing it. They do not justify withholding the ratio from a learner that struggles with division.

## 14 · Linear dimension and a numerical basis

Standardize the 1,032 numeric fields in training and normalize covariance eigenvalues to shares $p_j$. Effective rank $\exp(-\sum_j p_j\log p_j)$ ranged from **93.0 to 94.0**. Capturing 95% of variance required **206–210** principal components. On a reproducible 4,096-row sample, column-pivoted QR retained **769–776** diagonal magnitudes larger than 0.001 times the largest.

These quantities answer different questions. A threshold on QR residual length detects near-linear dependence on the sampled scale. The spectral entropy describes concentration. Neither determines a predictive budget. See the [projection ablations](Feature-Selection-Dimensionality.md) before dropping low-variance directions.

## 15 · Relevance with a redundancy penalty

Following the question raised by [Peng, Long and Ding](https://pubmed.ncbi.nlm.nih.gov/16119262/), compare raw mutual information with two greedy rules on the independent 101-field task.

- **Discrete mRMR** shortlists 250 training representatives by MI and subtracts mean pairwise state MI against chosen fields using 8,192 historical rows. It scored **6.176563**. Raw MI scored 6.174534.
- **Correlation proxy** uses the percentile of MI minus twice the mean squared similarity to the selected set. It builds a 250-step order on the full matrix before filtering to eligible fields. It scored **6.173163**. The S8 test labeled `mrmr` uses this proxy.

Different eligibility during ordering and finite-sample estimation confound the comparison. Neither method showed a compelling reason to replace the original S8 panel. Use an explicit computational budget and compare a penalty-free ordering before adding a redundancy term.

[Reconstruction checks](assets/selection/identities.csv) · [Spectrum and QR pivots](assets/selection/spectrum.csv) · [Subsets](assets/selection/subsets.csv) · [Forward results](assets/selection/windows.csv)

---

[Next · Model Based](Feature-Selection-Model-Based.md) · [All 50 studies](Feature-Selection.md)
