# C02 · Record integrity and measurement

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Diagnostic guide · Phase 2 draft. **Owner** C02, recording and measurement integrity. **Prerequisite** [C01](C01-Observation-Task-and-Information-Contracts.md). **Evidence** Keys, source history, units, instrument or reconciliation records. **Applies to** Raw and derived records. **Reviewed** 2026-12-10.

Inspect record integrity before treating an unusual observation as a property of the quantity it measures. A duplicate join, stale reading and correctly measured extreme can all produce the same alarming summary. They call for different actions.

## Reconcile the records

1. Declare the grain and expected join cardinality. Verify uniqueness and key coverage on each side before joining. Afterward, reconcile eligible rows, unmatched keys and expansion. Equal row counts alone can hide incorrect matches.
2. Check schema and units against the relevant source version. Record changes in resolution, detection limit, instrument or batch. Distinguish a valid zero, a missing source row, a source value that is unavailable, and an invalid numerical value.
3. Trace discrepant cases back to raw records at their admissible versions. If duplicate keys disagree, an arbitrary first or last row is only valid with a documented ordering rule. A repeated reading on the same unit can be legitimate when the grain includes the replicate.
4. Document the source of a repair. If observations are valid and the downstream concern is influence on the learner, leave raw values intact and test a modelling alternative through [D01](D01-Choose-a-Feature-Intervention.md).

## Check whether the measurement is fit for purpose

For paired readings of the same item on the same scale, inspect their differences over magnitude, time and operating regime. High correlation can coexist with a constant offset or proportional bias. Estimate agreement at the resolution the decision needs, and distinguish within-instrument repeatability from agreement across sources. If measurement errors are correlated or labels are selective, repairing discrepancies can require a replicate or validation design rather than a numerical transform. [C04](C04-Identification-and-Sensitivity.md) explains that evidence boundary.

The [wafer case](Case-Small-Measured-Sample.md) shows how almost perfectly correlated probe readings can still disagree at a stated tolerance. The [Optiver case](Case-Optiver-Auction-Lag.md) checks the stock, day and auction-second key and separates a missing lag **timestamp** from a present timestamp with missing WAP. The [low-variance case](Case-Low-Variance-Signal.md) shows how small errors in two measurements can dominate their difference even when each reading looks precise.

**References** [JCGM guides in metrology](https://www.bipm.org/en/web/guest/publications/guides) for uncertainty, and [Bland and Altman on agreement](https://pubmed.ncbi.nlm.nih.gov/2868172/) for comparing paired measurements.
