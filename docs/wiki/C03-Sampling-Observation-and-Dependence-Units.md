# C03 · Sampling, observation and dependence units

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Property and diagnostic guide · Phase 2 draft. **Owner** C03, observable sampling, coverage and masks. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md) and [C02](C02-Record-Integrity-and-Measurement.md). **Evidence** Eligibility, inclusion, outcome observation, exposure and group structure. **Applies to** Sampled, logged, grouped and longitudinal records. **Reviewed** 2026-12-10.

Describe who could appear, who did appear and which values are observable for those cases. A table of rows and nulls is rarely sufficient on its own. The target population can include cases or outcomes that do not appear in the file.

| Unit or denominator | Question to answer |
| --- | --- |
| Eligible case | Who belongs in the denominator under the task contract? Is the denominator known? |
| Recorded row | What event, visit, stock-second or derived window does the row represent? |
| Observed field or outcome | Does the value exist for this row, and could it be used at the intended cutoff? |
| Metric weighting unit | Is the target a typical row, entity, day or deployment mixture? |
| Dependence and protection unit | Which observations share a source, shock, entity or history? Which groups or blocks must stay together in evaluation? |

A row-weighted mean gives larger groups more influence. An equal-group mean describes a typical group in the chosen group distribution. Both can be estimated from the same data and answer different questions. Keep those weights explicit in coverage, inference and evaluation. Sampling weights and loss weights also serve different purposes.

Record separately an absent case, an observed case with no eligible history, an observed source row whose measurement is missing, and an eligible case with an unobserved outcome. A complete-case analysis describes the selected cases it retains. [C04](C04-Identification-and-Sensitivity.md) gives the conditions for extending that result to unobserved cases. [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) covers precision when the number of independent groups is small.

In the [Optiver case](Case-Optiver-Auction-Lag.md), a stock-day can produce many snapshots, stocks share a timestamp, and adjacent labels use overlapping price intervals. Keep the evaluation windows in whole days and compare paired losses on a common denominator. Counting every scored snapshot as independent would materially overstate replication.

**Reference** Särndal, Swensson and Wretman, [*Model Assisted Survey Sampling*](https://link.springer.com/book/9780387406206), for population, inclusion and weighting.
