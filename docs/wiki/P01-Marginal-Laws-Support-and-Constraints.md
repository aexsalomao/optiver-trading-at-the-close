# P01 · Marginal laws, support and constraints

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Property guide · Phase 2 draft. **Owner** P01, single-variable laws and support. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C02](C02-Record-Integrity-and-Measurement.md) and [C03](C03-Sampling-Observation-and-Dependence-Units.md). **Evidence** Typed values, eligibility, weights, units and observation masks. **Applies to** Discrete, continuous, censored and constrained features. **Reviewed** 2026-12-10.

Start with the variable's possible values and the process that records them. The observed minimum and maximum describe a sample. They need not be the population bounds. The observed-value distribution can also describe a selected subpopulation.

- **Typed support.** For categories, report counts and eligible denominators; distinguish unknown or inapplicable levels. For quantities, record units, bounds, resolution, exact zeros and invalid values. Counts can need exposure offsets, and cyclic or compositional values have constraints that ordinary distances can obscure.
- **Empirical shape.** For a numeric feature, use quantiles or an empirical CDF alongside counts. For nonnegative weights with positive sum, the CDF at $z$ is the weighted fraction of observed values at or below $z$. State whose distribution the weights and observation rule represent. A plot of valid values and a coverage table answer different questions.
- **Tails and discontinuities.** Verify suspect records through [C02](C02-Record-Integrity-and-Measurement.md). Report the number of relevant tail events and independent groups before extrapolating. A valid extreme can carry signal or represent the decisions with the greatest cost.
- **Conditioning on context.** Compare distributions within meaningful phases, sites or regimes and record changes in the eligible denominator. If several groups share types but have different mixtures, a pooled distribution alone can mislead.

In the [parity case](Case-Parity-and-XOR.md), every individual feature is exactly balanced, and so is every pair. The marginals cannot show which joint states are absent. Continue to [P02](P02-Joint-and-Conditional-Laws.md) when the decision relies on combinations. In the [Optiver case](Case-Optiver-Auction-Lag.md), near and far price coverage changes at second 300. An overall coverage rate hides that boundary and would not justify filling the earlier snapshots.

**Reference** [NIST/SEMATECH e-Handbook, exploratory data analysis](https://www.nist.gov/publications/nistsematech-e-handbook-statistical-methods-chapter-1-exploratory-data-analysis), for descriptive displays and distribution checks.
