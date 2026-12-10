# P05 · Temporal, spatial and grouped processes

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Property and diagnostic guide · Phase 2 draft with an auction-panel focus. **Owner** P05, dependence across indexed observations. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [C03](C03-Sampling-Observation-and-Dependence-Units.md), [C04](C04-Identification-and-Sensitivity.md), [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md) and [P02](P02-Joint-and-Conditional-Laws.md). **Evidence** Ordered or related keys, clocks, group membership and coverage. **Applies to** Temporal, spatial, grouped and source-derived observations. **Reviewed** 2026-12-10.

The time or grouping of a row can be part of the scientific object. A row permutation leaves marginal statistics fixed while changing serial dependence. Pooling known and new groups can change the population being evaluated.

1. **Define order and boundaries.** Record event and availability time, grouping, clock resets, gaps and repetition. A row-number shift is an elapsed-time lag only for a complete, correctly sorted schedule within the group. Check explicit timestamp matching for irregular or duplicated keys.
2. **Separate dependent mechanisms.** For panels, compare changes within each unit with differences between units. Assess the possibility of shared timestamp or day shocks before interpreting pooled association. For spatial or source-derived data, define neighborhoods or parent units in terms of the deployment scenario.
3. **Match lead–lag claims to clocks.** Trend, seasonality and common shocks can create lead–lag patterns. A dependent lag diagnostic is descriptive unless inference preserves the design; an input lag also needs proof of availability. A forward-looking label window exposes the outcome horizon. It does not make endpoint measurements or labels available to the predictor.
4. **Choose evaluation accordingly.** Keep complete dependent groups together where required by the deployment comparison. Compare forward times for known units or hold out whole units or spatial regions when evaluating transfer. Check overlap, label maturity and whether uncertainty depends on more than one group axis.

The [Optiver case](Case-Optiver-Auction-Lag.md) joins WAP on the same stock and day at exactly $t-30$ seconds. This intentionally leaves no source timestamp at seconds 0, 10 and 20. A feature can pass this archive timing check yet still need [serving replay](C01-Observation-Task-and-Information-Contracts.md#replay-a-historical-prediction) to establish real feed availability. See the [lag method card](Feature-Space-Methods.md#m1-01-exact-history-and-coverage) before building rolling or lagged features.

**Reference** Hyndman and Athanasopoulos, [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/), for temporal diagnostics and forecast evaluation.
