# Feature space method cards

[← Feature space wiki](Feature-Space.md) · [Case studies](Feature-Space-Cases.md)

These Phase 2 cards specify what to estimate, when the computation is admissible, and when a result should change a decision. The thresholds below are case criteria or mathematical checks. Set new practical thresholds from the decision and its costs.

## M1-01. Exact history and coverage

**Type and status** Diagnostic · draft. **Owner** [C02](C02-Record-Integrity-and-Measurement.md) and [P05](P05-Temporal-Spatial-and-Grouped-Processes.md). **Evidence and regime** Verified keys, a declared clock, masks and ordered or grouped records. **Prerequisite** [C01](C01-Observation-Task-and-Information-Contracts.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Verify one source row per key. Left-join each prediction row to the same group and exact requested earlier timestamp. Preserve prediction rows and order. Count unmatched times and matched unusable values separately by eligible phase. A keyed hash join generally takes time proportional to the input sizes under ordinary hashing assumptions and requires memory for the lookup. Partition by known independent groups if needed and reconcile counts.
- **Baseline and threshold.** Use current-row features and a lag-availability-only control. Require zero invalid timestamp or cross-session matches and zero unexpected row expansion before any performance comparison. Fit state inside training windows.
- **Failure example.** A row shift across stock-day boundaries can fill the opening snapshot with the previous day's last WAP. A phase-wide backfill is also future leakage even if it greatly improves coverage. The [Optiver case](Case-Optiver-Auction-Lag.md) exercises this card.

## M3-01. Joint cell and parity audit

**Type and status** Diagnostic · draft. **Owner** [P02](P02-Joint-and-Conditional-Laws.md). **Evidence and regime** Typed joint observations and enough eligible cells, or a known finite support. **Prerequisites** [P01](P01-Marginal-Laws-Support-and-Constraints.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Tabulate all declared combinations, marking zero-count cells. Compare pair frequencies with products of marginals for a named law or assess sampling uncertainty for observed data. Then check the hypothesized higher-order relation directly. Table size is the product of level counts if all cells are materialized. Restrict real-data screening to plausible subsets and report sparse support.
- **Baseline and threshold.** In the exact fair-bit fixture, each pair cell has probability $1/4$ and the triple relation must hold without exception. In an empirical comparison, predeclare a material effect and calibrate any subset search before claiming dependence or practical equivalence.
- **Failure example.** All pair tables pass independence although half the triple states are impossible. A single empty cell in a small real dataset does not establish a structural zero. See [parity](Case-Parity-and-XOR.md).

## M4-01. Spectrum and task-aware projections

**Type and status** Diagnostic and estimator · draft. **Owner** [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md). **Evidence and regime** Numeric design, units, mask handling, fit scope and evaluation outcomes if the decision is predictive. **Prerequisite** [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Center and, if justified, scale on training data only. Use SVD to report singular values, retained energy, numerical rank with tolerance, and condition. Compare a targeted contrast, full learner and projected learner on the same protected examples. Dense SVD can be expensive at wide dimensions; document approximate residuals, relevant small-direction accuracy and fit scope.
- **Baseline and threshold.** In the synthetic case the full design and a known contrast are baselines. Require recovery of the expected singular-value ratio and RMSE to numerical tolerance. In an applied comparison, specify the maximum tolerable task degradation relative to savings. Retained variance alone cannot meet that threshold.
- **Failure example.** Top-component PCA retains 99.99% of variance in the [low-variance case](Case-Low-Variance-Signal.md) and loses all target signal. Checking only top components can also miss numerical error where a decision depends on the bottom directions.

## M6-01. Paired procedure or artifact comparison

**Type and status** Evaluation method · draft. **Owner** [D02](D02-Validation-and-Comparative-Evidence.md). **Evidence and regime** Matched predictions, a protected design, eligible outcomes and declared weighting. **Prerequisite** [D01](D01-Choose-a-Feature-Intervention.md) for a decision. **Reviewed** 2026-12-10.

- **Procedure and cost.** Compare baseline and candidate on identical cases, with a stated fallback for any unavailable feature. For a procedure comparison, refit each inside each outer window using its admissible training data. Compute paired losses and aggregate at the target weighting. Budget for one full fit per variant and window, plus inner selection if specified.
- **Baseline and threshold.** Hold information, tuning opportunity and cost comparable for the declared question. Compare the paired effect with the predeclared minimum worthwhile effect and downside constraints. If the design cannot resolve the effect, report it as development evidence or inconclusive.
- **Failure example.** Dropping the first snapshots for one pipeline and reporting the apparent MAE gain changes the denominator. Treating overlapping training windows as independent draws can also overstate confidence. See [Optiver](Case-Optiver-Auction-Lag.md).
