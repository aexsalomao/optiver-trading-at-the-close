# Feature space method cards

[← Feature space wiki](Feature-Space.md) · [Case studies](Feature-Space-Cases.md)

These cards specify what to estimate, when the computation is admissible, and when a result should change a decision. The thresholds below are case criteria or mathematical checks. Set new practical thresholds from the decision and its costs.

## Phase 4 advanced methods

| Card | Use when | Start with / failure case |
| --- | --- | --- |
| [M4-03 · Covariance shrinkage](Method-Covariance-Shrinkage.md) | A usable covariance matters for scoring, inversion or projections in a wide or noisy design. | Compare with sample and diagonal estimates. Shrinking to a common variance can lose useful scale differences. |
| [M3-02 · Structured dependence](Method-Structured-Dependence.md) | The decision concerns conditional associations and a sparse Gaussian model is defensible. | Compare marginal and unpenalized partial associations. A zero linear edge can miss a nonlinear relationship. |
| [M4-04 · Calibrated geometry](Method-Calibrated-Geometry.md) | A geometry claim changes a neighborhood or representation decision. | Compare a global summary and a matched scale-search reference. Anisotropic independent noise can look one-dimensional. |

Keep each advanced method entry tied to an estimand, a baseline and a failure regime. When changing the computation, rerun its fixed-seed benchmark, check the reported values and declared search, and verify the links to the owning property and relevant decision. A successful simulation justifies the documented diagnostic under its design. A real-data decision needs separate evidence.

## M1-01. Exact history and coverage

**Type and status** Diagnostic · draft. **Owner** [C02](C02-Record-Integrity-and-Measurement.md) and [P05](P05-Temporal-Spatial-and-Grouped-Processes.md). **Evidence and regime** Verified keys, a declared clock, masks and ordered or grouped records. **Prerequisite** [C01](C01-Observation-Task-and-Information-Contracts.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Verify one source row per key. Left-join each prediction row to the same group and exact requested earlier timestamp. Preserve prediction rows and order. Count unmatched times and matched unusable values separately by eligible phase. A keyed hash join generally takes time proportional to the input sizes under ordinary hashing assumptions and requires memory for the lookup. Partition by known independent groups if needed and reconcile counts.
- **Baseline and threshold.** Use current-row features and a lag-availability-only control. Require zero invalid timestamp or cross-session matches and zero unexpected row expansion before any performance comparison. Fit state inside training windows.
- **Failure example.** A row shift across stock-day boundaries can fill the opening snapshot with the previous day's last WAP. A phase-wide backfill is also future leakage even if it greatly improves coverage. The [Optiver case](Case-Optiver-Auction-Lag.md) exercises this card.

## M1-02. Paired measurement substitution

**Type and status** Diagnostic · draft. **Owner** [C02](C02-Record-Integrity-and-Measurement.md). **Evidence and regime** Paired measurement units, scale and protocol, declared tolerance and an independent condition where applicable. **Prerequisite** [C03](C03-Sampling-Observation-and-Dependence-Units.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Pair observations at the level where the feature is consumed. Summarize signed and absolute differences by unit and context. Separate variation within a unit from new units or instrument runs. Fit any offset using calibration data only. Aggregation and comparison are cheap; representative repeat measurements usually determine the cost.
- **Baseline and threshold.** Compare raw substitution with a documented correction and the incumbent reference. Check against a tolerance justified for the decision. The [wafer case](Case-Small-Measured-Sample.md) uses an illustrative ±0.05 Ω·cm on wafer means and compares a later run with and without excluding its test wafer during calibration.
- **Failure example.** A very high correlation can coexist with a nearly constant offset that violates tolerance. Reused wafers and operators can also hide variation a production substitution needs to tolerate.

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

## M4-02. Parent-grouped neighborhood and probe

**Type and status** Diagnostic and evaluation method · draft. **Owner** [P04](P04-Metric-Latent-and-Multiscale-Structure.md). **Evidence and regime** Parent IDs, admissible preprocessing, a metric and sufficiently many held-out sources. **Prerequisite** [D02](D02-Validation-and-Comparative-Evidence.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Split at the parent ID or higher unit required for deployment. Keep derived views together and fit preprocessing and embeddings on admissible training inputs. Record parent overlap and inspect neighbor provenance. Compare a simple raw-feature probe on the same evaluation rows. For large collections, check search approximations against an exact baseline on a representative subset.
- **Baseline and threshold.** Require zero parent overlap for a new-parent claim. Set a tolerable accuracy or decision-loss margin before adopting compression, with uncertainty analyzed at the parent level. The [digits case](Case-Source-Grouped-Representation.md) uses a raw Euclidean 1-NN baseline and a training-only PCA map. Its row split is a negative control for the new-parent claim.
- **Failure example.** Two almost identical views of a source can make a probe look like it learned transferable class structure. Split by writer or device if the real claim requires new writers or devices. Parent image isolation cannot establish that higher-level transfer.

## M6-01. Paired procedure or artifact comparison

**Type and status** Evaluation method · draft. **Owner** [D02](D02-Validation-and-Comparative-Evidence.md). **Evidence and regime** Matched predictions, a protected design, eligible outcomes and declared weighting. **Prerequisite** [D01](D01-Choose-a-Feature-Intervention.md) for a decision. **Reviewed** 2026-12-10.

- **Procedure and cost.** Compare baseline and candidate on identical cases, with a stated fallback for any unavailable feature. For a procedure comparison, refit each inside each outer window using its admissible training data. Compute paired losses and aggregate at the target weighting. Budget for one full fit per variant and window, plus inner selection if specified.
- **Baseline and threshold.** Hold information, tuning opportunity and cost comparable for the declared question. Compare the paired effect with the predeclared minimum worthwhile effect and downside constraints. If the design cannot resolve the effect, report it as development evidence or inconclusive.
- **Failure example.** Dropping the first snapshots for one pipeline and reporting the apparent MAE gain changes the denominator. Treating overlapping training windows as independent draws can also overstate confidence. See [Optiver](Case-Optiver-Auction-Lag.md).

## M6-02. Mature-cohort loss and escalation

**Type and status** Monitoring diagnostic · draft. **Owner** [D03](D03-Deployment-Evidence-and-Reassessment.md). **Evidence and regime** Prediction time, outcome horizon, observed labels and release times, frozen policy and target loss. **Prerequisite** [P06](P06-Environments-Overlap-and-Shift.md). **Reviewed** 2026-12-10.

- **Procedure and cost.** Group by prediction cohort. At a declared age, report eligible, labelled, pending and event counts by decision or score group. Compare the same maturity and outcome contract across cohorts. Bound the contribution of unresolved outcomes or declare why a point estimate is identified. Aggregation is cheap; label audits or waiting for maturity determine resolution time.
- **Baseline and threshold.** Name the incumbent and a simple feasible policy, a maturity or coverage gate, minimum event counts, practical loss margin, and who investigates. The [rare-event case](Case-Rare-Events-and-Delayed-Labels.md) specifies its own complete-cohort gate and recall trigger. Repeated alerts need a confirmation or false-alert plan.
- **Failure example.** Pending negatives and positives may arrive at different rates. Filling all pending cases with zero or comparing a recent incomplete cohort to a fully labelled reference can trigger an invalid intervention.
