# Feature space case studies

[← Feature space wiki](Feature-Space.md) · [Method cards](Feature-Space-Methods.md) · [Glossary](Feature-Space-Glossary.md)

These cases test routes from a scientific question to a feature decision. Each case states the observation and evaluation contract, compares a simple alternative and documents a failure mode.

| Case | What it shows | Evidence and decision |
| --- | --- | --- |
| [Parity and XOR](Case-Parity-and-XOR.md) | Pairwise independence can hide deterministic joint structure. The same two raw bits can be useless separately and perfectly predictive jointly. | Exact table and held-out synthetic comparison. A targeted interaction recovers the known rule. |
| [Low-variance signal and duplicates](Case-Low-Variance-Signal.md) | A direction that explains almost no variance can contain all the signal. Identical features can change effective regularization. | Exact geometry and held-out synthetic comparison. Top-component PCA fails; the known contrast succeeds in the noiseless fixture. |
| [Optiver auction lag](Case-Optiver-Auction-Lag.md) | Archive timing and coverage support an exact within-day history; availability alone gives no evidence of predictive gain. | Archive audit and three paired forward development windows. Keep the current-row baseline for this recipe. |
| [Small measured sample](Case-Small-Measured-Sample.md) | Correlated instruments can disagree at the decision tolerance. | Public NIST study, later-run wafer agreement and an offset sensitivity check. Reject the uncorrected substitution in this fixture. |
| [Source-grouped representation](Case-Source-Grouped-Representation.md) | A high validation score can reflect reuse of alternate views of the same image. | Compare pixel-space and PCA neighbors under row and parent splits. Use the parent split for the new-image claim. |
| [Rare events and delayed labels](Case-Rare-Events-and-Delayed-Labels.md) | Unchanged score and alert distributions can hide a deterioration in mature outcomes. | Simulated prediction cohorts with maturity, completion bounds and a fixed-policy cost comparison. Audit pending labels before a risk decision. |

## How the evaluation changes by regime

| Regime | Unit to protect or compare | What the case leaves untested |
| --- | --- | --- |
| Small measured sample | Compare wafer means across runs. When assessing transfer, also exclude the tested wafer from calibration. Do not treat repeated readings as new wafers. | Single-reading substitution, comparison to physical truth, arbitrary operators or instruments, future production runs. |
| Derived representations | Keep all views of the same original on one side. Fit representation state on training sources only. | Transfer to new writers, imaging devices or perturbations unlike the constructed views. |
| Rare events and label delay | Hold the alert policy fixed and compare cohorts at a declared prediction age. Keep eligible cases and positive-event counts visible, and separate pending outcomes. | Precision for a live decision, policy effects on who receives an action, or outcomes that stay selectively unobserved. |

Both the [Phase 2 runner](../../analysis/wiki_phase2.py) and [Phase 3 runner](../../analysis/wiki_phase3.py) use the repository's locked environment. The Optiver and measurement cases read local files from their documented sources. The digits dataset is bundled with scikit-learn, and the known-truth experiments require no additional data.

## Phase 4 method benchmarks

| Benchmark | Baseline comparison | Observed boundary |
| --- | --- | --- |
| [Covariance shrinkage](Method-Covariance-Shrinkage.md#benchmark-and-failure-case) | Sample and diagonal covariance versus Ledoit–Wolf on the same independent draws. | Shrinkage helps the correlated regime; an identity target loses to the diagonal baseline when scale differences matter. |
| [Structured dependence](Method-Structured-Dependence.md#benchmark-marginal-links-versus-a-known-chain) | Thresholded Pearson and unpenalized partial correlations versus a tuned graphical lasso. | Sparse estimation recovered the simulated Gaussian chain. A zero linear edge missed a quadratic relationship outside the model. |
| [Calibrated geometry](Method-Calibrated-Geometry.md#benchmark-a-noisy-ring-and-an-independent-anisotropic-cloud) | Global variance and local curves compared with a matched-marginal scale-search null. | A noisy ring has an intermediate-scale signal. Unequal coordinate scales alone explain the apparently linear independent cloud. |

The [Phase 4 runner](../../analysis/wiki_phase4.py) reproduces all three benchmarks without external data.
