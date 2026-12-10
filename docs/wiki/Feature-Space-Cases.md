# Feature space case studies

[← Feature space wiki](Feature-Space.md) · [Method cards](Feature-Space-Methods.md) · [Glossary](Feature-Space-Glossary.md)

Phase 2 tests three routes from a scientific question to a feature decision. Each case states the observation and evaluation contract, compares a simple alternative and documents a failure mode.

| Case | What it shows | Evidence and decision |
| --- | --- | --- |
| [Parity and XOR](Case-Parity-and-XOR.md) | Pairwise independence can hide deterministic joint structure. The same two raw bits can be useless separately and perfectly predictive jointly. | Exact table and held-out synthetic comparison. A targeted interaction recovers the known rule. |
| [Low-variance signal and duplicates](Case-Low-Variance-Signal.md) | A direction that explains almost no variance can contain all the signal. Identical features can change effective regularization. | Exact geometry and held-out synthetic comparison. Top-component PCA fails; the known contrast succeeds in the noiseless fixture. |
| [Optiver auction lag](Case-Optiver-Auction-Lag.md) | Archive timing and coverage support an exact within-day history; availability alone gives no evidence of predictive gain. | Archive audit and three paired forward development windows. Keep the current-row baseline for this recipe. |

The [case runner](../../analysis/wiki_phase2.py) uses the repository's locked environment. The synthetic cases need no external data. The Optiver case reads a local copy of the official CSV and reports aggregates.
