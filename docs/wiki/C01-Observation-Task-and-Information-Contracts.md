# C01 · Observation, task and information contracts

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Decision guide · draft. **Owner** C01, admissible information and task definitions. **Prerequisites** None. **Evidence** Schema, lineage, source timing, outcome definition and deployment design. **Applies to** Prediction and unsupervised workflows, including grouped and temporal data. **Reviewed** 2026-12-10.

A data export can contain a valid value that a system could never use for the prediction in question. Record the observation, task and information contracts before deciding which diagnostics can inform the model. When a clock or source version cannot be verified, mark the affected feature's availability as unknown and exclude it from claims that require real-time use.

## Record the contract

| Field | What to record |
| --- | --- |
| Unit and grain | Record key and expected uniqueness, parent and group IDs, exposure, allowed joins and whether multiple rows share a prediction batch. |
| Population and deployment | Eligible cases and denominator; whether the system faces future times, new entities, known entities, or new sites; exclusions and fallbacks. |
| Prediction moment | Cutoff including same-timestamp ordering, time zone or clock convention, batch contents and usable history. |
| Feature lineage | Source, units, transform, availability rule, revised versions, dependency on other rows, fitted state and behavior when unavailable. Include a validity check for keys and joins. |
| Target or objective | Horizon, value or class definition, label availability, selection or censoring, weighting, and loss or decision objective. For unsupervised work, specify the evaluation endpoint, allowed information and what external validation would establish. |
| Evidence boundary | Which groups or periods are development data, which are protected, and which data may determine transforms, model choices and stopping. Set this with [D02](D02-Validation-and-Comparative-Evidence.md#choose-the-evaluation-target-and-split). |

For a feature at cutoff $t$, trace its dependencies to raw values and fitted state. Every dependency must be available for that prediction under the contract. Event time establishes when something occurred. Receipt, publication or revision time can determine when it became usable. If a timestamp ties with the cutoff, require the actual serving order rather than assuming that equality permits use.

## Replay a historical prediction

1. Select cutoffs at a source release, the first observation of a group and any known outage or revision. Retain a record of the expected values and eligible keys.
2. Re-create the available source snapshot at each cutoff. Choose the last admissible version using the availability clock. Apply the same join keys, history and batch conventions used at prediction time.
3. Reconstruct fitted state as it existed then. Confirm that its training labels, statistics or encodings came from admissible data and that tuning and early stopping did not use protected outcomes.
4. Compare replayed values, masks and row counts to the historical training features. Check join cardinality, unmatched cases and deterministic tie breaking. Treat unexplained differences as evidence of a contract or implementation problem.
5. Record failed fields and the earliest permitted use. Repair the replay or define a fallback before scoring a candidate advertised as deployable.

## Worked example: an unavailable feature

A hypothetical service issues a prediction at 10:00 and predicts an outcome over the next five minutes. Its archive stores a market reading against the time the underlying event occurred.

| Archived item | Event time | Usable by the service | At the 10:00 cutoff |
| --- | --- | --- | --- |
| Initial reading for record A | 09:58 | 09:59 | Available |
| Revision of record A | 09:58 | 10:03 | Unavailable |
| New reading for record B | 09:59 | 10:01 | Unavailable |
| Outcome for the prediction | Through 10:05 | 10:06 | Unavailable as a feature |

An event-time join against the final archive can return revised A or new B. The correct replay uses initial A and cannot use B. Compare the replay on both sides of each release. If the only archived version of A is the revision, the original value cannot be inferred from its event time. Use a verified historical snapshot or constrain the candidate to other inputs.

For Optiver, the observation key is stock, day and auction second. The outcome is the next 60 seconds of stock movement relative to the synthetic index in basis points. The input cutoff is the prediction batch. The project's feature profile records that near and far indicative prices are missing before second 300. Backfilling those values into earlier snapshots would make future information appear available. A same-stock lag also needs a day boundary and an explicit elapsed time. See the [feature profile](Feature-EDA.md), [target definition](Prediction-Target.md), and [inference protocol](Kaggle-Inference.md).

**Validated by** [D02](D02-Validation-and-Comparative-Evidence.md) for admissible comparisons. **Related** [C04](C04-Identification-and-Sensitivity.md) for outcomes the observation process cannot reveal.

**Reference** Gebru et al., [*Datasheets for Datasets*](https://arxiv.org/abs/1803.09010), for documenting collection and intended use.
