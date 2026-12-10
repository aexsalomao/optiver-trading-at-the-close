# Case · A small measured sample and probe substitution

[← Case studies](Feature-Space-Cases.md) · [C02 · Measurement](C02-Record-Integrity-and-Measurement.md) · [P06 · Environments](P06-Environments-Overlap-and-Shift.md)

**Type and status** Applied case · reproduced on a public study. **Owner** C02 for agreement and P06 for the run comparison. **Prerequisites** [C03](C03-Sampling-Observation-and-Dependence-Units.md) and the [paired measurement card](Feature-Space-Methods.md#m1-02-paired-measurement-substitution). **Evidence** Published NIST wafer measurements and a run-held-out comparison. **Applies to** Measurement substitution, repeated measurements and small samples. **Reviewed** 2026-12-10.

## Contract and comparison

Suppose an existing feature uses probe #1 and a candidate uses probe #2362. The question is whether the **mean resistivity over the recorded occasions** is sufficiently comparable to reuse the feature's numerical scale. This is relative agreement with probe #1; neither reading is assumed to be the true resistivity. The [NIST gauge study](https://itl.nist.gov/div898/handbook/mpc/section6/mpc611.htm) measured five wafers with several probes during two runs about a month apart. Its archive stores means and standard deviations of six readings per recorded occasion. We use only probes #1 and #2362, giving **120 occasion averages** and **five distinct wafers**.

Pair by wafer and run. Take an equal-weight mean across six recorded occasions per probe, then subtract probe #1's mean from probe #2362's. The probes were not always measured on the same days or by the same operator. A contrast can therefore include timing or setup effects. For this demonstration, use an illustrative acceptance band of **±0.05 Ω·cm** on each wafer's mean difference, not on single readings.

Compare an uncorrected substitution with a single additive offset estimated in run 1. The primary correction uses all five wafers in run 1 and applies its offset to run 2. A sensitivity check estimates a new offset for each run-2 wafer using only the other four wafers from run 1.

## Results

In run 2, the paired wafer means have Pearson correlation **0.999995**. The uncorrected replacement still misses the example tolerance on four of five wafers. The run-1 offset for probe #2362 minus probe #1 is **−0.04859 Ω·cm**; the correction subtracts that signed offset.

| Run-2 comparison | Mean absolute difference (Ω·cm) | Largest absolute difference (Ω·cm) | Wafers within ±0.05 Ω·cm |
| --- | ---: | ---: | ---: |
| Uncorrected substitution | 0.05934 | 0.08583 | 1/5 |
| Run-1 offset, same wafers | 0.01463 | 0.03725 | 5/5 |
| Run-1 offset, other four wafers | 0.01330 | 0.04123 | 5/5 |

**Decision.** Reject uncorrected substitution in this fixture. The offset is a plausible candidate for requalification. It passes the example tolerance for these five later-run wafer means. This neither establishes agreement for a single reading nor identifies a pure probe effect. The five sensitivity fits overlap in their training wafers and all use one evaluation run. Do not treat 120 occasion averages or five overlapping fits as independent deployment replications.

Before a production swap, declare the acceptable tolerance for the actual feature, repeat the comparison in the intended readings, operators, sites and environmental range, and include contemporaneous paired readings where feasible. If a model uses the feature, compare a recalibrated candidate with the incumbent under [D02](D02-Validation-and-Comparative-Evidence.md). Confirm serving via [D03](D03-Deployment-Evidence-and-Reassessment.md).

## Reproduce

Download the public [NIST MPC61.DAT file](https://itl.nist.gov/div898/handbook/datasets/MPC61.DAT) to `MPC61.DAT` in a local data directory. The input used here has SHA-256 `2ab7c750254435982b166a7005c767d1c509ae7e220221302e3b82f5c0d40bb9`. From the repository root run the [case runner](../../analysis/wiki_phase3.py), replacing the path below if needed.

```powershell
uv run --locked --group eda python -m analysis.wiki_phase3 --wafer-data data/raw/MPC61.DAT
```
