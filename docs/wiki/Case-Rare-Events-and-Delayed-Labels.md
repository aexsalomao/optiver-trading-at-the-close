# Case · Rare events, delayed labels and hidden performance change

[← Case studies](Feature-Space-Cases.md) · [P06 · Shift](P06-Environments-Overlap-and-Shift.md) · [D03 · Reassessment](D03-Deployment-Evidence-and-Reassessment.md)

**Type and status** Known-truth monitoring case · reproduced. **Owner** P06 for environment comparison and D03 for response. **Prerequisites** [C04](C04-Identification-and-Sensitivity.md), [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) and the [mature-cohort method card](Feature-Space-Methods.md#m6-02-mature-cohort-loss-and-escalation). **Evidence** Deterministic simulated cohorts with complete eventual labels and known observation times. **Applies to** Rare events, incomplete labels, coverage monitoring and drift triage. **Reviewed** 2026-12-10.

## Contract and comparison

A fixed rule alerts on the high-score band. Each cohort has 2,000 prediction cases, of which 100 are high-score and 1,900 are low-score. The score band is the only input to this fixture. Both cohorts have 20 mature positives. The phases differ in how the positives are distributed between bands. No intervention changes the outcomes in the fixture. Compare the fixed alert policy with a no-alert baseline using illustrative cost 1 per false positive and 10 per false negative. The monitor also reports recall and precision at the fixed alert budget.

| Mature cohort | Cases | Alerts | Positives | True positives | False positives | False negatives | Recall | Precision | Cost per 1,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reference | 2,000 | 100 | 20 | 14 | 86 | 6 | 70% | 14% | 73 |
| Recent | 2,000 | 100 | 20 | 6 | 94 | 14 | 30% | 6% | 117 |

The no-alert baseline costs **100 per 1,000** in either cohort and has 99% accuracy with zero recall. The fixed alert rule beats it in the reference and loses to it in the recent cohort under this loss. Input and score distributions, alert rate and mature prevalence are identical. The outcome law conditional on score has changed. An input-only monitor cannot distinguish those two laws.

## What is visible at day seven?

In the recent cohort 1,486 labels are available, including six positives. Two observed positives were alerted. Of the pending cases, 28 were alerted and 486 were not. The following are exact finite-cohort completion bounds assuming the observed labels are correct. They are not confidence intervals.

| Quantity | Lower bound | Upper bound |
| --- | ---: | ---: |
| Event rate | $6/2{,}000=0.30\%$ | $(6+28+486)/2{,}000=26.00\%$ |
| Recall | $2/(6+486)=0.41\%$ | $(2+28)/(6+28)=88.24\%$ |

The lower recall assigns all pending positives to unalerted cases. The upper does the opposite. Encoding missing labels as negatives reports a false 0.30% incidence. Reporting $2/6$ recall describes only already observed positives, and can move with the observation process. By day 14 all labels arrive in the fixture. In a real setting some outcomes can remain selectively unobserved even for old cohorts. Compare equal-maturity cohorts or retain explicit bounds when outcomes do not fully mature.

## Monitor and act

Use a complete mature cohort in this fixture for outcome decisions. As an illustrative investigation rule, reopen the decision if mature recall drops by at least ten percentage points at the fixed alert budget with at least 20 events per cohort. Before maturity, the bounds permit both a large drop and adequate recall. The action is to verify label delay and wait or obtain supplemental outcomes. At maturity, the 40-point drop and cost increase trigger investigation. A single constructed cohort does not justify an operational threshold change. In live data, verify sample uncertainty and variation across comparably mature periods, check the cost model and use a protected comparison of candidate actions.

The no-alert loss comparison assumes alerts do not change the labels. If alerts alter outcomes or who gets labelled, replay can check timing but cannot establish what a different policy would have achieved from these logs alone. Use an appropriate identification or prospective design through [D03](D03-Deployment-Evidence-and-Reassessment.md).

The [case runner](../../analysis/wiki_phase3.py) verifies early counts, finite-cohort bounds and mature outcomes. No production data or monitored system is used.

```powershell
uv run --locked --group eda python -m analysis.wiki_phase3
```
