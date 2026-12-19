# 41–45 · How much signal survives negative controls?

[Feature selection](Feature-Selection.md) · [Protocol](Feature-Selection-Theory.md) · [Results and files](Feature-Selection-Results.md)

The reference statistic in this chapter uses a cross-sectional sign contrast. It favors features that explain which stocks tend to finish above or below zero relative to peers. A common market variable can score near zero even when it changes the strength of a stock-specific signal. Filter counts come from the full historical matrix. The predictive filter tests below apply the rules to **unique independent** fields and retain stock and clock.

![Historical discovery counts under three testing rules and top-100 overlap after five perturbations](assets/selection/reliability.png)

[Interactive figure](assets/selection/reliability.html)

## 41 · Synthetic nuisance features

Generate 32 columns per type and origin, including independent Gaussian noise, Student-t noise with three degrees of freedom, stock-specific constants, four-level integer codes, sparsely observed noise set to zero elsewhere, a common market shock with idiosyncratic noise and a stock-level AR(1) sequence with persistence 0.8. The latter restarts each date over the four sampled ticks. Standardize, cap and compare with the 100th strongest real absolute score.

**None of 896 draws** exceeded that cutoff. One categorical draw beat the median shuffled maximum. This check concerns a simple directional screen. A high-capacity model could exploit the same noise in sample. The four-level control tests one numerical coding and does not represent every possible categorical encoding.

## 42 · Shuffled competitors

Shuffle the target sign contrast among stocks within each sampled tick 32 times. On each draw take the largest absolute score over all 1,384 fields. Count real fields that beat at least 95% of the maxima. There were **371, 431, 407 and 406** at the four origins. The resulting eligible panel used 267–311 fields and scored **6.160360** against 6.157403 for all independent representatives.

This is a historical maximum-shuffle check inspired by the idea of comparisons with random fields in [Boruta](https://www.jstatsoft.org/article/view/v036i11/0). It has no iterative random forest or model-X knockoff guarantee. Shuffling across stocks breaks stock-specific scale and dependence. Use it to question weak selections, especially under an available substitute.

## 43 · Multiplicity and block dependence

Average the daily sign scores in 24 five-day blocks. For block means $b_t$, compare $|\sum b_t|/\sqrt{\sum b_t^2}$ with 4,096 joint random sign flips. Use a plus-one correction. Also compute [Benjamini–Hochberg adjusted values](https://www.stat.cmu.edu/~ryantibs/journalclub/benjamini_1995.pdf) and a maximum over fields for each flip.

| Rule, threshold 0.05 | Counts before eligibility, date order | Mean retained | Forward MAE |
|---|---|---:|---:|
| Unadjusted | 520 / 535 / 544 / 554 | 397.25 | 6.157056 |
| BH | 481 / 494 / 474 / 480 | 353.75 | 6.158043 |
| Maximum statistic | 349 / 356 / 355 / 371 | 255.50 | 6.162458 |

The conservative rule lost 0.005055 bp against the eligible unfiltered control. These references depend on approximate symmetry and sufficient independence of block contributions. Dependence between ranked fields, adaptive transforms and overlapping histories complicate testing. No calibrated discovery rate is claimed. Prefer replicated predictive gains over a significance cutoff.

## 44 · Exposure to the target tails

Recompute the absolute within-snapshot association ranking on raw targets, their signs, targets capped at ±20 bp and targets set to zero beyond the training 99th absolute percentile. The last operation preserves rows and sets their outcomes to zero before demeaning. Average top-100 retention was **95.25%**, **98.0%** and **96.0%**, respectively. In the separate uncentered score comparison, the sign-ranked 101 reached 6.172380 versus 6.170708 for uncapped cross-products.

Strong signals are relatively stable under these perturbations. This result concerns selection. It gives no reason to cap the targets used for evaluation. The [robust-learning experiments](Outliers-and-Robust-Learning.md) address training loss directly.

## 45 · Input corruption, sampling noise and false confidence

Set a random 20% of standardized cells to zero, or multiply 0.2% of cells by 20, then recompute the raw-target association. Top-100 overlap was **98.25%** and **97.75%**, while complete rank correlations were 0.915 and 0.868. The tail of the ranking is substantially more fragile than the leaders. Random cells do not model a whole exchange-feed outage or a persistent scale error.

The strongest apparent differences deserve a second uncertainty check. For the 10% forecast comparison the three-seed original S8 trailed by 0.000172 bp. Its paired five-day interval for gain was [−0.000247, −0.000096]. The simultaneous band across all 333 recipes spanned [−0.000957, +0.000614]. Treat the close ordering as uncertain. Neither interval accounts for re-estimating the entire feature library or an unseen regime.

[Synthetic controls](assets/selection/noise.csv) · [Field-wise shuffle results](assets/selection/shadow.csv) · [Target and input stress](assets/selection/stress.csv) · [Block-length and simultaneous bands](assets/selection/bands.csv)

---

[Next · Ensembles](Feature-Selection-Ensembles.md) · [All 50 studies](Feature-Selection.md)
