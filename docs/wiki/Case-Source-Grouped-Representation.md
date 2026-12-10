# Case · Evaluating a representation on new source images

[← Case studies](Feature-Space-Cases.md) · [P04 · Metric and latent structure](P04-Metric-Latent-and-Multiscale-Structure.md) · [D02 · Comparative evidence](D02-Validation-and-Comparative-Evidence.md)

**Type and status** Applied case with controlled perturbations · reproduced. **Owner** P04 for geometry and D02 for source-level evaluation. **Prerequisites** [C03](C03-Sampling-Observation-and-Dependence-Units.md), [L03](L03-Feature-Maps-and-the-Price-of-Information.md) and the [parent-grouped evaluation card](Feature-Space-Methods.md#m4-02-parent-grouped-neighborhood-and-probe). **Evidence** Bundled labelled digit images, known parent IDs and held-out predictions. **Applies to** Embeddings, crops, augmentations, signals and other derived examples. **Reviewed** 2026-12-10.

## Define what counts as a new source

Use the 1,797 original 8×8 images in the [bundled digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each original is one parent. Generate three extra views per parent using independent pixel jitter with standard deviation 0.35, clipped to the allowed intensity range 0–16. These variants share a label and much of the pixel content. The intended generalization unit is a new parent image. The dataset interface does not identify writers for this experiment, so a parent-level split cannot establish generalization to new writers or devices.

Keep the comparison simple: Euclidean 1-nearest-neighbor in 64 raw pixels, and the same learner in a **16-component PCA** space. PCA is fitted inside each training split. Compare a fixed stratified 25% row split to a fixed stratified 25% parent split, using seed 42. Parent splitting moves all four views together. The two protocols have similar training volumes but different test sets; the row split is a deliberately contaminated diagnostic, not a paired estimate of the causal effect of split type. Within each protocol, both representations use exactly the same evaluation examples.

## Results and decision

| Evaluation protocol | Train views | Test views | Test parents | Test views with parent seen in training | Raw 1-NN accuracy | PCA 1-NN accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split derived rows | 5,391 | 1,797 | 1,215 | 1,749 | 100.00% | 100.00% |
| Split parent images | 5,388 | 1,800 | 450 | 0 | 98.44% | 98.28% |

In PCA space, all 1,749 overlapping row-split views had a nearest neighbor from the same parent. None did under the parent split. PCA retained **84.70%** of training variance under the parent split. The observed accuracy decrease from raw to PCA on that same evaluation set is **0.17 percentage points**, rounded. Views within a parent can fail together, so independent-view intervals are inappropriate. The parent split assigns equal total weight per evaluation parent because there are four test views per parent.

**Decision.** Reject the row split for a deployment claim about new images. It rewards reuse of near-duplicates even when preprocessing is fitted on training only. The grouped run supports a limited trade-off comparison for this dataset and perturbation. It does not establish that the compressed representation is equivalent, faster overall, or preferable in deployment. Keep the raw baseline unless the tighter representation has measured value and satisfies a declared task-loss margin across independent parent splits and plausible perturbations. For a new-writer or new-device claim, obtain those IDs or an external test population and make it the protection unit.

The [case runner](../../analysis/wiki_phase3.py) audits parent overlap, fits PCA after each split and reports both accuracies and neighbor provenance. Run it from the repository root:

```powershell
uv run --locked --group eda python -m analysis.wiki_phase3
```
