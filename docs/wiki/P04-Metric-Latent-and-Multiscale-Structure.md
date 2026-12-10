# P04 · Metric, latent and multiscale structure

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md) · [Method cards](Feature-Space-Methods.md)

**Type and status** Property and diagnostic guide · Phase 3 draft. **Owner** P04, metric, latent and geometric claims. **Prerequisites** [P01](P01-Marginal-Laws-Support-and-Constraints.md), [P02](P02-Joint-and-Conditional-Laws.md), [P03](P03-Linear-Geometry-Spectrum-and-Conditioning.md), [C04](C04-Identification-and-Sensitivity.md) and [C05](C05-Diagnostic-Reliability-and-Computational-Fidelity.md). **Evidence** A declared representation, metric, sampling unit, scale and objective if consequences for a learner are claimed. **Applies to** Mixed tables, embeddings, clustering, anomaly detection and multiscale diagnostics. **Reviewed** 2026-12-10.

Geometry depends on the object and how distances are measured. Euclidean distance between two pixel vectors, distance after a projection, and agreement between physical measurements answer different questions. An attractive embedding or a stable cluster can guide investigation. It needs separate evidence before it can define a feature or decision.

## Define the geometry before inspecting it

| Choice | What to establish | Failure check |
| --- | --- | --- |
| Coordinates and distance | Select scales and blocks from the data semantics. A nominal code is not a quantitative axis. For nonzero unit-normalized vectors, squared Euclidean distance equals twice one minus cosine similarity. Normalization therefore changes what magnitudes can encode. | Compare a meaningfully different metric or weighting. Record how zero vectors, ties, missing fields and out-of-support inputs are treated. |
| Neighborhood and scale | Choose a radius, neighbor count or range of scales and define whose points can be neighbors. Audit observed coverage, neighbor distances and how often a few observations become many points' neighbors. | Small distances may mostly find alternate views from the same source. Sparse support, high dimension or distance concentration can make neighbor ordering unstable. |
| Held-out mapping | Keep preprocessing, graph construction and learned representation fitted on admissible training data for evaluation meant to represent new units. Split by parent or higher-level source where required. | Fitting a manifold jointly with evaluation inputs answers a different, transductive question. A layout that cannot map new points consistently has limited value for an inductive pipeline. |

The [source-grouped digits case](Case-Source-Grouped-Representation.md) compares Euclidean neighbors in pixel space and a training-only PCA representation. The raw and compressed spaces both look unusually effective if the split admits perturbations of the same image. Check the nearest neighbor's provenance as well as its distance.

## Separate geometric summaries from latent claims

- **Local and global dimension.** A local dimension estimate is tied to a metric, radius or neighbor count and a sampling model. A smooth low-dimensional support can have high global matrix rank. Report how an estimate moves across scales. Very small radii may measure noise or instrument resolution, while large radii can mix curved regions or separate groups. Local PCA and neighbor-count estimators answer different questions when density, noise and support vary.
- **Factors, mixtures and clusters.** Factor models may reproduce the same observable law after admissible rotations. Mixture labels can be permuted without changing the likelihood. Denote an identifiable quantity, such as a specified subspace under suitable assumptions, before naming an individual factor as a physical source. Even stable clusters need a domain comparison or a downstream objective. A change of scale, mixing proportions or measurement protocol can introduce apparent grouping.
- **Manifolds and topology.** Verify graph connectivity, sampling density, sensitivity to neighborhood parameters and out-of-sample mapping. For persistent features, name the filtration, noise scale, comparison and decision. Persistence across a range of scales is evidence about that constructed object. It does not by itself establish an underlying physical mechanism. Reserve topological or manifold methods for questions a simpler representation cannot address.

Use an exact neighborhood baseline or verify approximate neighbor recall on a suitable subset. Compare metrics and projections on the same eligible evaluation units, with an explicit relevance endpoint through [L01](L01-Relevance-Sufficiency-and-Task-Risk.md) and [D02](D02-Validation-and-Comparative-Evidence.md). If the apparent structure rests on repeated sources, a poorly resolved scale or an arbitrary metric, keep it as a descriptive finding.

The [calibrated geometry benchmark](Method-Calibrated-Geometry.md) repeats a multiscale neighborhood search under a matched-marginal null. It shows how apparently one-dimensional neighborhoods can arise from coordinate scales alone.

**References** [Levina and Bickel on local intrinsic dimension](https://proceedings.neurips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html) and [Wasserman's topological data analysis survey](https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-031017-100045).
