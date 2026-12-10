# Feature Space Analysis and Engineering

**Standalone wiki architecture**

A feature matrix is evidence about a representation, an observation process and a possible learning system. The wiki explains what that evidence supports and how it can change a decision about measurement, representation, fitting or deployment. Its technical spine is organized by scientific questions. Separate method pages explain how to estimate, test or compute, and decision pages explain what to do with the result.

## Entry points

| If the question is… | Start here | Follow the result into… |
| --- | --- | --- |
| What can the system know for this prediction? | [C01](#c01-observation-task-and-information-contracts) | C02 for source integrity, D02 for boundary checks |
| Why is a feature absent, extreme, duplicated or unstable? | [C02](#c02-record-integrity-and-measurement) | C03/C04 for the observation mechanism, P01 for genuine variation |
| Are these features redundant, and should I remove one? | [P02](#p02-joint-and-conditional-laws) | L01 for incremental relevance, L02 for penalty effects, D01/D02 for removal |
| Why is my smallest covariance eigenvalue negative? | [P03](#p03-linear-geometry-spectrum-and-conditioning) | P02 for pair-specific populations, C05 for numerical and statistical fidelity |
| Will a transformation, projection or encoding help? | [L02](#l02-inductive-bias-sample-efficiency-and-optimization) | L03 for admissible maps, D01/D02 for competing hypotheses |
| A drift alarm fired. Should the model or feature change? | [P06](#p06-environments-overlap-and-shift) | C04 for identification and D03 for operational responses |
| A feature ablation helped. Can I claim a gain? | [D02](#d02-validation-and-comparative-evidence) | C05 for uncertainty, D01 for mechanism and decision threshold |
| What is meaningful without a target? | [L01](#l01-relevance-sufficiency-and-task-risk) | P01–P06 for descriptive claims and D02 for objective-specific evaluation |

## Philosophy and scope

The fundamental object is a typed collection of observations with stable keys, provenance, measurement status, a sampling frame or observation rule, and relevant time and group structure. One numeric view is $X\in\mathbb R^{n\times p}$. Encodings can change $p$, zero semantics, distances and penalties. An optional target $Y$ also has its own definition, measurement process, availability and decision loss. The same feature can have different utility at different horizons or for new versus previously observed entities.

Every claim has one of four objects.

| Claim object | Example | Minimum support |
| --- | --- | --- |
| Observed record or finite matrix | A join echoes rows. A centered array has a particular spectrum. | Exact keys, snapshot, transform and computation. Metadata may be needed to interpret the result. |
| Observable population or indexed process | Dispersion across future instruments, conditional dependence, or drift within a stratum. | Explicit observable estimand, selection and sampling design, support, and uncertainty. |
| Latent or counterfactual quantity | True concentration below a detection limit, outcomes missing under a decision policy, or performance under a new measurement regime. | Identification argument with assumptions or an experiment. Use bounds or competing scenarios where identification fails. |
| Learning or deployment procedure | A causal lag or a feature group changes the future policy-weighted loss of a training procedure. | Task and information contract, admissible experimental design, a baseline, learning procedure, outcome and operating costs. |

The boundaries are **definition, identification, estimation, computation, and decision**. A quantity can be defined yet unidentified. An identified quantity can be practically inestimable. An estimate can be stable while its numerical implementation is unverified. A reliable diagnostic can have no worthwhile intervention. Each page states which boundary its evidence reaches and what would resolve the next one.

The core covers measured or derived data for regression, classification and unsupervised tasks across independent, dependent, sparse, mixed, wide and evolving settings. Time, spatial and panel structure enter through observations and generalization targets. The wiki covers enough causal reasoning to distinguish a proxy, intervention, selection process and counterfactual. It covers enough model theory to explain inductive bias, estimation, optimization and risk. Full textbooks on causal inference, domain modelling, deep architectures, statistical proofs, privacy or policy, production infrastructure and optimizer design are linked when needed. Specialized theory earns a core place when it changes a recurring, defensible decision.

### Nonnegotiable definitions

- **Scale and semantics.** Nominal dimension is tied to the encoding. Exact rank is algebraic. Numerical rank is indexed by a tolerance, precision and scaling. Effective rank summarizes spectral concentration and requires a weighting convention. Intrinsic dimension concerns declared local or global geometry and resolution. Predictive dimension refers to a family of admissible maps, a loss, a tolerance, an environment and, where relevant, sample and computational constraints. There is no universal ranking over these dimensions.
- **Information and learnability.** For a deterministic map of admissible $X$, conditional on legitimately available fitted state, data processing constrains information about $Y$. An invertible recoding with measurable inverse preserves the corresponding information. Geometry, penalties, expressibility, estimation and training cost can still change. Using available history or a separately acquired source can enlarge the information relative to a row-only view. Record whether information was already available at the prediction boundary.
- **Dependence and value.** Linear association, nonlinear dependence, conditional independence, functional reconstructability, fitted-model reliance, refit gain and acquisition value are separate targets. Give the conditioning variables, comparator, perturbation support, loss and environment as applicable. Causality requires a separate identification argument.
- **Observed and latent.** The recorded mask, observed-value law and complete-data law are different objects. The last generally requires more than analysis of observed patterns. Identifiability is a logical property of assumptions and evidence. Precision is a property of a particular estimator and finite design.
- **Evidence and decisions.** Report uncertainty at a defensible unit, relevant effect size and an action threshold. A significant deviation can be operationally small. A null result with low power leaves uncertainty. Unlabeled input drift alone does not generally establish changed predictive risk.

## Scientific hierarchy

The contents below are the canonical homes of questions and objects. Under each chapter, the bold section is a shelf and each title following it is a planned wiki article. Parentheses give specific coverage. **Core** methods support routine work. **Advanced** methods require additional assumptions, expertise or resources. Research topics are linked on the research shelf. Chapter IDs are permanent identifiers and a cross-reference without a hyperlink is an instruction for the eventual wiki link.

| Part | Owns | Key question |
| --- | --- | --- |
| **I · Contracts and evidence** | Records, measurement, population, identification, claim reliability | What is the object and what can the design support? |
| **II · Observable feature structure** | Marginal and joint laws; linear, metric and latent structure; indexed processes; environments | What structure is present, under which representation, sampling design and scale? |
| **III · Learning and representations** | Task risk, relevance, model accessibility, feature maps | Does the structure matter for this task, and can the learner use it? |
| **IV · Decisions and verification** | Alternative actions, experiments, operations and re-evaluation | What should change and what evidence would justify keeping the change? |

### Part I · Contracts and evidence

#### C01. Observation, task and information contracts

**Prerequisites** None. **Routes** C02–C05, L01, D02.

- **Observation contract.** *Unit, grain and relation* (entity, visit, timestamp, exposure, parent asset, allowed joins) · *Typed schema and feature lineage* (physical units, metadata, versioned source and learned artifacts) · *Information at prediction time* (event, receipt, publication and revision time, as-of snapshots, model state and permitted cross-unit aggregation).
- **Task and evaluation contract.** *Define the outcome* (labels, horizon, weak labels, censoring, label delay and revisions) · *Define deployment and loss* (known/new units, environments, weighting, binary/multiclass decisions, unsupervised endpoints) · *Protect evidence* (development access, protected units, search, fitting, tuning and final evaluation boundaries).

**Questions.** What is predicted, for whom, when and with what information? Which units recur between training and use? Who can observe each label and when? What requires protection before analysis changes the pipeline?

**Methods.** Core: data and feature manifests, provenance graphs, an as-of replay on known rows, eligibility and near-duplicate audits, explicit availability and split manifests. Advanced: reconciliation across revision histories and lineage of pretrained or multi-source artifacts. Output a signed-off contract and explicit unknowns. A failed availability constraint ends a candidate's evaluation until the feature is corrected.

#### C02. Record integrity and measurement

**Prerequisites** C01. **Routes** C03/C04 for observation, P01 for empirical distributions.

- **Integrity.** *Keys, duplicates and record linkage* (one-to-many and many-to-many joins, entity ambiguity, fingerprinting, train–serve reconciliation) · *Units, limits and domain invariants* (range, units, closure, structural zero, precision, not-applicable, repeat versus duplicate) · *Instrument and source changes* (schema, calibration, version, operator and acquisition batch).
- **Measurement.** *Agreement and repeatability* (paired measurement, error covariance, reproducibility and reliability) · *Errors in variables* (classical or differential error, heteroscedasticity, validation samples) · *Signals below resolution* (rounding, detection limits, saturation and uncertainty relative to the decision margin).

**Questions.** Is the observed variation a feature of the quantity, instrument, join or recording pipeline? Which instruments agree within a practical tolerance? Would improved measurement be more valuable than a more complex model?

**Methods.** Core: invariants, overlap scans and join cardinality, source reconciliation, replicate measurements, paired agreement diagnostics and uncertainty propagation under stated assumptions. Advanced: adjudicated linkage samples, calibration models and errors-in-variables sensitivity. Assess agreement on the relevant scale; high correlation can coexist with systematic bias.

#### C03. Sampling, observation and dependence units

**Prerequisites** C01–C02. **Routes** C04 for missing mechanisms, C05 for uncertainty, P05 for dependence.

- **Population and design.** *Frame, exposure and inclusion* (eligibility, convenience logs, case-control sampling and survivorship) · *Weights, units and estimands* (row/entity/group weights, informative cluster size, strata, replicate weights and target deployment mix) · *Independent replication* (clusters, repeated subjects, cross-classified groups, network and spatial sampling).
- **Observation mechanisms.** *Masks and coverage* (eligible denominator, structural absence, blocks, staggered entry, selective labels) · *Censoring and truncation* (delayed observations, interval and detection limits, excluded rows) · *Align observation clocks* (time-varying coverage, opportunistic measurement and outcome delay).

**Questions.** Who could appear in the dataset? How do determinants of observation relate to the scientific target? Which design estimates a sample, a population policy or a new group? Do weights or dependence make nominal counts misleading?

**Methods.** Core: eligibility accounting, weighted and stratified summaries, overlap and coverage maps, record of time or entity blocks. Advanced: design-based variance, model-assisted estimation, observation-intensity and selection models. Choose aggregation and resampling for the specific estimand. Report weight concentration and relevant counts, including independent events.

#### C04. Identification and sensitivity

**Prerequisites** C01–C03. **Routes** C05, P06, L01, D01/D03.

- **Claim boundaries.** *Identification versus estimation* (observational equivalence, full-data law, support and positivity, structural assumptions) · *Missing data and censoring mechanisms* (MCAR/MAR/MNAR relative to variables and information, missing and delayed outcomes) · *Association, mechanism and intervention* (confounding, collider bias through conditioning or sampling, causal diagrams as assumptions).
- **What further evidence buys.** *Partial identification and sensitivity* (bounds, tipping points, uncertainty over assumptions) · *Identification by design* (reliability subsamples, replicate instruments, randomized audits, natural experiments where justified) · *Negative controls and falsification* (shared mechanisms, interpretation, the limits of a pass).

**Questions.** Could two data-generating processes explain the same observed sample and reverse a decision? What assumptions narrow the possibilities and which can be challenged? What measurement or independent design would resolve the uncertainty?

**Methods.** Core: explicit observed/target laws, competing example models, qualitative sensitivity and feasible bounds. Advanced: selection and pattern-mixture modeling, weighting or imputation under design-compatible assumptions, causal or transport identification with separate argument. Report how decisions change over sensitivity parameters. If evidence is insufficient, state a bound, narrow the claim or commission a targeted audit.

#### C05. Diagnostic reliability and computational fidelity

**Prerequisites** C01, C03–C04. **Routes** Every empirical property chapter and D02.

- **Statistical reliability.** *Bias, variance and precision* (estimand, estimator, consistency versus usable sample size, MSE, nonregular cases) · *Uncertainty and power* (effective sample for an estimand, clusters, block/cluster bootstrap and permissible randomization, equivalence and practically negligible thresholds) · *Search and repeated looks* (multiple testing, false discoveries, calibration of the full search, reuse and confirmation).
- **Robustness and fidelity.** *Sensitivity to design and preprocessing* (scale, masks, hyperparameters, missingness, contamination and subgroup coverage) · *Approximation and numerical uncertainty* (roundoff, sparse computation, streaming sketches, randomized algorithms and seeded errors) · *Known-truth benchmark* (target/design, mechanisms, comparators, resources and error trade-offs).

**Questions.** Is a population quantity identifiable under the design? Are independent units numerous enough for the required contrast? Does the conclusion survive sample, hypothesis search or encoding variation? Is the approximation precise enough for the decision?

**Methods.** Core: effect and uncertainty intervals, calibrated comparisons, design-respecting resampling, simple baselines and exact computation on suitable checks. Advanced: selective inference, structured null simulation, error bounds and approximation audits stratified by rare cases. Report feasibility separately for theoretical definition, estimation precision, computing cost, validity under assumptions and expected decision impact. Use a scoped descriptive claim or abstain where a method fails its entry conditions. D02 owns comparison design and risk targets; C05 owns methods for their uncertainty and fidelity.

### Part II · Observable feature structure

#### P01. Marginal laws, support and constraints

**Prerequisites** C01–C03, C05 for inference. **Routes** P02/P03, L03.

- **Support and distributions.** *Typed support and mass* (continuous, ordered, nominal, count, zero and structural absence) · *Empirical law and summaries* (weighted ECDF, profiles, moments versus quantiles, bounded support, shapes and multimodality) · *Constrained variables* (closure, ratios, concentrations, cyclic readings, recording granularity and exposure denominators).
- **Tails and local evidence.** *Tail risk, extreme cases and rare levels* (finite moments, contamination, extremes and support coverage) · *Resolution-dependent summaries* (binning, smoothing, ties, observed and censored examples) · *Outliers for a decision* (sensor faults versus unusual valid cases, leverage of rare cases and losses).

**Questions.** Which mass and ranges are observed and which require extrapolation? What changes with units, mixture, weights and observation mechanism? Would a transform or a better measurement improve the decision margin?

**Methods.** Core: counts and ECDF with denominators, MAD and quantiles, small multiples, case tracing. Advanced: robust/heavy-tail estimates and model-based extreme quantiles with threshold diagnostics, compositional balances under declared zero handling. Transform approval requires a downstream hypothesis. Normality tests do not determine preprocessing by themselves.

#### P02. Joint and conditional laws

**Prerequisites** P01, C04–C05. **Routes** P03 for covariance geometry, L01 for target relevance, M for estimators.

- **Pairs and blocks.** *Covariance and linear association* (common-law interpretation, pairwise missingness and inconsistent overlap, pooled and within-stratum effects) · *Monotone, nonlinear and tail dependence* (rank measures, discrete association, distance and kernel measures, copulas and tail co-occurrence) · *Conditional dependence* (partial association, conditional independence, graphs, Gaussian model limits and selected support).
- **Beyond pairs.** *Joint constraints, mixtures and interactions* (parity, heterogeneous regimes, Simpson reversals, graph dependence) · *Functional relations and reconstruction* (exact identities, held-out reconstruction, substitutes and complementarity) · *Information of laws* (entropy with declared reference, KL, mutual and conditional information, conditioning/support, singular laws and finite-sample limits).

**Questions.** Which observations and population does each comparison describe? Are pairs compatible with a single joint law? Do apparent interactions survive conditioning or arise from group mixing? Does the estimated dependence answer a useful question about reconstruction or action?

**Methods.** Core: overlap and joint count tables, rank and linear summaries, conditional slices, auxiliary prediction with an admissible split. Advanced: shrinkage, distance and kernel tests, graph models, copulas, conditional dependence diagnostics under structure. State calibration, units and bias for information estimates. An empirical MI score can be resolution dependent. Do not route an incoherent pairwise-complete covariance into a population spectrum without resolving the target and PSD problem in P03.

#### P03. Linear geometry, spectrum and conditioning

**Prerequisites** C05, P01/P02. **Routes** P04, L02/L03, D01.

- **Finite design.** *Span, null space, leverage and estimable contrasts* (centered and weighted designs, exact and numerical rank, tolerance, effect of coding) · *Singular spectrum and effective rank* (stable rank, entropy conventions, scale, gaps and subspace angles) · *Sensitivity and solvers* (conditioning on the estimable subspace, nonuniqueness, orthogonal methods, normal equations and residual checks).
- **Population and high dimension.** *Covariance and precision as estimands* (population rank, common-support covariance, pairwise PSD checks, shrinkage, sparsity and robust scatter) · *When dimension grows with data* (rank ceiling, concentration, spikes, noise bulk and calibration under the design) · *Wide and sparse computation* (matrix-free transforms, approximate projections, precision, memory and sensitivity).

**Questions.** Is the rank of the array the rank of interest? Is a small direction numerical noise, a redundant measurement or signal? Does conditioning affect optimization or recoverability? Would spectral conclusions survive scaling, time or a data-design-matched null?

**Methods.** Core: SVD/pivoted QR, spectrum and leverage displays, separate exact and numerical ranks, PSD and overlap checks, ridge/shrinkage comparisons. Advanced: spectrum and subspace inference, randomized algorithms, robustness under contamination, spiked models where plausible. After centering, $n$ rows provide at most $n-1$ linearly independent directions. A rank-deficient design has non-identifiable coefficient directions even if a solver is stable within its estimable subspace.

#### P04. Metric, latent and multiscale structure

**Prerequisites** P01–P03, C04–C05. **Routes** L02/L03, unsupervised and embedding guides.

- **Metric and local structure.** *Representation-dependent similarity* (mixed types, distances between compositions and exposed counts, embedding norms and anisotropy) · *Neighborhoods and dimension* (density, scale, concentration, hubness and support boundaries) · *Geometric summaries and embeddings* (local PCA, graph connectivity, diffusion, out-of-sample extension and distortion).
- **Latent structure.** *Factors, mixtures and multiview constraints* (rotations, label symmetry and identifiability conditions) · *Clusters and anomaly concepts* (definition, reference population, local versus global and stability nulls) · *Topology and other multiscale descriptors* (persistent features, statistical resolution and prerequisites for a meaningful use).

**Questions.** Which metric reflects a meaningful comparison? Over what scale do dimensions, neighborhoods or clusters repeat? Are components identifiable or one representative of an equivalence class? Can structure be evaluated in new data or linked to a decision?

**Methods.** Core: geometry diagnostics using meaningful metrics, cluster and neighborhood stability, simple factor or mixture baselines and representation perturbations. Advanced: local dimension estimators, manifold methods, noise and scale calibration, topological summaries on curated research routes. An attractive low-dimensional visualization requires independent support before it becomes a grouping or filtering rule.

#### P05. Temporal, spatial and grouped processes

**Prerequisites** C01, C03–C05, P02. **Routes** P06, L03, D02.

- **Within a process.** *Index and sampling clock* (vintages, gaps, irregular sampling, aliasing, multiple clocks) · *Serial properties* (autocovariance, persistence, regime, stationarity and unit roots with breaks) · *Scale and conditional variability* (seasonality, spectrum, wavelets, volatility and local changes).
- **Across processes and units.** *Leads, lags and long-run relations* (alignment, detrending, cointegration and what Granger predictability means) · *Spatial, panel and hierarchical variation* (shared shocks, within/between decomposition, spatial neighborhoods and crossed effects) · *Dependent sources of derived records* (overlapping windows, augmentation and contiguous segments).

**Questions.** Which effects survive accounting for trends, calendar, geography or group composition? Which lags could be used with the actual feed? Do the effective evaluation units change with horizon or task?

**Methods.** Core: aligned plots, causal-window checks, ACF and time or group stratification, within/between comparisons and design-aligned validation. Advanced: state space, dynamic factors, cointegration, break and spatial analyses, structured dependence resampling. Stationarity is an assumption for particular quantities or tools. A forecast procedure can model or adapt to nonstationarity and still require valid forward evaluation.

#### P06. Environments, overlap and shift

**Prerequisites** C01, C03–C05, P02 and P05 as applicable. **Routes** L01, D02/D03.

- **Observable changes.** *Choose the comparison law* (mixture, reference periods, version and eligibility) · *Marginal, joint and structural shift* (masks, association, subspaces, out-of-support levels) · *Coverage and positivity* (joint overlap, importance weights and extrapolation diagnostics).
- **Claims about transfer.** *Shift models* (covariate shift assumes a stable label relationship on common support; label shift assumes stable $P(X\mid Y)$; concept change concerns the conditional label law) · *What unlabeled comparisons can establish* (detectable drift, detector power, plausibility of stable mechanisms, unidentified risk) · *Environment stress tests* (target mixture, source effects, known label subsets and unseen regimes).

**Questions.** What changed and relative to which law? Did the feed, inclusion rule, latent process or effective prediction task change? Is the target region covered? Which data could separate a harmless input shift from a change worth intervention?

**Methods.** Core: aligned stratified comparisons, practical distances, variance-aware overlap checks and out-of-sample domain comparisons. Advanced: kernel and energy tests, weight diagnostics, assumption-dependent label and covariate shift approaches. D03 owns action and monitoring policy. An unlabeled two-sample test provides evidence about observed distributions; a risk claim needs task evidence or an identification strategy.

### Part III · Learning and representations

#### L01. Relevance, sufficiency and task risk

**Prerequisites** C01, C04–C05, P02. **Routes** L02, D01–D03.

- **Task and estimand.** *Risk and evaluation weights* (prediction and action losses, rare events, aggregate versus per-unit risk) · *Probability, ranking and calibration* (proper scores, decision thresholds, class prevalence and selectively observed labels) · *Unsupervised targets and external criteria* (distortion, stability under plausible perturbations, reproducibility, domain constraints and limits of proxy validation).
- **Relevance relative to an information set.** *Marginal and conditional relevance* (baseline sets, redundancy, parity and group interactions) · *Incremental Bayes risk and sufficiency* (discrete-target log-loss and conditional information, conditional means versus laws, restricted predictive dimension) · *Attribution and perturbation estimands* (fitted-model reliance, valid marginal or conditional perturbations, grouped ablation and value after refit).

**Questions.** What loss and unit define usefulness? Is evidence about an optimal predictor, a fixed fit, a refitted procedure or a change in available information? Are the weak gains actually important in certain strata? What if affected labels are selectively observed?

**Methods.** Core: conditional slices, proper scoring and calibration checks, and paired refit ablations through D02. Advanced: constrained dimension reduction and conditional relevance under support and model restrictions. For a finite-class target $Y$ and Bayes-optimal probabilities under log loss, the population reduction from including $W$ beyond baseline $Z$ is $I(Y;W\mid Z)$ in the log's units. For countably infinite targets the corresponding risk subtraction requires care about finiteness. The identity does not characterize other losses or the improvement of a fitted algorithm.

#### L02. Inductive bias, sample efficiency and optimization

**Prerequisites** L01, P03 and P04 as applicable. **Routes** L03, D01/D02.

- **Access through a model class.** *Representation and hypothesis space* (axis-aligned, additive, kernel, temporal and other inductive biases, symmetries and the effect of scale) · *Regularization in coordinates* (ridge with duplicate features, group penalties, rotations, sparsity and implicit bias) · *Learning with finite data* (approximation, estimation and optimization error as conceptual components, sample efficiency, capacity, resource constraints and empirical learning curves).
- **Mechanism checks.** *Optimizer versus information* (condition numbers, gradients, convergence and compute budgets) · *Equivalent performance and disagreement* (underspecification, seed and method variation, subgroup or stress risk) · *Fair representation comparisons* (hold information fixed and vary learner, transform, budget and training size deliberately).

**Questions.** Is the gain accessible under changing sample sizes and budgets? Is a feature useful because it expands available data, changes the model's effective hypothesis class, or improves the fit at a fixed budget? Which reasonable fits disagree where decisions matter?

**Methods.** Core: simple model families, paired comparison of maps and learners, convergence and learning-curve checks on admissible units, slice disagreement diagnostics. Advanced: task-specific generalization results, stability analyses and complexity estimates with explicit hypotheses. Use diagnostic mechanisms and experiments to distinguish changes in optimization from changes in final risk.

#### L03. Feature maps and the price of information

**Prerequisites** C01, L01/L02, P01/P03 for the chosen map and P05 for histories. **Routes** D01/D02 and method library.

- **Map contracts.** *Representation, fit state and symmetry* (fixed, trained and supervised maps, invertibility, invariance, equivariance, feature/label clocks, unseen values and extrapolation) · *Recoding and robustification* (scaling, clipping, monotone transforms, indicators, compositional/cyclic representation and shrinkage encodings) · *Construction and lifting* (basis expansions, interactions, aggregate and grouped features, causal histories, windows, ratios and valid joins).
- **Compression and learned maps.** *Projection and reconstruction* (PCA, random projections, whitening, factors, PLS, distortion and target-dependent loss) · *Embeddings and multimodal features* (pretraining overlap, pooling, data lineage, contrastive augmentation, frozen versus refit probes and model versions) · *Collection and feature reliability* (series and external sources, cost, latency, outages, group substitutes and scope of information brought in).

**Questions.** Which geometry, distinguishability or information does the map preserve relative to the task? How is state fitted and replayed? Does the map work under unseen categories, missing channels or a changed source? What signal could be lost and how much robustness or accessibility could be gained?

**Methods.** Core: document map, fit and serving state, counterexamples at domain boundaries and baseline learner. Compare raw, transformed and representative simple alternatives. Cross-fit training-row encodings that depend on $Y$ within each training split and respect group or time boundaries. Fit inference state from allowed training data. Advanced: random features, basis regularization, supervised and self-supervised representation learning. Research entries on disentanglement need an explicit symmetry-breaking assumption or external evidence. D01 owns the choice to acquire, retain or change a source.

### Part IV · Decisions and verification

#### D01. Choose a feature intervention

**Prerequisites** C01, C04–C05, the relevant P/L chapter. **Routes** D02 for validation, D03 for deployment.

- **Specify alternatives and costs.** *A claim-to-decision record* (estimand, contrast, evidence, model, mechanism and falsifier) · *Leave unchanged, measure, repair or transform* (stop/go threshold and plausible alternate causes) · *Selection, regularization and acquisition* (filters, wrappers, embedded methods, group alternatives, discovery versus risk vs. operational value).
- **Make the proposal testable.** *Assess what could be destroyed* (weak signal, access to rare cases, robustness to source loss and interpretability) · *Resource and failure accounting* (latency, memory, compute, reliability, collection cost and sensitivity) · *Plan a competing experiment* (paired loss, deployment slices, feasibility and practical significance).

**Questions.** Which decision changes if the claim is true? How would an alternate explanation change the preferred intervention? When would we retain the baseline, obtain evidence or abandon the idea? What would falsify the proposed mechanism?

**Methods.** Core: decision table, simple alternative and no-change baseline, paired comparison with an explicit threshold and downside constraints. Advanced: stability selection or knockoffs under validated assumptions for controlled discovery, Pareto analysis or sequential collection for cost-sensitive acquisition. Discovery control and predictive benefit require different evidence.

#### D02. Validation and comparative evidence

**Prerequisites** C01, C03–C05, L01–L02 and D01 for a decision. **Routes** D03 and case library.

- **Design and estimands.** *What risk is evaluated?* (risk for a fitted artifact versus expected risk of a training/tuning procedure at a specified sample volume and design) · *Match deployable splits* (new time, entity or environment, parent asset, gaps for overlaps, weighting and protected holdout) · *Selection and paired contrasts* (replay and fold-local discovery/fitting, tuning budgets, cross-fit and nested evaluation when needed).
- **Interpret evidence.** *Intervals and practical thresholds* (paired losses, cluster/block units, uncertainty of fixed-fit versus procedure comparisons, multiplicity of decisions and slices) · *Stress tests and replication* (availability, calibration, exploration log, independent periods, robustness and diagnostics that can fail) · *Decision language* (evidence for retention, meaningful degradation, equivalent within a declared margin, inconclusive and unidentified).

**Questions.** Does the study estimate the risk we promised at the prediction boundary? Were paired pipelines allowed the same search opportunity and inference information? How much evidence is there for advancement or degradation, and where are outcomes too sparse? Would the conclusion survive selection over multiple candidate graphs or features?

**Methods.** Core: protected evaluation or design-matched outer assessment, shared test units, paired effects and uncertainty, objective-aligned baselines, overlap checks and replay. Use cluster or time-block uncertainty only with a defensible dependence model and enough replication. Advanced: procedure-level risk uncertainty, external replication and sensitivity to train-size, origin and leakage assumptions. Independent-fold standard errors are generally inappropriate for overlapping resamples. A retrospective fixed-artifact study usually cannot identify risk under a changed decision policy.

#### D03. Deployment evidence and reassessment

**Prerequisites** C01, C04, P06 and D02. **Routes** C02 for source faults and D01 for decisions.

- **Serving and ongoing evidence.** *Training–serving equivalence* (schema and version, latency, permitted state, fallbacks, feed outage and rollback) · *Monitoring input and outcome* (eligibility, missingness, drift, delayed labels, subgroup calibration and uncertainty) · *Alert thresholds and repeated looks* (seasonal windows, instrument changes, power, false alarms and an owner for each action).
- **Changed data collection and decision policies.** *Feedback and selective labels* (when decisions affect outcomes or what is observed, logged support, audit design) · *Shadow and prospective evaluation* (available endpoints, value of experimentation, off-policy identification assumptions) · *Reassessment and decision provenance* (replay, field failure record, reevaluation conditions and evidence versions).

**Questions.** What mechanism could make training and serving disagree? Can the available labels establish the relevant deployment loss? Which actions can be evaluated retrospectively and which require a different collection or experimental design? What would trigger rollback or reopening a decision?

**Methods.** Core: point-in-time replay, monitoring with reference and owner, delayed-outcome cohorts, support and label-coverage checks. Advanced: sequential testing with explicit error budget and prospective or off-policy methods under credible identification. Shadow predictions can test computation and the outcomes observed under the current policy. They cannot generally reveal outcomes under a policy the system did not enact.

## Prerequisites and canonical ownership

The short route into any empirical decision is **C01 → C03/C04 → C05 → relevant P/L claim → D01 → D02 → D03**. C02 enters wherever record or measurement integrity matters. Reading order differs from project sequence. In a project, D02 supplies the protected comparison design at C01 before feature discovery, while its analysis comes later. D03 can open a new iteration by changing the C01 contract. Foundation prerequisite links form a directed acyclic graph. Cross-reference, application and decision links can point both ways.

| Topic with multiple legitimate viewpoints | Canonical owner and hand-off |
| --- | --- |
| Availability versus record integrity | C01 owns admissible information. C02 owns checking the record and source. P05 supplies clock and dependence properties. D02/D03 own replay in evaluation and serving. |
| Observation versus missingness inference | C03 owns observable sampling and masks. C04 owns unobserved mechanisms and identification. L03 owns how a pipeline uses masks or imputes, with a C04 link. |
| Covariance versus spectrum | P02 owns the joint-law estimand and common population. P03 owns decomposition, conditioning and spectrum. The method library owns eigensolver or shrinkage algorithms. L03 owns a projection candidate as a map. |
| Dependence versus target relevance | P02 owns definitions of information, conditional law and reconstructability. L01 owns Bayes risk, reliance and incremental task value. D01 owns the decision. |
| Latent property versus learned feature map | P04 owns latent identification and geometric claims. L03 owns the trained map, fit state and information. A factor-estimation card can support both. |
| Uncertainty versus design | C05 owns estimation, calibration and computational fidelity. D02 owns the evaluation estimand, split and decision evidence. |
| Drift versus monitoring | P06 owns what differs and what can be transported. D03 owns what gets monitored, when signals trigger action and what evidence supports policy changes. |

## Method library and specialist shelf

Method cards live outside the scientific hierarchy. Each card links to the property or estimand it serves and declares when to enter, when to abstain, what it costs, and the likely decision it can influence. Give a simple baseline and at least one case where a method fails.

| Collection | Initial cards | Eligibility and failure checks |
| --- | --- | --- |
| **M1 · Data and measurement** | As-of join/replay, lineage audit, design weights, eligible denominators, agreement and replicate-based uncertainty | Clock/version and ID coverage, common instrument scale, independence of replication, censoring semantics |
| **M2 · Sampling and inference** | Effect/interval with weights, cluster/block resampling, restricted permutation, search-calibrated nulls, multiplicity, bounds and sensitivity | Exchangeability or dependence-preserving null, independent unit counts, decision threshold, search replay and precision |
| **M3 · Marginal and joint estimates** | ECDF/quantiles and robust summaries, typed association, pairwise overlap audit, conditional regression, MI and kernel comparison | Sparse cells, common population, contamination/threshold sensitivity, estimator bias and feasible conditioning dimension |
| **M4 · Matrix and geometry** | QR/SVD, shrinkage covariance, subspace comparisons, neighbor and approximate-neighbor checks, local dimension | Shape and scale, PSD and missingness, residuals/eigengaps, approximation budget and neighborhood support |
| **M5 · Representation construction** | Imputation plus mask, smoothed category encodings, safe time aggregates, calibrated log-ratios, basis maps, compression/probe comparisons | Fold and availability checks, expected invariance, unseen levels, denominator and tail risk, map fit state and cost |
| **M6 · Comparison and monitoring** | Paired fixed-fit evaluation, procedure comparison, ranking/calibration/proper scores, drift effect sizes, label audits | Target population, empirical support and risk identification, outcome availability, correlated folds, predeclared thresholds and repeat testing |

**Specialist shelf.** Conditional independence with strong nuisance modelling, robust covariance when moment and contamination conditions permit it, matched spectral nulls, manifold and dimension methods, selective inference and controlled feature discovery are advanced. Partial information decomposition, broadly calibrated spectral edges for dependent heavy-tailed missing data, persistent topology as a model design signal, weakly identified transfer, and causal/semantic disentanglement are research entries. For each research entry state an estimand and practical decision, benchmark against a simpler tool, document disagreement or failure, and name a credible source. Maintain theory as a link or a brief result when it rarely changes a workflow.

## Decision worksheet and diagnostic routes

1. **Contract.** State decision owner, unit, timeline, eligible information, loss, deployment population, cost and comparator.
2. **Claim.** Name the observable property or target estimand, comparison data and identification assumptions. Separate estimates about recorded data, a population and a fitted pipeline.
3. **Reliability.** Provide effect, uncertainty, practical detection threshold, relevant denominators and independent units. Recheck bias, assumptions, computational fidelity and what was searched. Specify if the evidence is descriptive only.
4. **Interpretation.** Name competing causes, follow-up diagnostics and conditions making the finding immaterial. Record what the intervention could destroy or what can falsify the proposed mechanism.
5. **Hypothesis.** For the declared learner, task and resources, state an expected direction and minimum useful change in loss, cost or stability, with a guardrail against foreseeable damage.
6. **Experiment.** Compare admissible full pipelines or fixed artifacts as the estimand requires. Hold split, information, weights and search opportunity constant where possible. Record any differences and how they change the interpretation. Include a simple or no-change baseline, matched slices, negative controls when relevant, and a confirmation source where feasible.
7. **Decision.** Keep, reject, equivalently implement the cheaper option, defer for more evidence, or collect targeted information. Carry forward the actual risk limit, eligible regimes, monitor and point that would trigger reassessment.

For example, suppose the baseline-minus-candidate improvement has a declared minimum worthwhile value of $0.05$ in loss units. An interval of $[0.01,0.04]$ can support a positive but too small effect. An interval of $[-0.02,0.09]$ is inconclusive for the feature decision. An interval inside a prespecified equivalence margin can support selecting a cheaper procedure if the comparison design and important subgroup evidence support that claim. These distinctions depend on the chosen uncertainty procedure, decision costs and guardrails.

| Observation | Follow-up and an appropriate reason to retain the baseline | Conditional action and falsifiable comparison |
| --- | --- | --- |
| Strong association or low spectrum direction | Check encodings, common support, conditional usefulness and stability. Keep when substitutes protect against feed failures or measured gains are too uncertain. | Test ridge or grouped compression for stability while retaining low-variance contrasts. Compare a retuned baseline and assess subgroup, cost and outage failures. |
| Rare, heavy tails or changing field limits | Check original units, measurement integrity, independent counts, prevalence change and impact on action. Keep true extremes if correctly recorded and important. | Compare robust scaling, robust loss, calibration or source repair with matched tuning. Observe both central and tail risk. |
| Missingness predicts the label | Audit eligibility and policy, label observation and timing. Retain only if missingness is reproducible enough or the baseline handles it without material loss. | Compare mask use, partial scoring and a baseline without it. Stress an altered collection policy and measure relevant uncertainty in missing and newly eligible cases. |
| Higher-order effect emerges after screening | Compare to a null that repeats selection and check conditional support. Retain simpler model when the effect is not replicated or cells lack support. | Test a specific basis interaction versus a flexible and a main-effects alternative. Freeze search and check replicated gain at the intended unit. |
| More clusters, small estimated dimension or better reconstruction | Recheck geometry, source duplication, scale and relevance to the target. Leave unchanged when links to a task or unsupervised objective are absent. | Compare simple latent summaries, a learned map and the untouched representation. Test sample efficiency, fidelity, subgroup stability and downstream loss. |
| Large input drift or strong temporal association | Check version changes, seasonality, trends and comparison law. Avoid changing a model if impact is unestablished and current monitoring suffices. | Audit timing and labels. Compare reference versus compatible recalibration or forward-only lag candidates. Use independent periods and report unsupported deployment regions. |
| Model is faster or better calibrated with a transform | Check objective, equivalent penalties, fit convergence and slice-level threshold utility. Leave unchanged if gain costs needed coverage, fidelity or maintenance. | Pair compute-matched and converged comparisons as appropriate. Distinguish speed, calibrated probability gain and task decision benefit. |
| Feature is expensive but seemingly useful | Distinguish marginal reliance from acquisition value and policy effects. Keep when outages or new cohorts would otherwise lose useful support. | Compare refit with measured acquisition costs, outage stress and time-to-decision. Use a prospective design when acquisition influences labels. |

## Data-structure guides

A guide changes what needs to be documented, compared or measured in a particular regime. It links to existing properties and methods.

| Guide | Contract change, starting routes and required stress test |
| --- | --- |
| Cross-sectional regression and classification | Specify observation and decision unit, loss and weighting. Start C01/C03, P01–P03 and L01. Compare a simple regularized baseline, test calibration only where enough eligible outcomes exist, and check extrapolation or rare-class thresholds. |
| Macro forecasting and financial panels | Build an event, release and vintage clock with overlapping-window checks. Start C01/P05/P06 and D02. Evaluate forward at periods or independent blocks appropriate to shared shocks. Compare vintage-available features and document revised-label alternatives. |
| Panels, spatial and hierarchical data | Declare within vs. new group, spatial range and weighting. Start C03/P05. Check that resampling or holdout reflects relevant dependence and shared inputs, and separate within and between associations. |
| Sparse and high-cardinality tables | Declare zeros, missingness, exposure, embedding/encoding state and unseen-level scope. Start P01/P02, P03 and L03. Test source grouping for IDs, rare levels and sparse approximation error. |
| Small or measured scientific samples | Use metrology, replicates and independent units before nonlinear diagnostics. Start C02–C05. Report practically relevant sensitivity and distinguish no evidence from equivalence. |
| Large industrial pipelines | Use serving contract, multiple time clocks and compute budgets. Start C01/C02/C05/D03. Check approximate computation, logging policies, label delays, repeated looks, and fallback behavior under outages. |
| Embeddings and assets from text, images or signals | Declare parent groups, checkpoint/version, preprocessing and overlap. Start C01/C03, P04, L02/L03. Compare source-grouped held-out probes and controls for nuisance, pooling, window size and duplicate sources. |
| Unsupervised and weak labels | State distortion or external objective, allowed labels and preprocessing. Start P04/L01 and D02. Compare stability under a motivated perturbation and an independent criterion. Explicitly track what a proxy endpoint establishes. |
| Shifting or feedback-affected settings | Specify environment and active decision policy. Start C04/P06/D03. Check support, selective outcomes, delayed cohorts and whether an experiment is needed to assess a policy change. |

## Article system and evidence standards

Every page has a stable ID, title and synonyms, type, canonical claim owner, evidence needed, prerequisite links, applicable regimes, scope, maturity, sources and review metadata. Keep numeric examples tied to a fixture or known dataset version. A change in a theorem or source should update the owning page and leave dependent links usable.

| Page type | Required fields beyond the common metadata |
| --- | --- |
| Concept or theorem | Precise object and definitions, assumptions, result and proof sketch or primary proof, scope and a counterexample when assumptions are removed |
| Statistical property or estimand | Population and units, target and observation law, identification, invariance, relation to neighboring estimands, practical purpose and which methods estimate it |
| Estimator | Bias/variance and sample regime, assumptions and uncertainty, tune/fit scope, robustness, cost, approximation, verification on known truth and alternative |
| Hypothesis test | Null and alternatives, calibration and admissible exchangeability, statistic and computation, multiplicity, power at material effects and what significance can establish |
| Diagnostic procedure | Input and estimand, eligibility gate, relevant graphic, comparison, failure checks, result language, no-action case and escalation |
| Computational algorithm | Inputs and outputs, accuracy goal, stability and precision, time/memory, deterministic or seeded choices, residual or reference checks and failure handling |
| Feature intervention | Map or measurement contract, effect on information and geometry, fit/replay and edge cases, model mechanism, footprint, falsifier, experiment and retention criteria |
| Comparative method review | Shared estimand, study design and regime, aligned baselines and budgets, contrasting assumptions, trade-offs, failure cases and unresolved disagreement |
| Decision guide or case study | Trigger, contract, candidate explanations and interventions, experiments including baseline, threshold and uncertainty, outcomes, few canonical links and limitations |

Use typed links such as **prerequisite**, **defines**, **estimates**, **tests**, **intervenes on**, **validated by** and **case**. Keep a separate glossary for terms with incompatible definitions, such as effective rank, leakage, feature importance, independence and predictive information. Review a sample of question routes at each major addition. Require that scoped claims use maturity labels at claim level.

- **Mathematical result** supported by a proof and conditions. **Established methodology** supported by known assumptions and uncertainty or error control in the stated regime.
- **Empirically supported practice** backed by benchmarks or replications specified by population, design and alternatives. **Model-dependent heuristic** accompanied by a mechanism, competing explanation and test.
- **Emerging research** linked to original and competing evidence. **Speculative idea or open question** marked explicitly and tied to a decision or experiment that could clarify it.

## Case and benchmark plan

Every case shows its contract, a simple competing explanation, a claimed effect and an experiment result or reason for abstaining. Synthetic cases specify the generating mechanism and what is known; applied cases document uncertainty and avoid claims about an unobserved truth.

| Case | Core routes and acceptance check |
| --- | --- |
| Parity and interaction | P02/L01/D02. Show all pair marginals when parity is in $X$, then separate target XOR. Compare main effects and a permitted interaction using protected evidence. |
| Near-collinearity with low-variance signal | P03/L02/L03. Show that scaling, numerical conditioning, rank and target relevance give different results. Compare ridge, truncation and the low-variance contrast. Include duplicate-feature ridge as a related fixture. |
| Negative eigenvalue from pairwise complete data | C03/P02/P03. Use different pairs with correlations $+1,+1,-1$ and check incompatibility. Record whether a coherent covariance model is justified. |
| Selective labels or sensors | C03/C04/P06/D03. Specify two observation-compatible scenarios with different outcomes. Demonstrate when to bound risk or collect labels. |
| Wide noise and approximation | C05/P02/P03/P04. Measure extremes from a searched null and compare a faster computation to a trustworthy reference at decision-relevant accuracy. |
| Shift invisible in marginals | P06/D03. Preserve marginal laws and change joint correlation or the label relationship. Demonstrate which drift tests and outcome claims do and do not respond. |
| Optiver auction panel | C01/P05/L03/D02. Use the [feature profile](../docs/wiki/Feature-EDA.md) and [validation baseline](../docs/wiki/Validation-and-Baselines.md) to study phase-dependent price availability, source clocks, causally available lags, and a 60-second target. Compare on appropriate forward day groups. Reuse of the existing early-stopping holdout makes it development data for candidate selection. |
| Contrasting applied cases | Add a small measured sample, rare-event classifier and source-grouped embedding or unlabeled task. Check known/new-group targets, label availability, reliability near the decision threshold, and at least one failed intervention. |

## Priority and implementation roadmap

Prioritize by decision frequency and consequence, theoretical dependency, statistical reliability, data required, mathematical difficulty and computation. A method moves earlier when it solves a recurring problem in the first regimes. Ease of coding or mathematical novelty alone does not set priority.

| Work | Priority and value | Requirements and limits |
| --- | --- | --- |
| Availability, integrity, population and evaluation contracts | **Foundation.** Frequent and potentially decisive. Prerequisites for all empirical claims. | Usually low to moderate technical and compute cost. Requires reliable lineage and relevant clocks. Data repair may require source access. |
| Identification and reliability | **Foundation.** Prevents invalid advice on missingness, generalization and decisions. | Moderate statistical demand and variable cost. Needs enough independent replication, credible assumptions or bounds, and often external evidence. |
| Observed support, joint structure, basic spectrum and task experiments | **Foundation.** High decision frequency and theoretical value. | Can be cheap for scans and selected contrasts. Wide dense decompositions and repeated fitting can be costly. Sampling, overlap and bias matter separately. |
| Indexed processes, environments and operations | **Core for dependent or deployed data.** High practical impact where the design changes. | Requires comparable windows, groups, eligible outcomes and defensible dependence or shift assumptions. Support gaps can remain decisive. |
| Structured high-dimensional methods and learned maps | **Advanced.** Worthwhile when shrinkage, compression or approximate computation is actionable. | Moderate to high mathematical and compute demand. Needs design-specific validation, structure and accuracy relative to a cheaper baseline. |
| Conditional tests, topology and higher-order information | **Advanced or research.** Rarely first-line. | Stronger assumptions or high sample needs, costly comparisons and unstable results in sparse or heterogeneous data. Elevate only where a simpler decision path fails. |

1. **Establish the smallest usable reference.** Publish the question routes, glossary and C01/C04/C05/D01/D02 minimum pages. Record the common metadata and typed link conventions. Require one navigable example with a failed information boundary, one with unidentifiable risk, and one with an inconclusive performance contrast. Check that a reader can locate the appropriate next action.
2. **Build a complete vertical slice.** Write C02/C03, P01–P03 and the L chapters needed for three cases: parity, low-variance signal and the Optiver auction panel. Add P05 material needed for the panel. Publish method cards referenced by those cases with a decision threshold, simple alternative and failure example. Gate release on accurate prerequisites, reproducibility of known-truth examples and explicit fit boundaries.
3. **Generalize across data structures.** Add P04, P06 and D03 alongside one small measured, one source-grouped representation and one rare-event or delayed-label case. Compare assessment by regime rather than expanding every chapter uniformly. Review operational eligibility and identify any untested distribution or decision assumptions.
4. **Add advanced methods and maintain evidence.** Admit a method when it links to a decision, supplies a simple reference, documents a stress regime and has a credible source. Retest routes, dependencies and case expectations after changing canonical definitions. Schedule publication and maintenance outside this blueprint according to the actual wiki workflow.

## Reference strategy and starting bibliography

Cite the mathematical result, empirical context or identification assumptions that each source supports. Prefer primary papers or authoritative editions for results, books for background, surveys for competing definitions, and benchmarks with credible splits for practical guidance. Record alternate approaches when targets or assumptions differ. Generally base method recommendations on a simple comparison, appropriate uncertainty and relevant failure cases. Assign source-read and last-reviewed dates when maintaining actual wiki pages. Reference links below support the architecture's intended coverage, rather than constituting a systematic review.

| Area | Foundational and practical references | Advanced or limiting evidence |
| --- | --- | --- |
| Observation and measurement (C01–C03) | Gebru et al., [*Datasheets for Datasets*](https://doi.org/10.1145/3458723), for collection and intended uses. [JCGM measurement guides](https://www.bipm.org/en/web/guest/publications/guides) for uncertainty and metrology. Särndal, Swensson and Wretman, [*Model Assisted Survey Sampling*](https://link.springer.com/book/9780387406206), for design-based thinking and weights. | Bland and Altman, [*Statistical Methods for Assessing Agreement Between Two Methods of Clinical Measurement*](https://pubmed.ncbi.nlm.nih.gov/2868172/), for a concrete contrast between agreement and association. Carroll et al., [*Measurement Error in Nonlinear Models*](https://www.routledge.com/Measurement-Error-in-Nonlinear-Models-A-Modern-Perspective-Second/Carroll-Ruppert-Stefanski-Crainiceanu/p/book/9781584886334), for modelling measurement errors. |
| Identification and reliability (C04–C05) | Little and Rubin, [*Statistical Analysis with Missing Data*](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119482260). Manski, [*Partial Identification of Probability Distributions*](https://link.springer.com/book/10.1007/b97478). Hernán and Robins, [*Causal Inference: What If*](https://miguelhernan.org/whatifbook). Van der Vaart, [*Asymptotic Statistics*](https://www.cambridge.org/core/books/asymptotic-statistics/A3C7DAD3F7E66A1FA60E9C8FE132EE1D), for theory behind uncertainty and limits. | Benjamini and Hochberg, [*Controlling the False Discovery Rate*](https://rss.onlinelibrary.wiley.com/doi/10.1111/j.2517-6161.1995.tb02031.x), for a selection error criterion. Leeb and Pötscher, [*Can One Estimate the Unconditional Distribution of Post-Model-Selection Estimators?*](https://www.cambridge.org/core/journals/econometric-theory/article/abs/can-one-estimate-the-unconditional-distribution-of-postmodelselection-estimators/B7038B712BB500FCE2136532E11CA5D7), for limits of post-selection inference. |
| Distributions, association and information (P01–P02) | Tukey, [*Exploratory Data Analysis*](https://search.worldcat.org/title/exploratory-data-analysis/oclc/3058187). Huber and Ronchetti, [*Robust Statistics*](https://www.wiley.com/en-us/robust-statistics-2nd-edition-p-9780470129906). Cover and Thomas, [*Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X). Aitchison, [*The Statistical Analysis of Compositional Data*](https://rss.onlinelibrary.wiley.com/doi/pdfdirect/10.1111/j.2517-6161.1982.tb01195.x). | Székely, Rizzo and Bakirov, [*Measuring and Testing Dependence by Correlation of Distances*](https://arxiv.org/abs/0803.4101). Shah and Peters, [conditional independence testing](https://arxiv.org/abs/1804.07203). McAllester and Stratos, [limits on high-confidence distribution-free lower bounds for mutual information](https://proceedings.mlr.press/v108/mcallester20a). |
| Geometry, numerical methods and high dimension (P03–P04) | Golub and Van Loan, [*Matrix Computations*](https://www.press.jhu.edu/books/title/10678/matrix-computations). Wainwright, [*High-Dimensional Statistics*](https://www.cambridge.org/core/books/highdimensional-statistics/8A91ECEEC38F46DAB53E9FF8757C7A4E). Vershynin, [*High-Dimensional Probability*](https://www.math.uci.edu/~rvershyn/teaching/hdp/hdp.html). | Marchenko and Pastur, [spectra of random matrices under a specified regime](https://www.mathnet.ru/php/archive.phtml?jrnid=sm&option_lang=eng&paperid=4101&wshow=paper). Ledoit and Wolf, [shrinkage covariance](https://www.sciencedirect.com/science/article/pii/S0047259X03000964), and Bickel and Levina, [thresholding covariance](https://arxiv.org/abs/0901.3079), for different structural assumptions. Halko, Martinsson and Tropp, [randomized decompositions](https://epubs.siam.org/doi/10.1137/090771806). Levina and Bickel, [intrinsic dimension](https://proceedings.neurips.cc/paper/2004/hash/74934548253bcab8490ebd74afed7031-Abstract.html), and Wasserman, [topological data analysis survey](https://www.annualreviews.org/content/journals/10.1146/annurev-statistics-031017-100045). |
| Indexed data and shift (P05–P06) | Hamilton, [*Time Series Analysis*](https://press.princeton.edu/books/ebook/9780691218632/time-series-analysis-pdf). Wooldridge, [*Econometric Analysis of Cross Section and Panel Data*](https://mitpress.mit.edu/9780262232586/econometric-analysis-of-cross-section-and-panel-data/). Hyndman and Athanasopoulos, [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/), for practical evaluation. | Gretton et al., [kernel two-sample testing](https://www.jmlr.org/papers/v13/gretton12a.html). Rabanser, Günnemann and Lipton, [empirical comparisons of shift detectors](https://proceedings.neurips.cc/paper_files/paper/2019/hash/846c260d715e5b854ffad5f70a516c88-Abstract.html). Lipton, Wang and Smola, [identification and correction under modelled label shift](https://proceedings.mlr.press/v80/lipton18a.html). |
| Learning, loss and feature maps (L01–L03) | Hastie, Tibshirani and Friedman, [*The Elements of Statistical Learning*](https://link.springer.com/book/10.1007/978-0-387-84858-7). Shalev-Shwartz and Ben-David, [*Understanding Machine Learning*](https://www.cambridge.org/core/books/understanding-machine-learning/3059695661405D25673058E43C8BE2A6). Gneiting and Raftery, [proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). | Bengio, Courville and Vincent, [representation learning review](https://pubmed.ncbi.nlm.nih.gov/23787338/). Locatello et al., [limits of unsupervised disentanglement](https://proceedings.mlr.press/v97/locatello19a.html). D’Amour et al., [underspecification and stress testing](https://jmlr.org/papers/volume23/20-1335/20-1335.pdf). |
| Selection, evaluation and deployment (D01–D03) | Guyon and Elisseeff, [feature selection survey](https://jmlr.org/papers/volume3/guyon03a/guyon03a.pdf). Cawley and Talbot, [model selection bias](https://www.jmlr.org/papers/v11/cawley10a.html). Roberts et al., [evaluation for structured sampling](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file). | Candès et al., [model-X knockoffs under feature distribution assumptions](https://rss.onlinelibrary.wiley.com/doi/full/10.1111/rssb.12265). Bengio and Grandvalet, [limits on unbiased k-fold CV variance estimation](https://jmlr.csail.mit.edu/papers/volume5/grandvalet04a/grandvalet04a.pdf). Perdomo et al., [performative prediction as a model of feedback](https://proceedings.mlr.press/v119/perdomo20a.html). Morris, White and Crowther, [simulation studies to evaluate statistical methods](https://arxiv.org/abs/1712.03198). |
