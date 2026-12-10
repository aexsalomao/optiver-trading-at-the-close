# L03 · Feature maps and the price of information

[← Feature space wiki](Feature-Space.md) · [Glossary](Feature-Space-Glossary.md)

**Type and status** Feature intervention guide · Phase 2 draft. **Owner** L03, transformation, reconstruction and acquisition contracts. **Prerequisites** [C01](C01-Observation-Task-and-Information-Contracts.md), [L01](L01-Relevance-Sufficiency-and-Task-Risk.md), [L02](L02-Inductive-Bias-Sample-Efficiency-and-Optimization.md) and the relevant property chapter. **Evidence** Map definition, admissible inputs and fit state, and comparative predictions. **Applies to** Fixed, fitted and learned maps; histories and projections. **Reviewed** 2026-12-10.

Classify a feature map by what it needs and what it changes. Document the origin and availability of every input, any learned state, fallback on missing or unseen values, the output's scale, and the information the map retains or drops.

| Map | Claim to test | Case |
| --- | --- | --- |
| Add a product while keeping both inputs | The information stays available and the enlarged basis lets the learner express a useful interaction. The extra search or variance might still hurt in finite samples. | [Parity and XOR](Case-Parity-and-XOR.md) |
| Compress to the highest-variance components | The map preserves variance in the declared metric. Test task loss and protect small but relevant directions. | [Low-variance signal](Case-Low-Variance-Signal.md) |
| Construct a difference or ratio | Check units, scale, measurement noise, cancellation or small denominators. A useful recovered contrast can become unreliable at the resolution of the real instrument. | [Low-variance signal](Case-Low-Variance-Signal.md#decision-and-failure-mode) |
| Add a lag or cross-record summary | History can add information to the current-row view. The map must pass the availability boundary, key checks and explicit fallback policy. | [Optiver auction lag](Case-Optiver-Auction-Lag.md) |

Fit centering, scaling, projections and other learned state on the allowed training records. Apply those fitted values unchanged to protected evaluation. For supervised encodings, cross-fit training-row values where necessary and preserve the relevant group or time boundaries. For temporal maps, replay the history at each cutoff and investigate loss of coverage separately from signal. See [D01](D01-Choose-a-Feature-Intervention.md) for selecting alternatives and [D02](D02-Validation-and-Comparative-Evidence.md) for evaluating them.

**Reference** [*The Elements of Statistical Learning*](https://link.springer.com/book/10.1007/978-0-387-84858-7), for projections, feature maps and basis expansions.
