# JEPA theory for the Optiver closing auction

[Research hub](JEPA.md) · [Ten experiments](JEPA-Research-Plan.md) · [Forward evidence](JEPA-Experiments.md)

**A Joint-Embedding Predictive Architecture (JEPA) learns to predict a representation of a hidden observation from the visible context.** The hidden observation could be the next auction snapshot, the book of an unseen constituent, or the auction fields corresponding to a visible book. The experimenter chooses the prediction problem. That choice determines which regularities a good solution has an incentive to preserve.

For Optiver, there are three different questions.

1. **Predictability.** Can a model anticipate a future representation more accurately than simply carrying the present one forward?
2. **Accessibility.** Does the resulting state help a restricted model predict observable microstructure changes, beyond simple inputs and a random encoder?
3. **Decision value.** Does it lower forward error on stock returns relative to the index, given the models, inputs and costs we already have?

All three can have different answers. The [forward evidence](JEPA-Experiments.md) measures them separately.

## The object being predicted

Write $d$ for day, $i$ for stock, $k\in\{0,\ldots,54\}$ for the tick and $t=10k$ for seconds. $X_{d,k}$ is the observed cross-section, with a stock-availability mask and per-field missingness. A forecast for $i$ may use historical training data and

$$
\mathcal F_{d,k}=\sigma\{X_{d,j},\text{availability}_{d,j}:j\leq k\}.
$$

This assumes the **entire current batch** arrives before its predictions are requested. A feed delivering stocks asynchronously would require an as-of join and a new coverage experiment. We do not use intraday target revelations. Earlier dates' labels may enter separately documented historical features.

For a context mask $C$, target mask $B$ and tick offset $h$, define

$$
z_{i,k}=f_\theta(C X_{d,\leq k})_i,\qquad
u_{i,k+h}=e_\xi(B X_{d,k+h})_i,\qquad
\widehat u_{i,k+h}=g_\phi(z_{i,k},h).
$$

- **Context state $z$** summarizes available inputs. Pass this to a tree, a linear probe or the supervised head.
- **Target state $u$** is computed by a teacher from the withheld observation. Only training and retrospective evaluation may use a future $u$.
- **Prediction $\widehat u$** is a forecast of that state. It can be computed at $k$. Its error becomes observable only at $k+h$.
- **Supervised forecast $\widehat y$** comes from a separate readout. A latent coordinate has no intrinsic unit of basis points.

![Timing of latent predictions and surprise](assets/jepa/timing.png)

[Interactive timing diagram](assets/jepa/timing.html). At second 270, the 60-second forecast targets 330. An error feature available at 270 instead scores a prediction made at 210. Confusing these two errors leaks the future.

### Why train this way?

The [original proposal by LeCun](https://openreview.net/pdf?id=BZ5a1r-kVsf) frames compatibility through energy. One deterministic choice is

$$
E(C,B)=D^{-1}\Vert g_\phi(f_\theta(C),h)-e_\xi(B)\Vert_2^2.
$$

For fixed encoders, low energy means latent compatibility under that metric. Turning energy into a probability would require specifying a base measure, scale and normalization. Our model estimates none of those. High energy can arise from volatility, an unusual mask, a stale teacher, a phase change or a poor fit. It is neither a calibrated probability of an outlier nor evidence of trading profit.

[Assran et al., I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) use spatial context and withheld image regions. [V-JEPA](https://arxiv.org/abs/2404.08471) studies feature prediction in video. The transferable idea is to choose *what to hide* and *what representation to predict*. Future video frames and future stock returns have very different signal-to-noise ratios. Our implementation uses a single-snapshot teacher and a causal context network. It is a project-specific adaptation.

| Objective | What the learner must explain | Useful control or risk here |
|---|---|---|
| Supervised regression | A scalar relative return | Directly prices the decision, but provides little explicit structure about liquidity |
| Raw forecasting | Every chosen channel, in its supplied scale | Reveals if predicting the same future inputs directly suffices |
| Masked reconstruction | Hidden raw coordinates | Algebraic identities between WAP, quotes and depth can make the task trivial |
| Contrastive learning | Which pairs go together relative to negatives | Same-time peers may be informative positives even if treated as negatives |
| Latent prediction | Selected aspects of the withheld view, in learned coordinates | Can suppress nuisance variation or learn only a predictable clock |
| Multi-task supervision | A weighted combination of economic targets and the final label | Explicit priorities, potential gradient conflict, requires a loss-weight study |

## What minimizing latent loss buys

Condition on a fixed teacher, the training sample and the chosen mask. Let $U$ have finite second moments, $Z=f_\theta(C)$, and $m(Z)=\mathbb E[U\mid Z,h]$. For any square-integrable deterministic predictor $g$,

$$
\mathbb E\Vert U-g(Z,h)\Vert^2 =
\mathbb E\,\mathrm{tr}\{\mathrm{Cov}(U\mid Z,h)\}
+\mathbb E\Vert m(Z)-g(Z,h)\Vert^2.
$$

The cross term vanishes by conditional expectation. The first term is the uncertainty left **after these features and this mask**. The second is the error in learning the conditional mean. With an unrestricted predictor, replacing the best constant at a given horizon by the optimal predictor gains the trace of the covariance of that conditional mean. Joint learning also changes $U$ itself. A lower loss across different teachers can arise from changing scale or suppressing variation. Always use within-teacher controls and fixed external outcomes.

**A counterexample.** Suppose a persistent liquidity level $L$ has variance 100 and a transient signed innovation $S$ has variance 0.01. If the future state is dominated by $L$ but the return is determined by the sign of $S$, a representation retaining $L$ alone can excel at prediction in embedding space and be useless for direction. Conversely, a state might encode conditional risk. A symmetric mixture of a large rise and a large fall can have a conditional mean near zero. A point predictor can miss the two regimes. A distributional head, mixture model or quantile loss would target a different estimand.

For a frozen deterministic encoder, given the fitted parameters and identical information sets, $Y\to C\to Z$ forms a Markov chain. Therefore $I(Y;Z)\le I(Y;C)$. A probe appending $Z$ to a single snapshot can gain because it sees history, nonlinear transforms or learned shrinkage. To isolate what was learned, compare against a random encoder with the same history, raw lag features and direct raw forecasting. A forecast $\widehat U=g(Z,h)$ is itself a deterministic transformation of $Z$ at fixed $h$. It can change how easily a finite tree or shallow head reads the signal.

### Why the competition objective is different

Where the future WAP is observable, define

$$
r_{i,t}=10^4\left(\frac{\mathrm{WAP}_{i,t+60}}{\mathrm{WAP}_{i,t}}-1\right),\qquad y_{i,t}=r_{i,t}-r_{I,t}.
$$

The [synthetic index](Synthetic-Index-Weights.md) gives a useful approximation $r_I\approx w^\top r$. If $\mathbf{1}^\top w=1$, then $P=I-\mathbf1w^\top$ satisfies $P^2=P$ and $P\mathbf1=0$. A common return disappears under $P$. A representation dominated by that return may have little direct value for $y$. Common state can still modulate the response to a stock's own imbalance.

The population MAE minimizer is any conditional median of $Y$ given available information. The median of a difference need not equal the difference of medians. Likewise, rowwise medians need not sum to zero under $w$ even if every realized return vector does. Centering model outputs is an empirical protocol choice. Keep it identical across arms. Demeaning **teacher embeddings** across stocks, as in J09, is a separate operation with equal weights and a different object.

The supervised stage follows the [robust learning study](Outliers-and-Robust-Learning.md). For error $a$ in bp it uses

$$
\ell_\delta(a)=\begin{cases}
a^2/(2\delta)& |a|\leq\delta,\\
|a|-\delta/2& |a|>\delta ,
\end{cases}\qquad \delta=6.
$$

Its derivative clips $a/\delta$ at $\pm1$. The population first-order condition is a weighted conditional score equation. It generally differs from both the mean and median equations. Report unweighted MAE on every finite label in the original units.

## Why collapse is possible

If both encoders and the predictor output the same constant, the basic prediction error is zero. A less obvious failure uses only the clock, a stock fingerprint or the first availability of an indicative price. Layer normalization constrains channels within a token. Even identical tokens can have unit variance across their channels.

The pilot borrows a slowly changing target branch from the broader non-contrastive literature, including [BYOL](https://proceedings.neurips.cc/paper/2020/file/f3ada80d5c4ee70142b17b8192b2958e-Paper.pdf), and variance and covariance penalties inspired by [VICReg](https://arxiv.org/abs/2105.04906). It does not reproduce either paper's complete algorithm.

1. Initialize the teacher as a copy of the online **snapshot stem**. Detach target outputs. The convolution, graph and attention layers belong only to the context branch.
2. Minimize mean squared coordinate discrepancy over eligible pairs. For the multi-horizon task, normalize each horizon by its own count and average equally. Compute one batch per training day.
3. For a matrix $A$ of valid online states, let $S=(A-\bar A)^\top(A-\bar A)/N$. Add the following penalty once on stem tokens and once on final context states, using only visible cells.

$$
R(A)=\frac1D\sum_j [0.5-\sqrt{S_{jj}+10^{-4}}]_+
+\frac{0.02}D\sum_{j\ne l}S_{jl}^2.
$$

4. Update the teacher after each optimizer step by $\xi\leftarrow0.99\xi+0.01\theta_{\rm stem}$. Its initial weight after $m$ steps is $0.99^m$, a half-life of about 69 updates. This smoothing operates in optimizer time. It is unrelated to the auction's wall clock.

The penalties discourage constant or highly correlated channels. They do not guarantee a useful representation. Correlated stocks and overlapping ticks also make a day a much smaller source of independent evidence than 11,000 independent examples. [LeJEPA](https://arxiv.org/abs/2511.08544) motivates a separate distributional regularization experiment via SIGReg. Its theoretical assumptions should be reviewed before transferring claims to this dependent panel.

### A representation audit

For held-out context covariance with eigenvalues $\lambda_j$, set $p_j=\lambda_j/\sum_l\lambda_l$. Report

$$
r_{\rm eff}=\exp\left(-\sum_j p_j\log p_j\right),\quad
s_1=\max_j p_j,\quad
A_{\rm rms}=\sqrt{\sum_j\lambda_j}.
$$

Use zero for a numerically constant cloud. These are entropy rank of **covariance**, leading variance share and RMS centered norm. Also recompute after subtracting each stock and tick's training mean. A deterministic clock may disappear, while genuine intraday variation should remain. A high rank can be pure noise. An orthogonal coordinate rotation leaves these eigenvalues unchanged, yet changes which information axis-aligned tree splits can access. Individual channel names have no fixed economic meaning across fits.

For the same teacher compare prediction with a carry-forward state using

$$
S_{\rm carry}=1-\frac{\sum\Vert\widehat u_{i,k+6}-u_{i,k+6}\Vert^2}
{\sum\Vert u_{i,k}-u_{i,k+6}\Vert^2}.
$$

A positive score beats persistence. A tiny denominator makes this ratio unstable. Compare with shuffled stock identity at fixed time and report absolute errors. Each model has its own teacher. A shuffled task still retains market structure, so it is a deliberately difficult negative control.

## The structure of an auction matters

**Views.** The order book and indicative auction share information while reflecting different matching processes. Hiding a field alone can expose it through a derived ratio. J04 and J06 mask whole raw families across the day, including the original missingness flags. They alternate which family is visible. The mask changes the learned task, and the downstream encoder later receives both views. If the representation depends on seeing a particular artificial mask, transfer can fail.

**Peers.** For nonnegative edge strength $a_{ij}$ with $a_{ii}=0$ and available set $V$, define $p_i=\sum_{j\in V}a_{ij}h_j/\sum_{j\in V}a_{ij}$. Use a zero message on empty support. Removing a stock from its own adjacency row alone does not hide that stock from messages to other nodes. J02 removes hidden stocks from the whole sending set and their own temporal input. Graph construction is fitted on past co-movement. Absolute correlations discard direction and can group hedging relationships with aligned movements.

**Hierarchy.** Let $m$ be the equal-weight mean state. Then $h_i=m+(p_i-m)+(h_i-p_i)$. This is an accounting identity. The components need not be orthogonal, independent or causal factors. If their separate predictions improve on a direct latent prediction, possible explanations include easier optimization and extra gradient paths. A capacity-matched head and randomly rewired graph help distinguish these.

**Events.** The distribution of available near and far prices changes at second 300. Predicting that change can be solved partly by recognizing time. Compare the 300 target to a similarly shaped 240 target and to ordinary 60-second forecasting. The placebo changes both time and market state. Score the same pre-release origins for every arm and test availability-only inputs before attributing a difference to price discovery.

**Last minute.** At 480 the 60-second snapshot target is observed at 540. At 490 it would require 550. The last six origins lack that view, even when the competition supplies a label. Dropping them from final MAE would change the question. Their supervised forecasts are an explicit extrapolation test for the representation.

## Reading the evidence

| Observation | Defensible reading | Next discriminating test |
|---|---|---|
| Falling pretraining loss | Encoder and teacher increasingly agree on training pairs | Held-out carry skill and fixed external probes |
| Gain over a snapshot | A linear or tree readout used additional structure | Equal-history random, lag and raw-prediction controls |
| Good prediction of liquidity changes alone | A potentially useful market-state feature | Condition on current explicit pressure and spread |
| Gain over short supervision only | Extra optimization or scheduling may explain it | Equal-update and equal-time controls |
| A weak standalone forecast helps a blend | Its residual errors may be complementary | Same blend weight on the supervised counterpart |
| Error spikes at the reveal | The model may detect the phase transition | Compare within stock and tick with a past-move rule |
| Near-zero forward difference | The study has limited resolution | Quantify paired uncertainty, seed variability and economic cost |

[Tabular T-JEPA](https://arxiv.org/abs/2410.05016), [Joint Embeddings Go Temporal](https://arxiv.org/abs/2509.25449) and [LaT-PFN](https://arxiv.org/abs/2405.10093) offer different starting points for structured data and forecasting. A [recent forecasting evaluation by Feng et al.](https://arxiv.org/abs/2609.31680) reports mixed results across architectures for its chosen implementation. Treat these as research leads. None establishes an Optiver gain. The [research plan](JEPA-Research-Plan.md) specifies what would change our decision here.
