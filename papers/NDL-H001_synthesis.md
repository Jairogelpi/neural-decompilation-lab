# NDL-H001 — Synthesis of the 2026 state of the art

Date: 2026-12-21. Built from the 12 per-paper notes in [notes/](notes/), each produced by reading the full text (and, where noted, the code). Everything in this file is **our reading**; per-paper notes separate the authors' claims from our critique. Items marked *(to verify)* come from code reading only and have not been confirmed by running anything.

## 1. Map of the field

| Work | What it recovers | Interactions? | Guarantee type | Intervention cost | Ground truth used? | Code |
|------|------------------|---------------|----------------|-------------------|--------------------|------|
| [Epistatic Circuits](notes/epistatic-circuits.md) | Order ≤ 2 Walsh coefficients of head-coalition function | **Yes** (exhaustive for n ≤ 15, LASSO for n = 20, 144) | None (empirical r vs. a LASSO reference) | M ≈ 0.5–1 × k coalitions | Exhaustive 2^15 tables (not released) | MIT, tables missing |
| [SPEX](notes/spex.md) | Sparse Fourier interactions among input features | **Yes** (any order ≤ t) | Lemma for one noiseless bin only | ≈ C·2^b·t·log n, non-adaptive | **No** (surrogate R² only) | MIT, maintained in shapiq |
| [Certified Interventional Fidelity](notes/cif.md) | A scalar fidelity/recovery estimand of a *given* claim | No | **Anytime-valid confidence sequences**, valid under adaptive sampling | Tens–hundreds of evaluations | Coverage check only | MIT |
| [Certified Circuits](notes/certified-circuits.md) | Per-component in/out decisions | No (marginal per component) | Certified **stability** to dataset edits, with abstention | n₀ + n base-algorithm runs | **No** | Not released |
| [Formal MI](notes/formal-mi.md) | Circuit (component set) | Indirectly (blocking sets of size t) | **Deterministic worst-case** over continuous regions (verifier) | NP-hard queries; minutes–hours per circuit | Toy XOR / ReLU counterexamples | Not found |
| [What Can Activation Patching Establish?](notes/activation-patching-limits.md) | Which hypotheses a design can distinguish; pairwise transport contrast TC | **Yes** (pairwise TC, blind-space geometry) | Exact theorems on idealised slices; no certification | 2 extra readouts per state | Synthetic checks | MIT, preregistered |
| [Active Circuit Discovery](notes/active-circuit-discovery.md) | Top single features under budget B = 20 | No | None | B = 20 per prompt | No | MIT |
| [MechRL](notes/mechrl.md) | Edge-level circuit via RL pruning | Implicit only | None | ≈ 2.5k passes deploy; 6×10⁵ training | Canonical components | v2 code absent |
| [Are We Recovering Mechanisms?](notes/recovering-mechanisms.md) | (Evaluates objectives) | No | None | — | InterpBench + human circuits | Not found |
| [Variance Analysis](notes/variance-analysis.md) | (Evaluates stability of EAP-family circuits) | No | None | — | No | Not found |
| [MIB](notes/mib.md) | Benchmark: circuit + causal-variable localisation | No (first-order baselines only) | None (no CIs) | Big-O only | InterpBench (1 model) | Apache-2.0 |
| [Have Faith in Faithfulness](notes/have-faith.md) | EAP-IG edge scores | No | None | 2–5 passes | No | MIT (library) |

## 2. Findings that recur across papers

1. **The target depends on the intervention.** Zero vs. mean vs. resample vs. counterfactual ablation changes the recovered set and even the sign of interactions:
   - 32% of pairwise signs flip between zero and mean ablation (Epistatic Circuits).
   - Misranking rises from 18.0% (resample) to 41.2% (zero) (Are We Recovering Mechanisms?).
   - Counterfactual beats mean/OA ablation partly because evaluation also uses counterfactual (MIB).
   - Noise amplitude has a critical regime (Variance Analysis).

   ⇒ Any guarantee must be stated relative to a fixed (intervention distribution Π, metric).
2. **First-order evidence is structurally blind to interactions.**
   - Single-site designs leave 30–71% of a cubic hypothesis class unresolved for k = 2–5 sites (Activation Patching Limits, Prop. 3).
   - Greedy/binary-search pruning provably misses subset-minimality under a pairwise cancelling interaction (Formal MI, Prop. 3).
   - Exact single-edge patching scores *below random* on InterpBench (MIB).
   - Better score accuracy does not imply better circuits (Have Faith, App. F).
3. **Evaluation metrics are fragile.**
   - KL/LD/PD faithfulness misranks equal-size circuits (13.2–24.4% under resample) (Are We Recovering Mechanisms?).
   - Bootstrap Jaccard of EAP circuits is ≈ 0.56 (Variance Analysis).
   - Unbounded ratios reward overshoot (MIB CPR, Epistatic Circuits CPR).
4. **Uncertainty is almost never reported.** MIB, Have Faith, MechRL, SPEX, Formal MI and Epistatic Circuits report no confidence intervals on the recovered objects. Only CIF and Certified Circuits attach formal statistical statements, and neither is about interactions.
5. **Planted ground truth is rare.** Most methods are validated by surrogate R², overlap with hand-found circuits, or faithfulness — all of which the papers above show can mislead.
6. **"Interaction" depends on the basis.** Our INV-01 OR example, f = (0, 10, 10, 10):
   - Möbius basis: (c₀, c_A, c_B, c_AB) = (0, 10, 10, −10).
   - Fourier/Walsh basis: (7.5, −2.5, −2.5, −2.5).

   A function sparse in one basis can be dense in the other. Wide AND/OR gates exceed SPEX's degree assumption.

## 3. Hypotheses tested in the literature

### Falsified or not supported (as reported by the authors)

- Weight geometry predicts pairwise interaction coefficients — all CV R² ≤ 0 (Epistatic Circuits).
- Combining Walsh and activation-patching rankings improves faithfulness (Epistatic Circuits).
- Exact activation patching is the strongest circuit localiser (MIB).
- SAE / PCA features beat neurons as causal-variable units (MIB).
- EAP-IG works because it approximates patching scores better (Have Faith).
- High overlap with hand-found circuits implies faithfulness: 90% node recall still gives 0% faithfulness on IOI (Have Faith).
- Agreement across KL/LD/PD metrics guarantees a sound choice (Are We Recovering Mechanisms?).
- Misranking grows monotonically with edit size (Are We Recovering Mechanisms?).
- Different EAP variants converge to the same circuit (Variance Analysis).
- High-fidelity MNIST abstractions certify F ≥ 0.90 under strong swaps (CIF).
- Adaptive sampling speeds up certification — it slows it (CIF).
- A single-site cubic model predicts the transport contrast (Activation Patching Limits).
- Circuit-selected features are more steerable than random ones (Active Circuit Discovery).
- MechRL matches per-behaviour search on size and cost (MechRL).
- The original sparse WHT algorithm (Li et al. 2014) works on LLM value functions (SPEX).

### Supported

- Functional circuits carry 17–19% order-2 energy vs. 2% for random head sets, and order 3+ is small (Epistatic Circuits, GPT-2 small IOI).
- LASSO on order ≤ 2 Walsh features reproduces a LASSO reference with r ≈ 0.96 at M = 140 for 20 heads (Epistatic Circuits; the reference is itself LASSO).
- Anytime-valid betting confidence sequences keep nominal coverage and certify in tens to hundreds of samples (CIF).
- Context distortion contributes to misranking: 96/100 cases repaired by partial restoration (Are We Recovering Mechanisms?).
- Pairwise transport contrast is small on average on GPT-2 IOI head pairs — about 2.6% of the typical effect, but up to 17% per state (Activation Patching Limits, replicated on fresh templates).

### Open or not tested

- Sparse interaction recovery with certified error on the *support* (which interactions matter).
- Sparse recovery at n ≥ 30 components in practice; MLP/neuron components; models beyond GPT-2 small.
- Calibrated "insufficient evidence" detection for interaction recovery.

## 4. Reproducibility issues found while reading (to verify before citing)

Epistatic Circuits (see [notes](notes/epistatic-circuits.md)):

- The "EAP ρ = 0.58 / r = 0.73" headline matches the *activation-patching product* in the repo results. EAP's own value is ≈ 0.54.
- EAP and path-patching comparisons use LASSO estimates, not exhaustive coefficients.
- Recovery r mixes order-1 and order-2 coefficients. Order-1 coefficients dominate, so pairwise-only recovery is not reported.
- Phase-2 recovery is measured against a LASSO fit on the superset of the same coalitions.
- Possible last-position padding issue in `coalition_sweep.py` *(to verify)*.
- The path-patching implementation is not edge-specific *(to verify)*.
- The exhaustive coalition tables are not released.

Other papers:

- **CIF:** the GPT-2 experiment resamples from a fixed pool of 200 prompts; hard pruning sits at chance level (F ≈ 0.10) at every size, unexplained *(to verify)*.
- **Certified Circuits:** the in-distribution evaluation is in-sample, and no code has been released.
- **MechRL:** `f = 0.89` rows are reported as "matched f ≥ 0.9".
- **MIB:** several table cells look shifted.

## 5. Where NDL-H001 stands

| H001 v2 component | Already done by | Gap |
|-------------------|-----------------|-----|
| Recover interactions with few interventions | Epistatic Circuits (LASSO-Walsh), SPEX (sparse FFT) | Validated only against self-references or surrogate R²; no planted ground truth |
| Explicit guarantees on recovery error | CIF (scalar estimands), Formal MI (deterministic, local), Certified Circuits (stability) | **No guarantee on which interactions are recovered** (support / false discoveries) |
| Detect insufficient evidence | CIF ("not certified"), Certified Circuits (abstention), Activation Patching Limits (blind space, float floor) | Not available for interaction recovery |

**Candidate gap (refined): certified sparse interaction recovery.**

- **Procedure:** estimate order ≤ 2 Walsh/Möbius coefficients of the coalition function v(x) from random masks, and wrap each coefficient (a bounded mean E[v(m)·χ_S(m)]) in a simultaneous anytime-valid confidence sequence. Report three things:
  - (a) the certified support, with FWER/FDR control;
  - (b) the coefficients that remain uncertified ("insufficient evidence");
  - (c) a misspecification alarm for order-3+ leakage.
- **Guarantee scope:** all guarantees are stated relative to an explicit Π (ablation primitive) and metric.

**Originality is still not established.** Before implementing, check:

- ProxySPEX (arXiv 2505.17495).
- Shapley-interaction estimators with confidence intervals (e.g. KernelSHAP-IQ, SVARM-IQ in shapiq).
- Stability selection / knockoffs for sparse regression.
- Sparse Fourier / group-testing recovery with statistical guarantees.
- Multiple testing for support recovery, sequential support recovery, and simultaneous (anytime-valid) confidence sequences — outside mechanistic interpretability, where certifying the support of a sparse expansion may already be solved.

**Relevance threshold δ.** With finite samples, a coefficient that is exactly 0 cannot in general be told apart, with uniform guarantees, from one that is arbitrarily small. The certified support must therefore be defined as {S : |c_S| ≥ δ} for a δ fixed in advance, with coefficients in (0, δ) allowed to stay uncertified.

## 6. Proposed INV-01 experiments (CPU scale, in order)

0. **Separate mechanism interactions from metric-induced ones.** In the 2-4-1 network, masking hidden neuron i gives the logit z(m) = d + Σᵢ mᵢ hᵢ vᵢ (zero ablation; mean ablation is also additive), so z has **no** interactions. p(m) = σ(z(m)) does, purely through the output nonlinearity. Every algorithm is therefore run on a model ladder, and each result says which metric it uses:
   - additive model, linear output — negative control (no interactions in any metric);
   - additive model, sigmoid output — interactions induced by the output only;
   - several hidden layers — interactions computed by the network;
   - functions with a known spectrum — exact check of recovery;
   - GPT-2 small — validation on a real model.
1. **Exact baseline on our own network.** INV-00's 2-4-1 XOR network has n = 4 hidden neurons. Enumerate all 16 ablation configurations, compute the exact Möbius and Walsh spectra under zero and mean ablation, on both the logit and the probability, and compare.
2. **Planted ground truth.** Construct pseudo-Boolean functions and small MLPs with known sparse spectra: additive, AND, OR-redundant, XOR, order-3, dense small terms, and noise. Measure support recovery, coefficient error and false discoveries against the number of interventions for:
   - exhaustive enumeration;
   - centered Monte Carlo;
   - OLS;
   - LASSO-Walsh (Epistatic Circuits);
   - SPEX (shapiq).
3. **Reproduction.** Run Epistatic Circuits' exhaustive WHT on a GPT-2 small subset small enough for CPU (n = 10–12 heads, 1–4k coalitions). Report pairwise-only recovery, which the paper does not, and check the padding concern.
4. **Certification layer.** Add CIF-style betting confidence sequences per coefficient, with Bonferroni and e-BH. Measure empirical simultaneous coverage and false-certification rates on (2) and (3).
5. **Falsification criteria (fixed before running).** H001 v3 is rejected if any of the following holds:
   - Empirical coverage falls below nominal on planted functions.
   - The certified procedure needs no fewer interventions than exhaustive enumeration or centered MC at equal error.
   - A simple bootstrap on LASSO-Walsh gives equally valid support control.
