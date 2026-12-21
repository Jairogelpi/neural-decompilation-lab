# Active Circuit Discovery: A Multi-Action POMDP Agent for Causal Feature Identification in Transformer Attribution Graphs

- **Citation:** Sharath Sathish (BP International Limited), Mominul Ahsan and Majid Latifi (University of York). *Symmetry* 2026, 18(6), 1043. Peer-reviewed journal article (MDPI, open access), 39 pages, published 16 June 2026. https://doi.org/10.3390/sym18061043, https://www.mdpi.com/2073-8994/18/6/1043. Code: https://github.com/SharathSPhD/ActiveCIrcuitDiscovery
- **What was read:** The full MDPI HTML text, fetched 2026-12-21. This covered the abstract, Sections 1–7, Appendices A–D (including the full generative-model matrices in Appendix C) and the reference list. All tables (1–11 and A1) were read from the HTML table bodies. The figures (1–12) were not seen as images; only their captions and the text describing them were read. I did not open the PDF, the repository source code, the reviewer-response files or the raw JSON results. I only listed the repository's files and its licence metadata through the GitHub API.

## Problem
Automated circuit discovery either tests every edge (ACDC, O(E) interventions) or ranks candidates once from gradients (EAP, causal tracing, sparse feature circuits). Neither keeps a belief over which components matter, and neither adapts its search to a limited intervention budget. The paper asks a narrower question. Given a pruned attribution graph of transcoder features from Anthropic's `circuit-tracer`, which feature should be intervened on next, and how (ablate, patch or steer), to find causally important features within a fixed budget (B = 20)? The authors say explicitly that ACD is "an intervention-selection layer over existing attribution-graph tools". It is not a whole-circuit discovery method, and they claim no state of the art (Abstract, §1).

## Method
**Candidate extraction (§3.2, App. A).** `circuit-tracer` (EAP with transcoders) returns:
- the active features $(l_i, p_i, f_i)$ (layer, position, feature index);
- an adjacency matrix $W\in\mathbb{R}^{n\times n}$;
- the activations $a$.

The graph is pruned with node threshold 0.8 and edge threshold 0.98 (the `circuit-tracer` defaults). The normalised importance score is
$$\mathrm{imp}(i)=\frac{\sum_j|W_{ij}|+\sum_j|W_{ji}|}{\max_k\left(\sum_j|W_{kj}|+\sum_j|W_{jk}|\right)}\quad(2)$$
Candidates are up to 5 features per layer, 60 in total, sorted by influence.

**POMDP (§3.3, §4.7, App. C).** The agent is built with `pymdp`.
- **Hidden factors:**
  - importance $s_0\in\{$negligible, low, moderate, high$\}$;
  - layer role $s_1\in\{$early, middle, late$\}$ (the layers split into thirds);
  - causal influence $s_2\in\{$weak, moderate, strong$\}$.
  - That gives 36 joint states.
- **Observations:**
  - the KL bin, with edges $<10^{-4}$, $<10^{-3}$, $<10^{-2}$ and $\ge10^{-2}$;
  - the activation magnitude, in 4 bins;
  - graph connectivity (in-degree plus out-degree), in 3 bins.
- **Actions:**
  - ablation (set to 0);
  - activation patching (replace with a "mean-centred reference value");
  - steering (scale the activation by $m$).
- **B (importance factor):** tridiagonal and action-conditioned. The stay probability is 0.50 for ablation, 0.70 for patching and 0.90 for steering; the corner entries are 0.75/0.85/0.95. Factors 1 and 2 have identity transitions. The authors justify the values only by the entropy ordering $H(B_{abl})>H(B_{patch})>H(B_{steer})$ and say the exact numbers are "the simplest round numbers" that give that order (App. B).
- **C (preferences):** C(KL) = [0, 1, 3, 5], C(act) = [0, 0.5, 2, 4], C(conn) = [0, 1, 2].
- **D (priors):** importance [0.4, 0.3, 0.2, 0.1]; role uniform; causal influence [0.5, 0.3, 0.2].
- **A (likelihoods):** hand-specified tables (App. C). The Dirichlet prior is $a^{(m)}=10A^{(m)}$.

**Selection (§3.4).** The planning horizon is one step, and each policy is one (feature, action) pair:
$$G(i,a)=\underbrace{\mathbb{E}_q[\log q(s_\tau|\pi)-\log q(s_\tau|o_\tau,\pi)]}_{\text{epistemic}}+\underbrace{\mathbb{E}_q[\log p(o_\tau)-\log q(o_\tau|\pi)]}_{\text{pragmatic}},\quad (i^*,a^*)=\arg\min G$$
- Eq. 4 is a pure argmin, but §4.7 says selection is a softmax over −G with precision $\gamma=16$.
- Both state information gain and parameter information gain are switched on.
- The prior observation for each candidate is $\mathrm{discretise}(\mathrm{imp}(i)\times\kappa)$ with $\kappa=0.01$.

**Learning (§3.5).** After each observation the agent runs variational state inference, then updates the Dirichlet parameters: $pA_m(o_m,s_0,s_1,s_2)\mathrel{+}=\eta\, q(s_0)q(s_1)q(s_2)$ with $\eta=1$.

**Convergence (§3.6).** The agent stops when the rolling mean KL between successive beliefs falls below $\theta=0.01$. The paper does not say whether this rule was used in any experiment, because every run used the fixed B = 20.

**Effect metric (Eq. 9 vs App. D).** The effect of an intervention is the KL divergence between the clean and intervened next-token distributions at the final position. Eq. 9 writes $D_{KL}(\text{interv}\|\text{clean})$, but App. D says the implementation computes $D_{KL}(p_{clean}\|p_{interv})$, with $10^{-10}$ smoothing.

**Cost (§4.8, §5.4).**
- Building the attribution graph takes about 18 s on Gemma and 12 s on Llama.
- Each `feature_intervention` call takes about 0.03 s.
- About 40–60 s per prompt in total on one GPU.
- The oracle needs every candidate ablated in advance. No complexity analysis of the EFE step over 60 × 3 pairs is given.

## Experimental setup
- **Models:**
  - Gemma-2-2B (26 layers) with GemmaScope transcoders (`mwhanna/gemma-scope-transcoders`);
  - Llama-3.2-1B (16 layers) with `mntss/transcoder-Llama-3.2-1B`;
  - both run through `circuit-tracer` with the TransformerLens backend.
- **Tasks and prompts** (all listed in §4.3):
  - IOI: 5 prompts;
  - multi-step reasoning: 3 prompts;
  - feature steering: 5 concept prompts, 10 top features each, multipliers $m\in\{0,1.5,2,3,5,10\}$, with a matched control of 10 random lower-importance active features;
  - multi-domain: 5 domains × 2 prompts.
- **Baselines** (all B = 20):
  - ablation-only: Random (N = 10 trials, `numpy` seed 42), Greedy (imp), EAP ranking (direct attribution to the logit nodes, $\sum_{t\in L}|W_{t,i}|$), a heuristic Bandit (Eq. 12, with hand-built layer and locality priors, $\omega_e=2$), plain UCB1 over layers, and the ablation Oracle (top-B by true ablation KL);
  - action-matched: Greedy+steer, Bandit+steer, Random+steer, Random-action, and a multi-action oracle using $\max(KL^{abl},KL^{steer})$.
  - The authors note that patching to a zero reference is the same as ablation in this setup, so Random-action effectively chooses between ablation and steering.
- **Metrics:**
  - bounded oracle efficiency $\eta=\mathrm{CumKL}^{abl}_{agent}/\mathrm{CumKL}^{abl}_{oracle}\times100\%$ (Eq. 14, primary);
  - Relative Cumulative KL (RCK) for the multi-action agent (Eq. 15, can exceed 100%);
  - mean, median and IQR of KL;
  - the top-1 prediction-change rate.
- **Ablation type:** zero ablation of a single transcoder feature at its (l, p, f) coordinate. Patching uses a "mean-centred reference" that is effectively zero (§4.4). Effects are measured at the final token only.
- **Statistics:**
  - percentile bootstrap 95% CIs over prompts ($10^4$ resamples);
  - one-sided paired t-test plus an exact paired permutation test (primary) for H1;
  - a binomial test against 1% chance for H2a;
  - a Fisher exact test for H2b;
  - sensitivity runs: thresholds scaled ±20%, and one-at-a-time sweeps of γ ∈ {4, 16, 64}, η ∈ {0.5, 1, 2} and pragmatic weight ∈ {0.5, 1, 2};
  - a variant with 6 layer-role bins.
- **Seeds:** the agent is described as "deterministic given the same candidates". No seed variation of the agent is reported.
- **Compute:** NVIDIA DGX Spark (GB10, 128 GB unified memory, CUDA 12.8, aarch64). Colab T4 reproduction is claimed; float32 uses about 5 GB of VRAM and at least 8 GB is required.

## Main results
**IOI, ablation-only (Table 2).** Oracle-efficiency CIs are in brackets.

| Method | Gemma | Llama |
|---|---|---|
| EAP | 91.9% [82.1, 96.5] | 95.2% [87.0, 97.7] |
| POMDP-abl | 82.0% [73.8, 87.8] | 52.1% [17.4, 90.2] |
| Bandit | 74.4% | 88.2% |
| UCB | 73.7% | 55.2% [10.5, 92.7] |
| Greedy | 66.9% | 40.8% |
| Random | 57.1% | 48.4% |

- The oracle's mean KL is 0.000862 on Gemma and 0.009755 on Llama.
- POMDP-abl beats random by +43.5% relative on Gemma (permutation p = 0.031, n = 5) and by +7.8% on Llama (p = 0.41).

**Multi-action RCK (Table 3).**
- Gemma, IOI: POMDP 1255% [974, 1671]; Bandit+steer 1185%; Random+steer 888%; Greedy+steer 881%; Random-action 371%.
- Gemma, multi-step: POMDP 979%, below Bandit+steer (1209%) and Greedy+steer (1223%).
- Llama: POMDP 91% (IOI) and 34% (multi-step), against Bandit+steer at 1467% (IOI).
- Steering choices (§5.4): Gemma 94/100 steering and 1/100 patching; Llama 70/100 ablation and 28/100 steering.

**Steering dose–response (Table 4).** Top-1 prediction changes, circuit-selected vs control features, out of 50:
- At m = 10: Gemma 11 vs 8; Llama 9 vs 6.
- Mean KL at m = 10: Gemma 0.367 vs 0.086; Llama 0.232 vs 0.120.
- At m ≤ 1.5 there are 0 changes for both models.
- H2a: binomial p < 10⁻⁸. H2b: Fisher test not significant at m = 10 or pooled over m ≥ 2.

**Multi-step (Table 5).**
- Gemma: EAP 98.1%, Greedy 79.4%, Bandit 78.4%, POMDP-abl 73.0%, Random 56.2%.
- Llama: EAP 97.6%, Bandit 76.4%, Random 44.8%, POMDP-abl 9.3% [4.4, 55.9], Greedy 9.5%.
- With 6 layer-role bins, Llama POMDP-abl reaches 37.8%.
- Llama per-prompt POMDP-abl efficiency: 4.4%, 15.2% and 55.9%.

**Multi-domain (Table 6, Table 9 means).**
- Domain means: EAP 96.9 / 90.2 and POMDP-abl 87.4 / 79.9 (Gemma / Llama).
- POMDP-abl ranges over 77.6–94.0 on Gemma and 56.7–97.6 on Llama.
- Gemma Greedy gets 18.6% on mathematics.

**Threshold sensitivity (Table 7, Gemma IOI).**
- Activation thresholds ×0.8 → 86.2%; ×1.2 → 80.3%.
- KL thresholds ×1.2 → 82.0%; ×0.8 → 60.2%.

**Hyperparameter sensitivity (Table 8).**
- Gemma stays at 82.0% for all γ and η, and 81.9–82.0% across pragmatic weights.
- Llama stays at 52.1% except η = 0.5 (54.5%) and η = 2.0 (49.1%).

**Dynamics (§5.4).**
- The L1 drift of the A matrix falls from 1.03×10⁻³ to 5.0×10⁻⁴ on Gemma IOI.
- Belief entropy "tends to decrease" on average; no number is given in the text.
- About 12,600 active features per prompt on Gemma (≈2200 after pruning) and about 8000 on Llama (≈1600).
- Top IOI features sit in layers 24–25 (for example L25_P14_F4717, KL 0.0015–0.013).

## Hypotheses and claims
| Claim | Evidence | Status as reported by the authors |
|---|---|---|
| H1: POMDP-abl has higher cumulative KL than random at B = 20 | Gemma IOI +43.5%, p = 0.031 (n = 5); Llama IOI +7.8%, p = 0.41 | Supported on Gemma; not supported on Llama |
| H2a: steering changes top-1 above chance, in a dose-dependent way | 11/50 and 9/50 at m = 10; p < 10⁻⁸; 0 changes at m ≤ 1.5 | Supported |
| H2b: circuit-selected features are more steerable than random ones | 11 vs 8 and 9 vs 6; Fisher test not significant | Not supported (negative result) |
| H3: POMDP-abl reaches ≥ 50% bounded oracle efficiency | 82.0 / 73.0 (Gemma IOI / multi-step), 52.1 (Llama IOI), all domains; 9.3% on Llama multi-step | Supported except Llama multi-step, which fails |
| H4: Gemma findings replicate on Llama | Llama IOI barely above random; multi-step collapses; domains competitive | Partially supported |
| EFE selection beats EAP ranking | EAP is higher in every table | Not claimed; reported as not beaten |
| The multi-action agent recovers more structure (RCK > 100%) | Random+steer already 888%; Llama POMDP 91% | Authors reject this reading: steering-driven amplification |
| The coarse layer-role bins cause the Llama multi-step failure | 6 bins: 9.3% → 37.8% | Partially supported ("partial evidence") |
| Results are robust to hyperparameters and thresholds | Tables 7–8; KL ×0.8 drops to 60.2% | Supported for the ordering, not for the exact values |
| Circuit layer structure depends on the task (reasoning early, factual late) | Figs. 11–12, top-10 layer histograms | Reported as a finding; no statistical test |
| The A matrix converges online | L1 drift roughly halves (Fig. 9) | Supported (descriptive only) |

## Limitations stated by the authors
- Llama multi-step is the weakest case: the agent falls below random, and finer bins only partly fix it. Architecture-specific or learned layer groupings are needed (§6.6).
- Prompt sets are small (5 / 3 / 10); n ≥ 30 is called standard practice. Bootstrap CIs and permutation tests are used to compensate.
- Thresholds were calibrated on Gemma, and KL discretisation is the sensitive setting. Adaptive or quantile-based bins are proposed. No joint hyperparameter sweep was run.
- There is no direct ACDC comparison, because ACDC works on head/MLP edges, not on transcoder features under a per-feature budget.
- Interventions and the KL metric use only the final token position.
- Candidates are selected by graph importance, so the results measure efficiency inside a pre-pruned set. Another pruning threshold could change the absolute numbers.
- With one-step planning the agent cannot reason about complementary or synergistic intervention sequences.
- The preference model assumes high KL means causal importance, which may fail when there are spurious correlations.
- Large steering multipliers push activations off-distribution.

## Limitations we identify
- **Interactions are never measured.** Every intervention, and the oracle, is a single-feature ablation scored by single-feature KL. Cumulative KL is a sum of individual effects, so redundancy, synergy and higher-order interactions (Walsh–Hadamard terms) are invisible by design. "Circuit discovery" here really means ranking features by individual effect.
- **The oracle is weak and local.** It is the top 20 of only 60 pre-selected candidates, out of about 2200 pruned and about 12,600 active features. A high η means "matches the best 20 of 60 by single-feature KL". It says nothing about circuit faithfulness or completeness, and no faithfulness or completeness metric is reported.
- **Effect sizes are tiny.** Mean ablation KL on Gemma is about 10⁻³, so individual features barely change the output. The KL bins sit at the same scale, and κ = 0.01 is tuned to map importance onto them. That probably explains why tightening the KL thresholds by 20% drops η to 60.2%.
- **p = 0.031 is the floor for this test.** With n = 5 the smallest one-sided exact paired-permutation p-value is 1/32 ≈ 0.031. The reported value just means the agent beat random on all 5 prompts. Testing H1 across 4 settings and 2 models without multiplicity correction weakens it further.
- **The "belief" may not do the work.** Gemma efficiency is exactly 82.0% for γ from 4 to 64 and η from 0.5 to 2 (Table 8). That suggests the selection order is mostly fixed by the hand-set priors (D, A, C and imp × κ) rather than learned online. On Llama multi-step POMDP-abl (9.3%) tracks Greedy (9.5%), which fits a ranking driven by imp. An ablation of the agent itself (Dirichlet learning off, epistemic term off, a prior-only ranking) is missing, so the value of active inference is not isolated.
- **The A, B, C and D matrices are hand-designed.** The B values are justified only by an entropy ordering, so action choice is largely built in: steering is favoured because C rewards high KL and B_steer has low entropy. The 94/100 steering choices on Gemma are an artefact of the design, not an emergent discovery.
- **The method and its metrics are inconsistent in places.**
  - Eq. 9 and App. D give opposite KL directions.
  - Patching is described as "mean-centred" but is effectively zero, so it is the same as ablation. The 3-action space is really 2.
  - §5.5 attributes the Llama failure to early-layer features, while §6.6 attributes it to adjacent middle layers.
  - Random uses "N = 10 trials" but cites a single seed of 42.
- **There are no guarantees.** No error bounds, no sample-complexity analysis and no calibrated stopping rule are given. The convergence threshold θ = 0.01 is not linked to recovery error, and nothing detects insufficient evidence. The CIs span huge ranges; Llama IOI POMDP-abl is [17.4, 90.2].
- **The EAP baseline is very close to the oracle (92–98%).** That suggests this regime is easy for one-shot attribution, which leaves little room for adaptive selection to help. Settings where attribution and ablation disagree (non-linear or saturating effects) are not tested.
- **Key baselines are missing:**
  - a pure information-gain or Thompson-sampling selector;
  - ACDC at the feature level, or attribution-patching variants;
  - group or adaptive group testing;
  - budgets other than 20, so there is no efficiency-versus-B curve;
  - SPEX-style or Fourier interaction recovery.
- **Agent variance is unreported.** No variance across seeds or prompt sets is given for the agent. The steering control features are "lower-importance" ones, so the control is not matched on activation magnitude, which confounds H2b.
- **There is a possible conflict of interest.** The lead author is employed by BP. It is declared, and it is unrelated to the topic.

## Code and reproducibility
- **Repository:** https://github.com/SharathSPhD/ActiveCIrcuitDiscovery, MIT licence, created 2025-06-09, last push 2026-09-01.
- **Contents (from the file listing only; I did not read or run the code):**
  - `src/` (pomdp_agent, circuit_tracer_backend, benchmarks, run_real_experiments.py) and `tests/test_core.py`;
  - 3 notebooks;
  - `Dockerfile.amd64` and `Dockerfile.dgx-spark`, with compose files (the paper writes `Dockerfile.AMD64`; the repository uses lower case);
  - `results/*.json` per experiment, covering the hyperparameter and sensitivity runs, the fine-bins run, `generative_model.json`, `paper_stats.json` and pre-revision legacy results;
  - the paper sources and reviewer responses.
- **To reproduce:**
  - an NVIDIA GPU with at least 8 GB VRAM (a T4 should do);
  - Gemma-2-2B (Gemma licence) and Llama-3.2-1B (Meta licence, gated on Hugging Face), plus their transcoders;
  - `circuit-tracer` installed from git, `transformer-lens` and `pymdp`;
  - about 1 minute per prompt.
- **Not verified:** that the pinned `circuit-tracer` commit still builds, that the notebooks run end to end, and that the JSON results match the tables.
- It is not CPU-friendly as shipped, because attribution graphs for 2B models are costly. Re-analysing the released JSON results needs only a CPU.

## Relevance to NDL-H001
**What it covers.** It is a working example of budgeted, adaptive intervention selection (B = 20) on real LLM transcoder features, with an explicit Bayesian belief state and online updates of the likelihood. It also models its evaluation well:
- it compares bounded against unbounded metrics;
- it uses action-matched controls;
- it includes random-feature controls for steering;
- it reports negative results (H2b, Llama multi-step).

Its most useful lesson for us: a one-shot attribution ranking (EAP) already reaches 92–98% of the single-feature oracle, so any adaptive method must be tested against it.

**What it does not cover.**
- **Interactions:** it does not recover them; all effects are single-feature and additive.
- **Guarantees:** it gives no explicit bound on recovery error.
- **Insufficient evidence:** it has no detection mechanism. The belief-convergence rule is heuristic, and nothing flags when the posterior is unreliable, as on Llama multi-step where it confidently does worse than random.
- **Scaling of the intervention count:** it reports no budget–accuracy curve and no sample-complexity analysis.

**Counterexamples and small-lab experiments (CPU-scale).**
1. **Toy interaction circuits.** Build small MLPs or Boolean circuits with known XOR or AND interactions (pure pairwise or third-order terms with zero main effects; the 2-neuron OR example in INV-01 has $c_{AB}=-10$). Single-feature KL ranking of the ACD kind, and EAP, will miss or misrank the interacting units. That gives a direct counterexample to "single-feature selection recovers relevant structure". Compare a group-testing or sparse Walsh–Hadamard (SPEX-style) recovery under the same budget.
2. **Selector ablations.** On a small transformer (for example a 2-layer attention-only model or GPT-2 small via TransformerLens on CPU), re-implement the 60-candidate, B = 20 protocol. Compare pure imp-ranking, EFE without Dirichlet learning, EFE with learning, and Thompson sampling. This tests whether the "active" part adds anything beyond the priors (prompted by the invariance in Table 8).
3. **Budget curves with honest statistics.** Sweep B ∈ {5, 10, 20, 40}, use ≥ 30 prompts, and report the probability of exact top-k recovery. Add an "abstain" rule, for example a posterior credible interval on the rank, and measure its calibration: does it abstain on cases like Llama multi-step?
4. **Re-analysis of the released JSON (CPU only).** Recompute the per-prompt η and the permutation p-values. Check how many top-20 oracle features EAP and POMDP-abl share (Jaccard overlap), and test whether ablation KL is near-additive for the chosen features, which bears on whether interactions matter in this regime.
5. **Where attribution fails.** Build cases where linear attribution and true ablation disagree (saturating nonlinearities, cancelling paths). This is the regime in which an adaptive method could beat EAP. It is untested in the paper and the natural niche for NDL-H001.

---
Not done: I did not read the source code, open the PDF, view the figures as images, or check the JSON results against the tables. The quotes are short paraphrases or ones I checked against the HTML.
