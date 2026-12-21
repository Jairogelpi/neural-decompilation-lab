# Certified Interventional Fidelity: Anytime-Valid, Adaptive Evaluation of Causal Claims in Mechanistic Interpretability

- **Citation:** Amir Asiaee (sole author; Department of Biostatistics, Vanderbilt University Medical Center). The arXiv comment says it was accepted at UAI 2026, the 42nd Conference on Uncertainty in Artificial Intelligence. The repo README cites it as PMLR 337, 2026. arXiv:2607.08349 [cs.LG], v1 submitted 9 Jul 2026. Version read: v1, the only version listed. Paper license: CC BY 4.0. URLs: https://arxiv.org/html/2607.08349 (read), https://arxiv.org/abs/2607.08349, code at https://github.com/AsiaeeLab/certified-interventional-fidelity
- **What was read:** The full HTML text end to end: abstract, §1–6, acknowledgements, reproducibility statement, references and Appendices A–G (related work, Table 4 method mapping, all proofs C.1–C.4, reporting checklist, Tables 5–7, adaptive study, coverage details). **Not read:** the figure images (Figs. 1–7). Only their captions and the numbers in the body text were used, so values read only off plots are **not verified**. The PDF was not compared with the HTML. I also read parts of the code repo: README, `requirements.txt`, `code/e2_gpt2_patching.py` in full, parts of `code/e1_certified_iia.py`, `code/cif.py` and `code/e4_coverage.py`, and `results/e2_completeness.csv`. The notebooks, `pruning.py`, `compile.py`, `iia.py`, `e3_sensitivity.py` and the `adaptive_study*` scripts were not read.

## Problem
Interventional interpretability evaluations (interchange interventions/IIA, activation and path patching, ablation, circuit completeness, compressed-vs-original comparisons) are usually reported as one point estimate. In practice people watch the runs, stop when results look good, adapt sampling toward suspected failures, and pick the best of many candidates. Point estimates and fixed-n intervals do not protect against this. The author says this makes it easy to "overstate fidelity, mis-rank methods, or miss rare but important failure modes" (§1). CIF is meant as a statistical layer that:
1. writes each reported metric as an explicit causal estimand;
2. attaches finite-sample, **anytime-valid** uncertainty to it, valid under peeking, data-dependent stopping, adaptive sampling and (partly) selection.

The paper says outright that CIF addresses **estimation**, not **identification** (§5).

## Method
**Setting.** The network is treated as a deterministic SCM $\mathcal{M}=(U,V,\mathcal{F})$ with $H_1=f_1(X),\ H_2=f_2(H_1),\ Y=f_3(H_2)$. Randomness comes only from sampling $X\sim\mathcal{D}$ and $I\sim\Pi$ (§2.1).

**Two claim classes** (§2.2–2.3):
- **Class I, abstraction/reduction fidelity.** A low-level model $\mathcal{M}_L$ and a candidate $\mathcal{M}_H$ are linked by a state map $\tau:\mathrm{States}(\mathcal{M}_L)\to\mathrm{States}(\mathcal{M}_H)$ and an intervention map $\omega:\mathcal{I}_H\to\mathcal{I}_L$. The aim is $\tau(\mathrm{State}(\mathcal{M}_L,X,\omega(I)))\approx\mathrm{State}(\mathcal{M}_H,X,I)$. The interchange example uses $I=(M,X')$ with $M_j\overset{iid}{\sim}\mathrm{Bernoulli}(p)$ and donor $X'\sim\mathcal{D}_{\text{donor}}$. Changing $p$ changes the claim being made.
- **Class II, component effect/recovery.** Clean/corrupted pair $X=(X_{\text{clean}},X_{\text{corr}})$, with $I=S$ the set of components restored from the clean run. $\Pi$ can be a point mass.

**Estimands** (§2.4):
- Fidelity: $Z=d(\text{Outcome}(\mathcal{M}_L,X,\omega(I)),\text{Outcome}(\mathcal{M}_H,X,I))\in[0,1]$ (Eq. 1). $R=\mathbb{E}_{\mathcal{D}\times\Pi}[Z]$, $F=1-R$.
- Recovery: $\Delta(I,X)=\mathrm{clip}_{[0,1]}\!\left(\frac{g_{\text{patch}}-g_{\text{corr}}}{g_{\text{clean}}-g_{\text{corr}}}\right)$, $\mu=\mathbb{E}[\Delta]$.
- Generic form: $\theta=\mathbb{E}_{(X,I)\sim\mathcal{D}\times\Pi}[Y(X,I)]$ with $Y\in[0,1]$.

**Four tasks** (§3): (P1) finite-sample uncertainty; (P2) sequential monitoring; (P3) adaptive failure-directed sampling; (P4) multiplicity and selection.

**Tools:**
- **Prop. 1, fixed-n Hoeffding.** $|\hat\theta_n-\theta|\le\sqrt{\log(2/\delta)/(2n)}$ with probability $\ge 1-\delta$. Planning: $n\ge\log(2/\delta)/(2\varepsilon^2)$.
- **Thm. 1, anytime Hoeffding CS by error spending.** $\delta_n=6\delta/(\pi^2n^2)$, $b_n=\sqrt{\log(2/\delta_n)/(2n)}$, giving $\mathbb{P}(\forall n:\theta\in[\hat\theta_n\pm b_n])\ge1-\delta$. Proof: a union bound over n (App. C.2). One-sided certification: certify $F\ge F_0$ when $1-U_n(R)\ge F_0$; certify $\mu\ge\mu_0$ when $L_n(\mu)\ge\mu_0$.
- **Adaptive sampling (§3.3).** Mixture proposal $q_t=(1-\alpha)\Pi+\alpha\tilde q_t$, with $\tilde q_t$ depending only on past history. Weights satisfy $w_t=\Pi(I_t)/q_t(I_t)\le 1/(1-\alpha)=W_{\max}$. Horvitz–Thompson estimator $\hat\theta^{IS}_n=n^{-1}\sum w_tY_t$.
  - **Lemma 1:** the estimator is unbiased, and $M_n=\sum(w_tY_t-\theta)$ is a martingale.
  - **Thm. 2:** $b^{IS}_n=W_{\max}\sqrt{\log(2/\delta_n)/(2n)}$, proved by Hoeffding–Azuma plus a union bound.
  - Assumptions: $Y_t\in[0,1]$, $w_t\le W_{\max}$, $X_t$ i.i.d. from $\mathcal{D}$, $q_t$ measurable with respect to $\mathcal{H}_{t-1}$, full support where $\Pi>0$.
- **Betting CS (§3.4; Waudby-Smith & Ramdas 2024).** Capital $K_n(m)=\prod_t(1+\lambda_t(B_t-m))$ (Eq. 2). Ville's inequality gives $C_n=\{m:K_n(m)<1/\delta\}$. Bets follow Online Newton Step: $\lambda_{n+1}=\mathrm{clip}_{[-c,c]}(\lambda_n+\eta g_n/A_n)$, $g_n=\frac{B_n-m}{1+\lambda_n(B_n-m)}$, $A_n=A_{n-1}+g_n^2$, $\lambda_1=0$, $A_0=1$, $\eta=2/(2-\log3)$, $c=1/2$. Interval endpoints come from bisection, costing $O(n)$ per candidate $m$. The importance-weighted version uses $B_t=w_tY_t/W_{\max}$ and rescales afterwards.
- **Paired comparison (§3.5).** $D_t=Y^{(1)}_t-Y^{(2)}_t\in[-1,1]$ on shared $(X_t,I_t)$, run through the same CS after rescaling.
- **Multiplicity (§3.6).** Bonferroni $\delta/K$, sequential "peeling", or e-value FDR (Wang & Ramdas 2022). Only Bonferroni is recommended in the experiments.
- **Algorithms.** Alg. 1 is the adaptive two-sided loop with Hoeffding-IS radius, stopping when $b^{IS}_n\le\varepsilon$. Alg. 2 is one-sided certify / not-certified when the budget runs out. App. D gives a 4-item reporting checklist.

**Computational cost.**
- One model evaluation per sample. Hoeffding costs O(1) per update.
- The betting CS as written costs O(n) per candidate m × bisection steps. In `cif.py` the full ONS pass is recomputed per query, so querying at every step is O(n²) overall. This is my reading of the code; the paper gives no wall-clock numbers.

## Experimental setup
- **E1 (MNIST, §4.1).**
  - Model: MLP 784→512→512→10, >98% test accuracy, after Asiaee 2026.
  - Abstractions at hidden layer 2, four methods: hard structured pruning ("zeroing coordinates" and removing downstream columns); soft affine mechanism replacement compiled into a smaller dense net; variance-based pruning; random pruning.
  - Sizes: k ∈ {64,128,256} in the main text, plus {32,384,512} in App. E.
  - Interventions: interchange interventions with Bernoulli(p) swap masks, p=0.5 (Table 1) and p=0.1 (Table 2). E3 also uses p ∈ {0.05,0.2}.
  - Score: 0–1 disagreement (so F = IIA). Clipped KL and clipped L2 appear in E3.
  - Adaptive proposal: static $\tilde q(j)\propto\|W_{:,j}\|_2$, α=0.3.
  - From the code: (x, x′) pairs are drawn from the MNIST test set, pruning scores come from 2,000 training images, and one model seed (0) and one IIA sampling seed (42) are used for the main tables.
- **E2 (GPT-2 Small IOI, §4.2).**
  - Score: logit difference IO − S. Head outputs are patched from clean into corrupted runs, using clipped recovery Δ.
  - The paper says circuits from ACDC, attribution patching, AtP* and the hand-identified Wang et al. circuit were evaluated. Table 3 lists only circuits of 3/7/9/11/13 heads.
  - From the code: these are nested hand-picked groups (name movers → S-inhibition → duplicate-token → induction → previous-token). Patching hooks `blocks.L.attn.hook_result` at all positions. There are 200 prompts from one template; the corruption swaps the IO name for a third name. Per-prompt Δ is computed once, and the 2,000 "samples" are drawn with replacement from those 200 values. Seed 0, δ=0.05, α=0.3. The adaptive proposal favors prompts with low Δ.
- **E3 (§4.3).** Sensitivity to swap probability p and to the discrepancy metric. The setup also promises "different corruption baselines (for patching)", but no such results are reported. Which model/abstraction E3 uses is not stated in the text (**not verified**).
- **E4 (§4.4, App. G).** Coverage check: 500 runs × 3 protocols (i.i.d., adaptive α=0.3, aggressive peeking every 10 samples that stops at the first exclusion of a pre-specified value) × 1−δ ∈ {0.99,0.95,0.90}. n=2,000 per run. True R comes from 10⁵ Monte Carlo samples. From the code, a single abstraction is used: variance-based pruning, k=256.
- **App. F.** Matched comparison of i.i.d. vs static vs history-updated proposals ($\tilde q_t(j)\propto(s_j+1)/(n_j+2)$, refit every 100 samples) over 5 seeds in two regimes. α-sweep over {0,0.1,0.2,0.3,0.5,0.7} with 3 seeds per point.
- **Baselines.** Hoeffding CS vs betting CS, and i.i.d. vs adaptive sampling. There is no comparison with fixed-n CLT/bootstrap intervals, exact binomial CSs, empirical-Bernstein CSs, or Shi et al. (2024) circuit hypothesis tests.
- **Compute.** Hardware and runtime are not reported. The README says a GPU "helps for E2 but nothing requires one".

## Main results
- **Table 1** (p=0.5, n=5,000, Hoeffding CS, 95%, half-width 0.046): no non-identity abstraction certifies F ≥ 0.90.
  - Hard pruning: F̂ ≈ 0.104–0.105 at every k.
  - Soft: 0.462 / 0.483 / 0.559 (k = 64/128/256).
  - Variance-based: 0.364 / 0.493 / 0.689.
  - Random: 0.278 / 0.401 / 0.521.
  - I checked that the 0.046 half-width matches Thm. 1 at n=5,000.
- **Paired comparison, soft vs random, k=256** (§4.1): estimated difference −0.033, Hoeffding radius 0.067, betting radius 0.016.
- **Table 2** (p=0.1, i.i.d., 95%, n ≤ 10,000). Samples needed for F ≥ 0.90, Hoeffding vs betting:

  | Method | k | F̂ | Hoeffding | Betting | Speedup |
  |---|---|---|---|---|---|
  | Soft | 64 | 0.929 | not certified | 1,813 | ∞ |
  | Soft | 128 | 0.956 | 3,393 | 131 | 25.9× |
  | Soft | 256 | 0.984 | 1,219 | 93 | 13.1× |
  | Variance-based | 64 | 0.633 | not certified | not certified | — |
  | Variance-based | 128 | 0.917 | not certified | 4,725 | ∞ |
  | Variance-based | 256 | 0.990 | 1,141 | 64 | 17.8× |
  | Random | 256 | 0.954 | 3,549 | 249 | 14.3× |

  For F ≥ 0.95: soft k=256 needs 9,849 vs 342 (28.8×); variance-based k=256 needs 6,888 vs 252 (27.3×). Hard pruning never certifies.
- **Adaptive vs i.i.d. for certification** (§4.1): adaptive sampling about doubles the cost (variance-based k=256: 131 vs 64).
- **Table 3** (GPT-2 IOI, i.i.d., 95%, budget 2,000):
  - μ̂ ∈ [0.959, 0.972]. At n=2,000 the Hoeffding radius is ≈0.070 and the betting radius ≈0.005.
  - μ ≥ 0.90, Hoeffding / betting: 3 heads —/110; 7 heads —/118; 9 heads 1,973/104; 11 heads 1,954/104; 13 heads 1,875/102.
  - μ ≥ 0.95, betting only (Hoeffding never certifies): 840 / 1,545 / 413 / 369 / 357.
  - Fig. 4 text: betting lower bounds at n=2,000 run from 0.953 (7 heads) to 0.966 (13 heads).
- **E3** (Fig. 5, from the text):
  - At p ≤ 0.2 the three metrics overlap, with F̂ ∈ [0.94, 0.99] and CS width 0.067.
  - At p=0.5 the metrics separate: 0–1 gives F̂ = 0.674, clipped KL gives 0.578, and the CSs do not overlap ("gap ≈ 0.03").
- **E4 / Table 7:**
  - Hoeffding coverage is 1.000 in all 9 cells.
  - Betting coverage under aggressive peeking is 0.992 / 0.966 / 0.930 at nominal 0.99 / 0.95 / 0.90, with SD 0.004–0.011. All other betting cells are 0.996–1.000.
- **Table 5 (App. E):**
  - k=32: no method certifies; F̂ < 0.83 (soft 0.824, hard 0.102, variance-based 0.494, random 0.196).
  - k=384 (Hoeffding / betting samples): soft 0.989, F ≥ 0.90 at 1,081 / 93 and F ≥ 0.95 at 6,746 / 233. Variance-based 0.997, 933 / 64 and 4,973 / 125. Random 0.988, 1,081 / 64 and 7,239 / 228. Hard pruning 0.101, never certifies.
  - Identity (k=512): 889 / 64 and 4,172 / 125.
- **Table 6 (App. F, 5 seeds, median and IQR):**
  - Exclusion of F < 0.70: i.i.d. 88 (86–150), static 201 (151–219), history 118 (101–129).
  - Certification of F ≥ 0.90: i.i.d. 1,217 (763–3,263), static 1,708 (1,501–3,007), history 3,800 (806–4,031).
- **α-sweep (Fig. 7 text):**
  - F₀ = 0.90 medians: 64, 96, 101, 121, 156, 255.
  - F₀ = 0.95 medians: 223, 190, 199, 240, 328, 575.
  - At α=0.7 (W_max = 3.33), certifying F ≥ 0.95 is 2.6× slower than i.i.d.
- **Headline claim:** betting cuts certification cost by 10–30× (abstract and §6).

## Hypotheses and claims
| Claim | Evidence | Status as reported |
|---|---|---|
| Interventional metrics (IIA, patching, scrubbing, completeness, ablation) can be written as bounded means over D×Π | §2.4, Table 4 mapping | Supported (conceptual) |
| Hoeffding CS is valid under monitoring and stopping | Thm. 1 proof; E4 coverage 1.000 | Supported |
| Mixture importance sampling keeps the target estimand under adaptive proposals | Lemma 1, Thm. 2; App. F: all samplers converge to the same F̂ | Supported |
| Betting CS cuts certification cost by 10–30× vs Hoeffding | Tables 2, 3, 5; Fig. 2 | Supported (one MLP, one GPT-2 setup) |
| Betting CS keeps nominal coverage | Table 7: 0.930–1.000, all ≥ nominal | Supported empirically (one abstraction, 500 runs); the betting construction cites prior theory |
| High-fidelity abstractions are certifiable under strong swaps (p=0.5, F ≥ 0.90) | Table 1 | **Falsified / negative result:** none certify |
| Adaptive sampling speeds up certification | §4.1 (131 vs 64), Table 6, α-sweep | **Falsified:** adaptive is slower for certification |
| Adaptive (history) proposals help find failures | Table 6 exclusion | Partly supported: beats static on every seed; ties/mixed vs i.i.d. (wins 3/5 seeds; median 118 vs 88) |
| Direction-dependence (adaptive helps exclusion, hurts certification) has a theoretical basis | — | Not tested formally: "we do not have a formal result" (App. F) |
| Metric choice does not matter under mild interventions but does under strong ones | E3, Fig. 5 | Supported (one setup) |
| CIF shows when apparent method differences are not statistically supported | Paired soft vs random: −0.033, Hoeffding radius 0.067 | Supported for Hoeffding only. With betting (radius 0.016) the difference would be significant; the paper does not spell this out |
| IOI recovery has diminishing returns past the core name-mover heads | Fig. 4, lower bounds 0.953–0.966 | Stated as "suggesting"; inconclusive (no multiplicity correction, nested circuits) |
| Circuits from ACDC / attribution patching / AtP* are certified | §4.2 text | Claimed, but no per-method results are reported; the code uses nested hand-picked head sets (**not verified**) |
| Sensitivity to the corruption baseline in patching | Promised in the E3 setup | Not tested / not reported |
| Bonferroni can be replaced with e-value FDR | §6 future work | Not tested |
| Extension to unbounded scores (sub-Gaussian / asymptotic CSs) | §5 | Not tested |

## Limitations stated by the authors
- Fidelity is defined only relative to the chosen Π; they recommend reporting a small family of Π (§5).
- The guarantees assume bounded scores, so unbounded ones must be clipped. They argue clipping is often acceptable because outliers can reflect out-of-distribution interventions (§5).
- CIF does not guarantee the metric captures mechanistic truth, and it solves estimation, not identification (§5).
- Hoeffding is conservative, and the W_max penalty can make adaptive sampling slower (§3.4, §6).
- Larger α inflates W_max and widens worst-case bounds (§3.3, App. F).
- Uncorrected post-selection intervals are optimistic. Bonferroni is lossy for hierarchical or per-component scans (§3.6, §6).
- There is no formal account of why adaptive sampling helps exclusion but hurts certification (App. F).
- Still open: multi-layer abstractions and richer attention interventions (§6).

## Limitations we identify
- **E2's estimand is a 200-prompt empirical pool, not the IOI distribution.** This is from the code. Each "sample" is a draw with replacement from 200 precomputed Δ values from one template. Calling the 2,000 samples "forward passes" overstates the actual compute (only 200 × 5 circuits patched runs). The CS covers the mean over those 200 prompts, not population generalization.
- **Claim–evidence gap in E2.** The text names ACDC, attribution patching and AtP* circuits, but Table 3 and the code show nested hand-picked head groups only (`acdc|AtP|attribution` appears nowhere in the E1/E2 scripts). Also, the "full 13-head circuit" is a subset of the Wang et al. IOI circuit, which I recall as larger (about 26 heads; **not verified** against that paper).
- **Hard pruning at chance level is unexplained.** F̂ ≈ 0.10, which is 1/10 on 10-class MNIST, at every k, including k=384 at p=0.1, where random pruning reaches 0.988. That pattern points to a degenerate τ/ω mapping or an implementation issue for this method, not a real fidelity result. The paper reports it without comment.
- **Speedups partly reflect near-degenerate scores.** At F̂ ≈ 0.99, betting stops at about 64 samples, the same as the identity abstraction (Table 5), so it is close to the floor set by δ. A 10–30× ratio over Hoeffding is expected on low-variance Bernoulli data and is partly a statement about Hoeffding's looseness. Fairer baselines (exact binomial CS, empirical-Bernstein CS, betting with a fixed λ) are missing.
- **One model seed and one sampling seed in the main tables.** There is no variability across trained models, abstraction refits or prompt sets. Stopping times for a single seed can vary a lot (App. F IQRs span 806–4,031).
- **E4 coverage is thin.** It covers one abstraction and one $R$, and the "true" R comes from 10⁵ MC samples, which have their own error. There is no stress test near the boundaries (R ≈ 0 or R ≈ 1, where `m` is clipped to [0.001, 0.999] in the code), no adversarial stopping, and no E2 coverage.
- **Small implementation risks** (my reading of `cif.py`):
  - The betting CS endpoints are found by bisection, which assumes the ONS capital is monotone in m on each side of the mean. That is not guaranteed for data-dependent bets.
  - The CS is not intersected over time, so it is valid but not monotone.
  - Certification times in E1/E2 come from a separate single-m sequential test, not from inverting the reported CS.

  None of these is shown to break validity, but none is checked either.
- **Clipping changes the estimand.** Clipping Δ to [0,1] drops over-recovery and negative effects. The denominator guard (g_clean − g_corr ≤ 1e-6 is set to 1e-6) turns some prompts into 0/1 values. The share of prompts affected is not reported.
- **Π as a point mass hides interactions.** In Class II, a fixed set S gives a certified number for that one intervention only. Nothing in CIF checks whether the decomposition into components is right: redundancy and synergy are invisible. This is the main gap for interaction recovery (see below).
- **Multiplicity is the weak point for discovery.** Only Bonferroni is used, and the "diminishing returns" claim compares five nested circuits without correction. Interaction scans over $2^n$ subsets are exactly where this matters.
- **Mostly i.i.d. comparisons.** There is no comparison with the closest statistical predecessors (Karampatziakis et al. 2021 off-policy CSs; Shi et al. 2024 circuit hypothesis tests) on the same data.
- **E3 is underspecified.** The model/abstraction is not named, Fig. 5 numbers are partly only in the plot, and the corruption-baseline arm is missing.

## Code and reproducibility
- **Repo:** https://github.com/AsiaeeLab/certified-interventional-fidelity. MIT license, created 2026-07-07, last push 2026-07-09.
- **Contents:**
  - `code/cif.py`: Hoeffding, IS, paired and betting trackers. The README says the API is `update(z, w=1)` plus `lcb`/`ucb`.
  - Scripts for E1–E4, the adaptive studies and plotting; `run_all.py`.
  - A cached MNIST checkpoint, `artifacts/mnist_mlp_seed0.pt`.
  - Two notebooks. The README says one runs on CPU in seconds on synthetic data and the other rebuilds tables from saved CSVs.
  - `results/*.csv` behind every table.
- **Dependencies:** torch ≥ 2.0, torchvision, transformer-lens ≥ 2.0, transformers, numpy/pandas/scipy/matplotlib/seaborn, einops. Versions are not pinned.
- **Caveat in E2:** if `transformer_lens` is missing, the script writes placeholder CSVs with zeros, though it does not overwrite existing ones. Reproducers should confirm the real run happened.
- **Reproduction needs:**
  - MNIST, which torchvision downloads automatically.
  - GPT-2 Small through TransformerLens.
  - E1/E3/E4 are CPU-feasible.
  - E2 is 200 prompts × (1 clean + 1 corrupted + 5 patched) forward passes, so it is also CPU-feasible.
  - Hardware and runtime are not reported. I did not run anything.

## Relevance to NDL-H001
**What CIF already covers for H001** ("recover relevant neural interactions with a reduced number of interventions, with explicit guarantees on recovery errors, and detect when the available evidence is insufficient"):
- **Error guarantees on the evaluation side.** CIF gives anytime-valid intervals for any bounded mean over D×Π, valid under peeking and adaptive sampling.
- **A clean "insufficient evidence" verdict.** "Not certified within budget" (Alg. 2) is exactly an operational form of "the available evidence is insufficient".
- **Sample-efficiency evidence.** Betting CSs certified claims in tens to hundreds of model evaluations (E1/E2), and adaptive sampling can be used without biasing the estimand.

**What it does not cover:**
- No interaction recovery at all. Every estimand is one scalar for one pre-declared claim, with no Möbius/Walsh–Hadamard coefficients, no sparsity, and no SPEX-style structure discovery.
- No guarantee about *which* components or interactions matter (identification). Selection is handled only by Bonferroni.
- No sample-complexity results that scale with the number of components n or the interaction order.

**How it could be combined.**
- A Walsh coefficient under uniform random masks is a bounded mean: $\hat f(S)=\mathbb{E}_{m}[f(m)\chi_S(m)]$, with f rescaled to a known range. So each recovered coefficient can be wrapped in a CIF CS.
- Recovery error then becomes a simultaneous CS over the selected set S, using Bonferroni or e-BH.
- Discovery (e.g., SPEX) and certification should use separate samples, to avoid the post-selection optimism the paper itself warns about.

**Counterexample from the NDL-INV-01 lesson.** In the 2-neuron OR table, the neuron-enabled output is f(0,0)=0, f(1,0)=f(0,1)=f(1,1)=10. Solving the lesson's polynomial gives $c_0=0,\ c_A=10,\ c_B=10,\ c_{AB}=-10$, i.e. redundancy.
- A CIF Class II evaluation with Π a point mass on "ablate A only", starting from the full network, would *certify* an effect of 0 for A (and likewise for B) with very few samples, because the score is deterministic.
- The certificate is statistically correct but misleading about importance.
- This shows that CIF's guarantee does not cover interaction structure. H001 needs Π over many masks, such as Bernoulli(½) over components, and estimands tied to coefficients.

**CPU-scale experiments a small lab could run:**
1. **Certified Walsh/Möbius recovery on toy nets.** Plant a sparse interaction structure (OR/AND/XOR gates plus noise) in small MLPs with n = 8–20 units. Estimate coefficients from random masks, wrap each in a betting CS with e-BH vs Bonferroni, and measure empirical simultaneous coverage, false-discovery rate and interventions-to-certify as functions of n and interaction order.
2. **Insufficient-evidence detection.** Build cases where the budget truly cannot resolve a coefficient: small $|c_S|$, high-order, or a dense spectrum. Check that the procedure returns "not certified" instead of a wrong sign. Report the rate of false certification.
3. **Selection effects.** Compare discover-then-certify on the same samples against sample splitting. Quantify how far coverage of the selected coefficients falls below nominal.
4. **Replicating and stress-testing CIF itself.** Rerun E1 across several model seeds and look into the chance-level hard-pruning result. Test betting-CS coverage near R ≈ 0/1 and under adversarial peeking. Compare against exact binomial and empirical-Bernstein CSs.
5. **E2 estimand check.** With GPT-2 Small on CPU, compare fresh prompts per draw from varied templates against the 200-prompt resampling pool. Check whether the certified μ and its stopping times change.
6. **Adaptive proposals for interactions.** Test whether a mixture proposal concentrated on candidate subsets (e.g., from a SPEX-like screen) helps *exclusion* of false interactions while hurting certification, as App. F found for fidelity.

---
I did not view the figure images, did not read `iia.py`, `pruning.py`, `compile.py`, `e3_sensitivity.py` or the notebooks, and did not run any code. My code-based critiques (the 200-prompt pool, nested hand-picked circuits, the unexplained chance-level hard pruning) come from reading the scripts and are worth confirming before you cite them.
