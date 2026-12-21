# Epistatic Circuits: Exhaustive Interaction Decomposition of Transformer Circuits
- **Citation:** Elliot Tower (sole author, ORCID 0000-0001-7004-8884), 2026. Preprint, not peer reviewed. The LaTeX uses the TMLR style and says it is built as both an anonymous TMLR submission and a named Zenodo/arXiv preprint. Whether it was actually submitted to TMLR is not verified. Zenodo record 21913332 (v1, published 2026-08-13, CC-BY-4.0, DOI 10.5281/zenodo.21913332, concept DOI 10.5281/zenodo.21913331); paper dated "08/2026". **Version read:** `paper/main.tex` at the GitHub HEAD commit `6e3d068` ("Add Zenodo DOIs to CITATION.cff"), plus the Zenodo metadata from the API. URLs: https://zenodo.org/records/21913332 and https://github.com/elliottower/epistatic-circuits
- **What was read:** All of `paper/main.tex`, which is a single flattened file with every section inlined. It has **no appendix** and **no related-work section**. I also read the full source of `src/walsh.py`, `src/walsh_discovery.py`, `src/coalition_sweep.py` and `src/circuits.py`, and these scripts: `modal_sparse_walsh_validation.py`, `modal_sparse_walsh_phase2.py`, `pareto_sparse_walsh.py`, `eap_walsh_correlation.py`, the CPR/CMD part of `modal_mib_faithfulness.py`, the path-patching hook code in `modal_path_patching_edges.py`, `v13_conditional_marginal.py`, and the relevant lines of `modal_c6_coalition_sweep.py` and `modal_ioi_resample_sweep.py`. I checked the committed result JSON/CSV files against the paper's numbers.
  - **Not read:** The Zenodo PDF and zip (480 KB and 810 KB). I did not download them, so I have **not checked whether v1 differs from the repo HEAD `main.tex`**. Also unread: `references.bib`, the figures, the weight-geometry scripts (`modal_primitive_specific_geometry*`, `ceiling_*`), the E11 activation-space scripts (the logit-projection paragraph), the ACDC/EAP discovery scripts, most `v13_*` scripts, the PREREG files, and the `experiments/` and `docs/` folders.
  - **Data:** The exhaustive coalition tables (`*.npz`) are gitignored and not in the repo.

## Problem
Circuit discovery methods (activation patching, EAP, ACDC) rank components by their individual importance. The circuits they produce are then read as if each component added its effect independently. The paper asks three questions:
1. How much non-additive (pairwise and higher-order) structure is there between attention heads in real GPT-2-small circuits?
2. Do common proxies (weight-space composition scores, EAP, path patching, MIB faithfulness) capture that structure?
3. Does the interaction structure tell us anything about mechanism?

The author frames this with the genetics analogy of epistasis: the joint effect of two perturbations differs from the sum of their separate effects. The paper argues that the 2025 SLALOM result (Leemann et al.: transformers cannot represent additive models over input tokens) does not settle the question for components, so it must be answered empirically.

## Method
**Coalition function.** For a circuit of $n$ heads, $v:\{0,1\}^n\to\mathbb{R}$ gives the mean logit difference (IO − S) over prompts when the heads with $x_i=1$ run normally and the others are ablated.

**Walsh–Hadamard decomposition (paper Eq. 1–2):**
$$v(x)=\sum_{S\subseteq[n]} w_S\,\chi_S(x),\quad \chi_S(x)=(-1)^{\sum_{i\in S}x_i},\qquad w_S=\frac{1}{2^n}\sum_x v(x)\chi_S(x).$$
- Order-1 terms $w_{\{i\}}$ are read as averaged marginal importance. Order-2 terms $w_{\{i,j\}}$ are read as the averaged deviation from additivity.
- Parseval's identity gives the "energy" per order. The reported fractions are of the **non-constant** energy, with order 0 removed.
- Implicit consequences, not stated in the paper:
  - In this ±1 basis, $w_{ij}$ equals ¼ of the averaged 0/1 double difference $v(11)-v(10)-v(01)+v(00)$.
  - Order-1 signs are inverted: a helpful head gets a negative $w_i$.

**Ablation primitives (§2.2):** zero, mean or resample, applied to `hook_z`.

**Sparse recovery (§3.1).**
- Sample $M$ random coalitions. Build $\Phi_{mc}=(-1)^{\mathrm{popcount}(c\,\&\,s)}$ restricted to the $k=n+\binom n2$ order-1 and order-2 index sets.
- Fit with LassoCV (5-fold), with OrthogonalMatchingPursuitCV (5-fold) as a second method, and with a Monte Carlo (MC) baseline $\hat w_S=M^{-1}\sum_c f(c)\chi_S(c)$.
- Stated sample-complexity brackets, with constants ignored: $O(k\log(N/k))\approx1400$ and $O(k\log k\log N)\approx13{,}000$ for $k=210$, $N=2^{20}$. The paper also cites a lower bound $\Omega(k\log k\log(N/k))$ (Blasiok et al. 2019).

**Other analyses.**
- **Complementation test (§4):** $M_{ij}=-w_{ij}$ is used as a signed "masking" matrix and fed to hierarchical clustering (silhouette-selected). The clusters are scored against the Wang et al. role labels with ARI.
- **Conditional marginal:** $\mathbb E_S[v(S\cup\{i\})-v(S)]$, computed separately over coalitions where all S-inhibition heads are kept and where all are removed.
- **Vector-valued interaction:** $\delta^{(\ell)}_{AB}=r_{\text{clean}}-r_A-r_B+r_{AB}$ (Eq. 4), which is projected onto the logit-difference direction.
- **MIB-style faithfulness (Eq. 3):** $f=(m(C)-m(\varnothing))/(m(N)-m(\varnothing))$, summarized by CPR (area under the faithfulness curve) and CMD (area between the curve and $f=1$).
- **Walsh node importance:** $|w_h|+\sum_j|w_{hj}|$.

**Cost.**
- Exhaustive: $2^n$ forward passes per circuit, each over all prompts. For $n=15$ that is 32,768 coalitions × 512 prompts; the README says about 5 GPU-hours per circuit per primitive.
- Sparse: $M$ passes. The paper claims about 500 for 30 heads and about 1,300 for 50 heads at $M/k\approx1$, a "ten-minute GPU job". Those are extrapolations, not runs.
- WHT on the full table: $O(n2^n)$.

**Code audit: how things are actually implemented.**
- **WHT (`src/walsh.py`).** Unnormalized in-place butterfly using $(-1)^{\langle x,y\rangle}$. Energy fractions do not depend on scale, so the missing normalization is harmless there. The validation scripts' `wht()` divides by $N$, which matches Eq. 2.
  - The module also has an exact Möbius transform, exact Shapley values, the pairwise Shapley interaction index, LOO epistasis and `interaction_fraction` ($1-$ order-1 share of non-constant energy).
- **LASSO basis, two conventions:**
  - `walsh_discovery.py` (the 144-head C5/C6 discovery) uses $\prod_{i\in S}(2x_i-1)$, so active = +1. This **flips the sign of every odd-order coefficient** relative to the paper's Eq. 1 and the popcount basis in the validation and phase-2 scripts. Order-2 signs agree; C5 ranks by $|w_i|$, so its ranking is unaffected.
  - It centers X and y, uses `LassoCV(cv=5, n_alphas=50)`, and has **no oracle k**.
  - The phase-1/phase-2 scripts use `LassoCV(alphas=logspace(-6,-1,20), cv=5, fit_intercept=True)` and `OMPCV(max_iter=min(k, M//2))`.
  - The model is restricted to order ≤ 2, so order-3+ energy is left unmodelled and acts as structured noise.
- **Ablation, 15-head zero/mean sweeps (`src/coalition_sweep.py`, used by `modal_c6_coalition_sweep.py` and others):**
  - Hooks **`attn.hook_result`** (per-head output in `d_model`, after $W_O$), **not `hook_z`** as §2.2 says.
  - Mean ablation uses a **single mean pooled over all prompts and all token positions**, padding positions included. It is not a per-position mean.
  - Prompts come from 8 templates. Name lists are overridden to 8×8 in the C6 wrapper, giving 512 prompts. Only one name order is used ("S and IO … S"), and S and IO names come from disjoint lists.
  - Logits are read at `logits[:, -1, :]` on a batch-padded token tensor. The 8 templates have different lengths. If TransformerLens right-pads, which I believe is its default, the metric for shorter prompts is read at a pad position. **Potential bug, not verified at runtime.** The resample-sweep scripts do track per-prompt `seq_lens`, which suggests the author handles this case elsewhere.
- **Ablation, 20-head and 144-head experiments (`modal_sparse_walsh_phase2.py`, `modal_mib_faithfulness.py`):**
  - Uses `hook_z` with a **per-position mean over 200 prompts**, and all 200 prompts come from **one template**.
  - The IO name is always from a female-name list and S always from a male-name list. That is a gender confound.
  - Single-head activation-patching scores also use `hook_z` mean ablation.
- **Resample (`modal_ioi_resample_sweep.py`, and `src/coalition_sweep.py` for its own resample mode):**
  - `coalition_sweep.py` draws a fresh random derangement **per coalition** (seed 42 overall). That adds sampling noise to each $v(x)$, so resample "exact" spectra are not deterministic functions of the coalition.
  - The IOI resample sweep uses `hook_z` with a mask/donor blend.
- **Metrics:**
  - Recovery quality is Pearson r over the **concatenated order-1 + order-2 vector** (`w_target = concat(w1, w2)` in phase 1; `w_best` over all 210 coefficients in phase 2). It is **not** r over the pairwise coefficients alone.
  - Top-10 recall uses |coefficient| over the same concatenated vector.
  - The MC baseline is uncentered: it does not subtract the mean of $f$.
  - CPR/CMD use a right-endpoint Riemann sum over 13 circuit sizes (k = 1…144). CPR is not clipped, so overshoot ($f>1$) **increases** CPR, while CMD uses $|1-f|$.
  - The conditional-marginal bootstrap uses an **unseeded** RNG (`default_rng()`), so the 1000/1000 and 878/1000 counts cannot be reproduced exactly.
- **Path patching (`modal_path_patching_edges.py`):**
  - Corrupts the sender's `hook_z` with its mean.
  - Freezes `hook_z` of every layer strictly between sender and receiver, and freezes MLP outputs from the sender's layer to the receiver's layer − 1.
  - In the receiver's layer, freezes every head except the receiver.
  - Layers **after** the receiver run freely, and the sender's corrupted output stays in the residual stream. So this quantity includes the sender's own direct path to the logits and paths through layers after the receiver. It is not limited to the S→R edge.

**Paper–code mismatches**

| Paper statement | What the code/results show |
|---|---|
| "EAP edge products… Spearman ρ = 0.58, Pearson r = 0.73" (§3.1, abstract, intro, discussion) | 0.5793 / 0.7333 are `walsh_vs_ap_product` in `phase2_summary.json`: the product of **single-head activation-patching** scores, not EAP. The EAP-specific file `eap_walsh_correlation.json` gives ρ = 0.539 (EAP-IG-inputs, 95% CI [0.37, 0.71]) and ρ = 0.534 (plain EAP), with Pearson 0.542 / 0.568, over 176 pairs. |
| §3.3 preamble: proxies are scored against exhaustive coefficients, "not the compressed reconstructions" | The EAP and path-patching comparisons use the 20-head circuit, whose coefficients are **LASSO estimates from M = 2000** random coalitions (`phase2_all_walsh_coefficients.json`). The `eap_walsh_correlation.py` docstring wrongly calls them "exhaustive-sweep" coefficients. |
| Phase 1: "r > 0.95 at M = 100 … across all fourteen circuits" | Committed `sparse_walsh_results.json`: 12 of 14 sweeps exceed 0.95. C6-mean = 0.937, C6-zero = 0.927; the mean is about 0.977. The 14 sweeps are 10 resample + 2 mean + 2 zero (IOI C6 and RTI C5), not a balanced set across primitives. |
| Phase 1: MC "required M > 2000 for r > 0.85" | For `c6_mean`, MC reaches r ≈ 0.90 at M = 500 in the committed results. |
| Phase 2: LASSO selects "roughly 50–80 nonzero coefficients at the threshold M" | `pareto_curve.json`: mean nnz = 112.8 at M = 140 (80.5 at M = 100). The M = 2000 reference has about 185 of 210 coefficients nonzero, which weakens "effective sparsity far below k". |
| Phase 2 recovery r is against ground truth (abstract: "LASSO recovers it") | The reference is LASSO on the **same 2000 coalitions** the subsamples are drawn from, so r = 1.00 at M = 2000 holds by construction. The caption does say "vs. M = 2000 reference". |
| §2.2: ablation on `hook_z`, mean "across prompts" | The 15-head zero/mean sweeps use `hook_result` with a mean pooled over prompts and positions (see above). |
| Table: M = 140 row alongside 10-trial rows | The M = 140 row comes from `pareto_sparse_walsh.py` (20 trials). The other rows come from the phase-2 run (10 trials). |
| Walsh discovery uses "12K" coalitions (`circuits.py`) or M = 12,500 (§3.5) | `RESULTS_SUMMARY.md` says 20K. Not resolved. |
| C2 head list | `circuits.py` C2_EAP and the hard-coded C2 in `walsh_discovery.py` are different head sets. |
| Limitations: "All results use GPT-2 small on IOI" | The paper itself reports six tasks (energy table) and RTI/greater-than in the weight-geometry analysis, so this limitation paragraph appears stale. |
| "CMD = 1 − CPR when faithfulness is monotone" | This identity holds when $f\le1$ everywhere, not when $f$ is monotone. Walsh's curve overshoots and is non-monotone (0.69 at k = 10, 0.58 at k = 14). |
| RTI = "reverse token identification" | The code says "Repeated Token Identification", and the related Zenodo record says "repeated token identification". |
| Complementation section: "the 15-head IOI circuit" | `v13_conditional_marginal.py` uses `data/c6_zero_v2_FRESH.npz`, i.e. the **C6 (epistasis-ranked) circuit under zero ablation**. Its S-inhibition set is L7H9, L8H6, L8H10 (L7H3 is not in C6). |

## Experimental setup
- **Model:** GPT-2 small through TransformerLens, all components being attention heads (144 heads). No MLPs or neurons.
- **Tasks:** IOI (main focus); also RTI, greater-than, induction, SVA and gendered pronoun for the energy table; IOI, RTI and greater-than for weight geometry.
- **Prompts:**
  - 15-head IOI sweeps: 512 synthetic prompts (8 templates × 8×8 names).
  - RTI: 302 or 512 prompts depending on primitive.
  - Greater-than: 1000 prompts. Induction: 500 (per the results summary).
  - 20-head and 144-head experiments: 200 single-template prompts, IO female / S male.
  - EAP: MIB's `mib-bench/ioi`, 200 examples, which is a different prompt distribution from the Walsh coefficients it is compared with.
- **Circuits:**
  - C2: EAP-IG top 15. C3: canonical 15-head subset of Wang et al. C4: random (seed 42). IC-15: mutual information. C5: LASSO-Walsh top 15 by |order 1| over 144 heads. C6: same fit, top 15 by order-2 energy. Weight-geometry C1. Plus known/ACDC/knockout/greedy circuits for the other tasks.
  - 20-head circuit: top 20 by single-head mean-ablation activation patching.
  - Circuit sizes in the energy table: 5, 7, 12, 15. The CSV has 60 rows, 12 of them random.
- **Baselines:** activation patching, EAP and EAP-IG (MIB reference implementation), path patching, OV/Q/K composition plus layer distance, random rankings (5 seeds), MC and OMP for recovery. **Not included:** SPEX/ProxySPEX, Shapley-interaction estimators, ACDC at edge level. Exact Shapley code exists but is not used in the paper.
- **Metrics:** mean logit difference; energy fraction per order; Pearson, Spearman and top-10 recall of recovered coefficients; CV R² with leave-both-heads-out and a delete-one-head jackknife; split-half reliability; γ cross-primitive correlation; ARI; CPR/CMD; bootstrap over prompts.
- **Seeds:** RNG seed 42 for coalition subsets; phase-2 trials use seeds 42 + trial; random rankings use 100 + seed; the conditional-marginal bootstrap is unseeded.
- **Compute:** Modal GPU jobs (A10G for phase 2), about 5 h per 2^15 sweep per primitive per the README. Total compute is not reported.
- **Preregistration:** claimed for complementation (`prereg_v13`, sha 1f915bbc, amended e258d592), phase 2 (d8d0f11b) and path patching (4607cd9a). The conditional-marginal test is explicitly *not* preregistered. I did not check the PREREG contents.

## Main results
- **Energy (Table 5, §4.4; IOI 15-head, mean ablation), order 1 / 2 / 3+ in %:** EAP-ranked 90.4 / 9.0 / 0.6; Canonical 78.6 / 18.4 / 3.0; Walsh-ranked 80.9 / 16.8 / 2.3; Epistasis-ranked 78.4 / 18.6 / 3.0; Random 97.9 / 2.1 / 0.0. These match `RESULTS_SUMMARY.md`.
- **Across tasks (§3.2 table), order-2 share:** IOI 0.15, RTI 0.13, greater-than 0.07, induction 0.08, SVA 0.05, gendered pronoun 0.01, random 0.06.
  - Order-3+ exceeds 5% in 5 of 48 non-random sweeps; I verified this from the CSV.
  - The random-SVA-zero order-2 share is 35% (verified: 0.349).
- **Sparse recovery:**
  - Phase 1 (15 heads, k = 120): LASSO r > 0.95 at M = 100 and r > 0.99 at M = 500. See the mismatch table: 12 of 14 sweeps pass at M = 100.
  - Phase 2 (20 heads, k = 210, vs. the M = 2000 reference): r = 0.91 ± 0.02 at M = 100; 0.96 ± 0.01 at M = 140; 0.98 at M = 200; 1.00 at M ≥ 500. Top-10 recall 83 / 91 / 93 / 97 / 100%. Split-half LASSO r = 0.997. All verified against `phase2_summary.json` and `pareto_curve.json`.
  - **Unreported in the paper:** for the top 30 pairs, the recovered $w_{ij}$ against the exact double difference relative to the all-active background gives r = 0.898.
- **Weight geometry (§3.3 table):**
  - IOI CV R² = −0.36 / −0.00 / −0.13 for zero / mean / resample (in-sample 0.24 / 0.12 / 0.16).
  - RTI median CV R² −0.13 / −0.14 / −0.20.
  - Greater-than CV R² from −0.34 to −8.51.
  - A positive control (EAP plus order-1 products) reaches CV R² = 0.20; data-dependent features reach −0.08.
  - 32% of pairs flip sign between zero and mean ablation; γ = 0.14 (zero vs. mean or resample) and 0.43 (mean vs. resample).
  - Logit projection of $\delta_{AB}$ against the scalar coefficient: r = 0.90. The projection carries a median 2.3% of the energy (CI 2.1–2.5), against 0.13% for a random direction. 160 of 190 pairs peak at layers 9–11.
  - Not verified: these come from the E11 scripts, which I did not read.
- **Path patching (§3.4), verified in `path_patching_results.json`:**
  - |w| vs |PP|: Spearman 0.21, Pearson 0.13; signed Pearson 0.07; 176 cross-layer pairs.
  - Mediation fraction 15.9% (7 of 46).
  - Top Walsh pair L5H5–L8H6 (w = 0.200) ranks 24th by PP. Top PP edge L10H7→L11H1 (−1.96) has w = −0.004.
  - Repo-only result: the paired difference ρ(EAP) − ρ(PP) = 0.33, jackknife 95% CI [0.14, 0.52], excludes zero.
- **MIB (§3.5), verified:**
  - CPR / CMD: Walsh 0.996 / 0.100; activation patching 0.937 / 0.095; combined 0.956 / 0.104; random 0.608 ± 0.194 / 0.402 ± 0.180.
  - Faithfulness at k = 10: 0.69 (Walsh) vs 0.46 (activation patching). At k = 20: 1.12 vs 0.63.
  - Top-20 overlap 16 of 20. LASSO fit with M = 12,500 coalitions, 1,002 nonzero coefficients of 10,440, split-half r = 0.994.
- **Complementation (§4):**
  - ARI = +0.571, bootstrap CI [+0.125, +0.571]. ARI against raw layer 0.053, against layer band 0.217.
  - S-inhibition and negative name movers co-cluster in 1000 of 1000 bootstrap draws (81–86% under the expanded label set for zero ablation).
  - Conditional marginals, S-inhibition kept vs removed: L10H7 −0.130 → +0.137; L11H10 −0.057 → +0.180 (both flip in 1000/1000 draws); L9H9 +0.129 → −0.012 (878/1000); L10H0 +0.149 → +0.009 (318/1000).
  - Pairwise S-inhibition × negative name mover = −0.267; S-inhibition × name mover = +0.141.
  - The marginals and flip counts are verified against `v13_conditional_marginal.json`.

## Hypotheses and claims
| Claim | Evidence | Status as reported by author |
|---|---|---|
| Functionally selected circuits carry substantially more order-2 energy than random head sets | Table 5 (17–19% vs 2.1%, IOI mean); §3.2 table | Supported |
| Interactions are predominantly pairwise (order 3+ is small) | Order-3+ > 5% in 5 of 48 non-random sweeps | Supported |
| Order-2 energy depends on task (IOI/RTI high, gendered pronoun about 1%) | §3.2 table, Fig. 2 | Supported |
| Random sets carry "near-zero" order-2 energy | 6% average; SVA-zero random = 35% is presented as an ablation artifact | Supported with an exception noted |
| Weight geometry (OV/QK composition, layer distance) predicts pairwise interaction | All 30 CV R² ≤ 0; data-dependent features −0.08; positive control 0.20 | **Falsified** (negative result) |
| EAP captures the linear part of the interaction (ρ = 0.58) | §3.1. Per the code, 0.58 is the activation-patching product; EAP's own ρ is about 0.54 | Supported (moderate) |
| Path patching measures an orthogonal quantity | ρ = 0.21, signed r = 0.07; top-10 lists disjoint | Supported |
| Sparse recovery from M < k coalitions (r > 0.95) | Phase 1 (M = 100) and phase 2 (M = 140, against a LASSO reference) | Supported |
| Recovery quality depends on M/k, not on circuit size | Fig. 3b curve overlap | Supported (visual only) |
| Walsh-ranked heads give more faithful circuits | CPR 0.996 vs 0.937; CMD slightly worse (0.100 vs 0.095) | Partly supported; author notes the CMD loss |
| Combining Walsh and activation-patching rankings helps | Combined CPR 0.956 < Walsh; CMD 0.104 worst | **Falsified** (negative result) |
| The IOI taxonomy tracks interaction structure | ARI 0.571, CI [0.125, 0.571] | Inconclusive ("resampling leaves uncertain") |
| S-inhibition and negative name movers form one functional unit | Merged 1000/1000 and in 4/4 conditions; 81–86% under an 18-label dictionary | Supported (preregistered) |
| Negative name movers invert sign when S-inhibition is removed; name movers only decay | Conditional marginals, 1000/1000 flips | Supported (explicitly *not* preregistered, follow-up) |
| The scalar $w_{AB}$ is the projection of the vector interaction onto the logit direction | r = 0.90; 2.3% energy share | Supported |
| Interaction spectra are a property of circuit × ablation primitive, not the circuit alone | 32% sign flips; γ = 0.14 / 0.43 | Supported (stated as a limitation) |
| Sparse recovery scales to 30–50 heads in about 500–1,300 passes | Extrapolation only | Not tested |
| Results generalize to other models (GPT-2 medium, Pythia, Llama) and to MLPs/neurons | none | Not tested |
| Sign inversion generalizes to other inhibitory pairings | Source comment says untested | Not tested |

## Limitations stated by the authors
- One model; the text says "one task", which is inconsistent with the six-task energy table. Empirical correlations may not generalize.
- Only attention heads: MLPs, neurons and positions are excluded.
- Ablation dependence: the spectrum is a property of circuit plus primitive. Zero ablation agrees with neither mean nor resample.
- Faithfulness results are specific to mean ablation and logit difference (citing Chughtai et al. on metric fragility).
- Exhaustive sweeps do not scale, which motivates compressed sensing.
- Revision notes inside the source add: the merge rests on five heads and the sign-flip result on two; the conditional-marginal test is a follow-up, not preregistered; ARIs from the 10-label and 18-label dictionaries must not be mixed.

## Limitations we identify
1. **Mislabelled headline number.** The "EAP ρ = 0.58 / r = 0.73" that appears in the abstract, intro and discussion matches the activation-patching-product correlation exactly. EAP's own result in the repo is about 0.54 (CI roughly 0.33–0.74). The qualitative conclusion (moderate, larger than path patching) survives. The specific number and its attribution do not.
2. **"Exact ground truth" is not used where it is claimed.** The EAP, path-patching and logit-projection analyses all rest on the 20-head circuit, whose coefficients are LASSO estimates. The paper says the opposite.
3. **The recovery metric inflates "pairwise" recovery.** r is computed over order-1 and order-2 coefficients together. Order-1 coefficients are large (for example −0.53 vs at most 0.20 for order 2 in phase 2), so they dominate Pearson r. Pairwise-only recovery quality is **not reported**, and the abstract's "recovers it [the pairwise spectrum]" is not directly backed.
4. **Self-referential phase 2.** Subsamples are compared with a LASSO fit on their own superset. That measures estimator stability, not accuracy. The split-half r = 0.997 shares the same LASSO bias, so it is not independent evidence. The one independent check (r = 0.898 against exact double differences for the top 30 pairs) is left out of the paper, and it compares against a different estimand (single background).
5. **Weak MC baseline.** The uncentered MC estimator carries the large constant $\bar f$ into every coefficient's variance. A centered MC (or a least-squares fit on ±1 features) would be the fair baseline. The "sparse regression is essential" conclusion is therefore overstated.
6. **No error guarantees or uncertainty on recovered coefficients.** There is no RIP or coherence check of the actual sampled Φ, no confidence intervals on individual $w_{ij}$, no test for order-3 leakage under the order-≤2 model, and no stopping rule for choosing M. The theoretical brackets (1,400 / 13,000) are O() expressions with constants dropped, so they have no quantitative meaning.
7. **The path-patching implementation is not edge-specific.** Layers after the receiver run freely, and the sender's corrupted output still reaches them and the logits directly. So the measured "direct effect" is close to a sender effect with compensation blocked. Evidence: L9H6 has order-1 w = 0.007 but PP = +1.76 to L11H1 and +1.30 to L11H10; L10H7 has −1.96 and −1.29 to the same two receivers. If PP is mainly a function of the sender, near-orthogonality to an undirected pairwise statistic is expected, and the "functional coupling ≠ information flow" conclusion is confounded. This reading is our hypothesis, not tested.
8. **Ablation and prompt inconsistencies across experiments.**
   - 15-head mean ablation uses `hook_result` with a position-pooled mean; 20/144-head experiments use `hook_z` with a per-position mean.
   - The possible last-position padding bug in `coalition_sweep.py` could affect the IOI zero/mean tables, including Table 5.
   - The phase-2 prompt set is one template with IO always female and S always male.
   - EAP scores come from a different dataset (`mib-bench/ioi`) than the Walsh coefficients.
9. **Resample ablation is noisy.** A new derangement per coalition makes $v(x)$ stochastic. "Exact" WHT then includes resampling noise in every coefficient, and order-k energy is biased upward (noise spreads across all orders).
10. **Statistics on one prompt set.** The prompt bootstrap treats 512 template-generated prompts as i.i.d. The 1000/1000 flip counts come from an unseeded RNG. The ARI CI's upper bound equals the point estimate, a sign of a skewed or degenerate bootstrap. The complementation result rests on C6 under zero ablation, the primitive the paper itself calls least compatible with the others.
11. **The CPR advantage partly rewards overshoot.** Walsh's CPR lead comes with $f>1$ at k = 20–100. CPR is not clipped, so the "best faithfulness" claim depends on the summary metric. Activation patching wins on CMD. Rankings are fitted and evaluated on the same 200 prompts (in-sample).
12. **Missing baselines and related work.** `main.tex` has no related-work section and does not cite SPEX/ProxySPEX or Shapley-interaction methods (Faith-Shap, Shapley–Taylor, KernelSHAP-IQ). Exact Shapley and SII code exists in `walsh.py` but is unused. There is no comparison with other sparse Fourier/Boolean recovery algorithms.
13. **Small and internally inconsistent counts.** Sweep counts in the §3.2 table include random sweeps while the averages exclude them. The number of coalitions for Walsh discovery is unclear (12K, 12.5K or 20K). C2 head lists disagree between files.
14. **Untested regimes.** Larger models, MLP/neuron components, $n>20$ in practice, order-3-dominant functions, and a "dense" counterexample where LASSO's sparsity assumption fails.

## Code and reproducibility
- **Repo:** https://github.com/elliottower/epistatic-circuits, MIT License for the code. The Zenodo deposit is CC-BY-4.0. 255 tracked files. Python with numpy, scikit-learn and TransformerLens 2.6.0 (pinned in the Modal images). Most GPU scripts are Modal-specific wrappers.
- **Completeness:**
  - Present: the analysis code, about 64 result files (JSON/CSV/MD lab notebooks), PREREG files, a figure script for each figure, and EAP-IG via a `reference/MIB-circuit-track` submodule.
  - **Missing:** the 2^15 coalition tables (`*.npz` are gitignored; the README says to download them from the author's private Modal volumes or regenerate). This includes `data/c6_zero_v2_FRESH.npz`, which the complementation scripts need, and `results/phase2/phase2_coalition_checkpoint.npz`, which `pareto_sparse_walsh.py` needs.
  - So almost no headline number can be reproduced from the repo without rerunning on GPU. The README's `scripts/modal_coalition_sweep.py` does not exist; the per-circuit `modal_c*_coalition_sweep.py` scripts do.
- **What reproduction needs:**
  - GPT-2 small (public).
  - Synthetic prompts, generated in code from fixed name and template lists.
  - About 5 GPU-hours per 15-head circuit per primitive for exhaustive sweeps, so roughly tens to a hundred GPU-hours for all 60 sweeps (not verified).
  - About 2,000 passes × 200 prompts for phase 2, and 12,500 for the 144-head fit.
  - The analysis part (WHT, LASSO on tables) is CPU-only once tables exist.
- **Reproducibility hazards:** the unseeded bootstrap, hook and mean-definition differences between scripts, the possible padding issue, and Modal-specific I/O paths.

**Related Zenodo record 21741930: same author** (Tower, Elliot, same ORCID). Metadata only; I did not read the PDF.
- "Weight-Space Discovery of an Epistatic Circuit Invisible to Activation-Based Methods", preprint, 2026-08-01, CC-BY-4.0, code at https://github.com/elliottower/rti-circuit.
- The abstract claims a 15-head, four-tier GPT-2-small circuit for repeated token identification found purely from weight-space features (W_OV spectra, K-composition), with no forward passes.
- It also claims: 30% of the causal effect comes from inter-head interactions (matched resample ablation, 302 prompts); five activation-based methods miss an eight-head "copier" tier, with Jaccard 0.00 between weight-found and activation-found circuits; path patching gives 98% (backbone→detector) and 47% (copier→readout).
- **Tension with the Epistatic Circuits paper:** that paper finds weight geometry has no CV-predictive power for pairwise interaction coefficients, and RTI known/C4 circuits there show low order-2 energy under mean ablation (3.5% / 1.3% in `RESULTS_SUMMARY.md`). The two may measure different things (circuit membership vs. pair-level coefficients). This is not reconciled in either text I read.

## Relevance to NDL-H001
**Already covered:**
- An end-to-end pipeline for recovering order-≤2 component interactions from random coalition ablations with fewer interventions than coefficients.
- A clean exhaustive WHT reference for $n=15$ heads in a real model.
- Evidence that pairwise spectra in IOI are compressible.
- Explicit evidence that the target is **intervention-dependent**: a 32% sign flip between zero and mean ablation. Any "guarantee" therefore has to be stated per ablation primitive.

**Not covered (the core of H001):**
- **No explicit guarantees on recovery error:** no per-coefficient CIs, no RIP/coherence certificate for the sampled design, no finite-sample bounds, no handling of model misspecification (order-3+ leakage).
- **No detection of insufficient evidence:** M is chosen after the fact by correlating with a reference. There is no sequential or adaptive stopping rule and no abstention.
- Adaptive sampling and the statistical validity of causal claims under it (the CIF problem) are not addressed.
- No comparison with SPEX-style sparse Fourier recovery.

**Possible counterexamples and CPU-scale experiments:**
1. **Ground-truth recovery done properly.** On GPT-2 small (CPU, 32–64 prompts), choose $n=10$–$12$ heads, giving 1–4K coalitions, feasible on CPU. Compute the exact WHT, then measure LASSO, OMP, centered MC and OLS recovery error **on order-2 coefficients only**, against M. This tests whether "M < k" survives once order-1 coefficients no longer dominate r.
2. **Synthetic counterexamples with a known spectrum.** Pseudo-Boolean functions with (a) dense, small order-2 terms; (b) strong order-3 terms such as AND or parity of 3 heads, mimicking compensation or backup heads; (c) heavy-tailed noise, mimicking resample ablation. Show where order-≤2 LASSO aliases or zeroes true pairs. These directly stress "detect when evidence is insufficient".
3. **Certification layer.** Add held-out residual tests, a bootstrap or stability-selection CI per $w_{ij}$, and a conformal or anytime-valid stopping rule over M. Check empirical coverage against the exact tables from experiment 1. This is the H001 contribution and could reuse CIF-style confidence sequences.
4. **Order-3 leakage test.** From exact tables, measure how much order-3+ energy, projected under the random design, biases the order-2 estimates. Derive an alarm (for example, residual variance above the noise floor estimated from prompt bootstrap).
5. **Primitive sensitivity as a falsification target.** Compute the same circuit's spectrum under zero, mean (per-position vs pooled; `hook_z` vs `hook_result`) and resample. Report sign-agreement rates as a baseline "irreducible ambiguity" any guarantee must state.
6. **Audit checks of this paper, cheap on CPU with GPT-2 small:** (a) confirm or refute the right-padding issue in `coalition_sweep.py` on a few hundred coalitions; (b) redo path patching with sender→receiver-input-only patching and recompute ρ against exact Walsh on a small circuit; (c) recompute EAP vs exact Walsh on the same prompt set.
7. **Sample-complexity scaling.** On toy MLPs or tiny transformers, where exhaustive enumeration is feasible up to about $n=16$, test whether "the required M scales with M/k independent of n" holds when spectra are not as concentrated as IOI's.

---
I did not download the Zenodo PDFs, so it is unconfirmed whether the v1 PDF matches the repo HEAD `main.tex`. I also did not audit the weight-geometry and E11 code. The padding bug and the "path-patching measures the sender, not the edge" reading are flagged but were not tested by running anything.
