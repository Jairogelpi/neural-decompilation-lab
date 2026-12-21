# NDL-H001 — INV-01.02 Mathematical originality audit

Date: 2026-12-21. Part of INV-01.02; follows [the bibliographic audit](NDL-H001_originality.md). Nothing is implemented. Sources come from three literature searches and our own derivations. Each search read full texts where it could and abstract pages otherwise.

Labels:
- **[T]** existing theorem, with a citation;
- **[C]** direct corollary: our derivation, a few lines from [T];
- **[E]** a possible non-trivial extension;
- **[O]** open: nothing found. **Not finding something is not evidence that it is original.**
- **[mem]** a citation from memory, not checked in this session;
- **[U]** unverified.

## 0. Setting and notation

- Masks x ∈ {0,1}ⁿ, drawn from Π; uniform unless stated.
- Bounded output v(x) ∈ [−B, B].
- Walsh characters χ_S(x) = (−1)^{Σ_{i∈S} x_i}; coefficients θ_S = f̂(S) = E[v(x)χ_S(x)].
- Order ≤ 2 family: K = N₂ = 1 + n + C(n,2) coefficients.
- Level weights W_k = Σ_{|S|=k} θ_S²; tail energy E_{>2} = Σ_{|S|>2} θ_S².
- One i.i.d. mask yields an observation v(x)χ_S(x) ∈ [−B, B] for **all** S at once.

**Mask distribution.** Walsh orthonormality, and with it every identity below (Parseval, the Krawtchouk kernel, Stab_ρ = Σ ρ^k W_k), holds for **uniform** masks. Masks with P(x_i = 1) = p ≠ ½ need the p-biased basis χ_S^{(p)}, and every result here must be re-derived for it.

**Query model.** Ablation masks are *chosen* by the experimenter, so we have query access, not just random samples. Several results below change with this distinction.

## 1. Three-way decision — [C], not novel

Given a confidence sequence (C_t)_t = ([L_t, U_t])_t with P(∀t: θ ∈ C_t) ≥ 1 − α:

- **relevant** if C_t ∩ [−δ, δ] = ∅;
- **negligible** if C_t ⊂ (−δ, δ);
- **undetermined** otherwise.

**Validity [C].** A wrong label at time t requires θ ∉ C_t. So P(a wrong label at any time, under any stopping rule) ≤ α, by Ville's inequality and time-uniform CSs.
- Time-uniform CSs: Howard, Ramdas, McAuliffe, Sekhon, AoS 2021 [mem].
- Betting CSs for bounded means: Waudby-Smith & Ramdas, arXiv 2010.09686.
- Labels can be frozen once given, by working with the running intersection ∩_{s≤t} C_s, which is still a valid CS.

**Ancestors [T].**
- Sobel & Wald 1949, Ann. Math. Stat. 20(4):502–522: three hypotheses via two SPRTs.
- Schuirmann 1987, TOST [mem]: equivalence holds iff the CI lies inside the margin.
- Jennison & Turnbull 1993, Biometrics 49:31–43: group-sequential equivalence testing via repeated CIs.
- Koobs & Koning, arXiv 2603.16213, §8: a sequential TOST e-process, the minimum of two one-sided e-processes.
- Goldwasser & Hooker, arXiv 2401.15800: certify-or-abstain for top-K SHAP rankings. Only their SPRT variant is anytime-valid, and it assumes independent scores.

**Stopping time [C] + [T].**
- Write Δ = ||θ| − δ|. A LIL-rate CS has width ≍ σ√(log(log t/α)/t), so it decides at τ ≈ σ² log(log(1/Δ)/α)/Δ².
- For a fixed-confidence decision, E[τ] ≥ σ² log(1/(2.4α))/(2Δ²) in the Gaussian case. This is Kaufmann, Cappé & Garivier, JMLR 2016 [mem], with KL ≍ 2Δ²/σ².

**Impossibility [C].** If |θ| = δ, every decision is an error, so the procedure decides with probability ≤ α: τ = ∞ with probability ≥ 1 − α, not almost surely. A budget cap with an "undetermined" output is unavoidable, as is an indifference zone ε if termination must be guaranteed.

## 2. FWER under adaptive stopping — [C], not novel

**Bonferroni.** Run K CSs, each at level α/K. The union bound gives P(∃S, ∃t: θ_S ∉ C_{S,t}) ≤ α.
- This holds under arbitrary dependence between coefficients and arbitrary adaptive allocation or stopping, provided every CS is valid on the shared filtration of mask observations.
- With i.i.d. masks the filtration is shared trivially. With adaptive mask distributions, importance weighting is needed to keep each θ_S fixed. CIF (2607.08349) does this for one estimand.

**Validity vs efficiency.**
- *Validity* is settled by the line above.
- *Cost:* every coefficient gets log(K/α) in place of log(1/α), so τ ≈ B² log(N₂ log(1/Δ)/α)/Δ_min².
- The n-dependence is only logarithmic, against 2ⁿ for exhaustive enumeration. That alone is already the main gain over enumeration.

**Efficiency questions.**
- **Variance.** The plain estimator has Var(vχ_S) = E[v²] − θ_S². The noise on *each* coefficient is the *total* energy of v, so sparsity does not help.
  - Regression adjustment or control variates (subtracting the already-estimated low-order part) would lower this to the residual energy. Keeping that anytime-valid is a design question [E].
- **Beyond Bonferroni.** Closed or step-down procedures that use the known joint structure of the shared observations [O for FWER].
- **FDR** (bibliographic audit): stopped e-BH is valid with global e-processes (Wang, Dandapanthula & Ramdas, 2502.08539, Thm 2.4).
  - Negative [T]: e-BH or closed e-BH applied to *running maxima* of e-processes does not control FDR under arbitrary dependence (≈ 1.08α counterexample). Averaging running maxima does not control FWER (Tavyrikov, Goeman & de Heide, 2501.19360).
  - Closed e-BH: Xu, Fischer & Ramdas, 2504.11759, merged into 2509.02517 (author list [U]; R package `eClosure`). It dominates e-BH, but the abstract does not cover stopping.

## 3. Certifying the omitted energy E_{>2} without recovering coefficients

### 3.1 Identity [C], checked numerically

E_{>2} = E[v²] − W_{≤2}, where

    W_{≤2} = E_{x,y ~ iid}[ v(x) v(y) K₂(x ⊕ y) ],
    K₂(z) = Σ_{|S|≤2} χ_S(z) = 1 + (n − 2h) + ((n − 2h)² − n)/2,   with h = |z| the Hamming weight.

K₂ is the sum of Krawtchouk polynomials of degree ≤ 2.

**Numerical check:** exact enumeration with n = 6 and random v ∈ [−1, 1]⁶⁴ gives W_{≤2} = 0.0972756179071008 both by the direct sum and by the kernel form, equal to 15 significant digits.

### 3.2 Random samples

**d = 1 [T].** Bogdanov & Taschin, "Estimating Euclidean Distance to Linearity", ITCS 2025, DOI 10.4230/LIPIcs.ITCS.2025.20.
- With random samples, estimating W₁ to ±ε takes Θ(√n/ε + 1/ε²) samples, with matching upper and lower bounds. The upper bound is the pair U-statistic.
- *Learning* the linear part takes Ω(√n/ε) non-adaptive queries.
- Negative: a bounded 2-norm is not enough. A point spike is indistinguishable from 0 with fewer than ~2ⁿ queries, so a bounded 4-norm or bounded v is needed.

**d = 2 [C/E].** The U-statistic with kernel K₂ is unbiased for W_{≤2}.
- E[K₂(z)²] = N₂ by orthonormality, so the second-order variance term is ≲ B⁴N₂/m².
- That suggests m ≈ B²√N₂/ε + B⁴/ε². The first term dominates, giving m ≈ B²n/(√2 ε), only when ε ≳ B²/√N₂ ≈ √2·B²/n. For smaller ε the 1/ε² term dominates.
- By comparison, estimating each of the N₂ coefficients with plain Monte Carlo to total squared error ε needs ≈ B²N₂/ε samples. This comparison holds only for that metric (ℓ₂ over all coefficients), with no sparsity assumed and random samples. Sparse recovery, other metrics or chosen queries change it.
- This is the familiar "testing ≈ √learning" pattern. **The rate is our derivation and needs a proof.**

**Lower bound for d ≥ 2 [O].** The natural conjecture is Ω(√N₂/ε), extending Bogdanov–Taschin's Gaussian-sign construction. Not found. Hatami's Ω(k/√ε) bound (arXiv 1202.3479) is **withdrawn**: do not cite it.

### 3.3 Chosen queries

**Noise stability [T]** (O'Donnell, *Analysis of Boolean Functions* [mem]):
- Stab_ρ(v) = E[v(x)v(y)] for ρ-correlated pairs equals Σ_k ρ^k W_k.

**d = 1 [T].** Bogdanov & Taschin estimate W₁ with O(log³(1/ε)/ε²) queries, **independent of n**.
- They combine stabilities at noise rates placed at Chebyshev nodes, so the other levels cancel.
- Matching Ω(1/ε²) lower bound.

**Upper bound [C], n-free.** Since E[v²] − Stab_ρ = Σ_k (1 − ρ^k) W_k ≥ (1 − ρ³) E_{>2}:

    E_{>2} ≤ ( E[v²] − Stab_ρ ) / (1 − ρ³).

- This needs only O(B⁴/ε²) correlated pairs and no assumption on the sign of v.
- It is loose, because low-order weight also enters the bound. Tightening it means subtracting certified (1 − ρ)W₁ + (1 − ρ²)W₂, and any low-order coefficients that were missed bias the result.
- A certificate that the tail is **present** (a lower bound on E_{>2}) needs W_{≤2} itself.

**Finite differences [C]** (proposed in review, checked here). Write g(ρ) = Stab_ρ, which is valid for ρ ∈ [−1, 1]: negative ρ means anti-correlated pairs. Then:

    W₀ = g(0) = E[v]²
    W̃₁ = (g(ρ) − g(−ρ)) / (2ρ)          = W₁ + ρ²W₃ + ρ⁴W₅ + …
    W̃₂ = (g(ρ) + g(−ρ) − 2g(0)) / (2ρ²)  = W₂ + ρ²W₄ + ρ⁴W₆ + …
    Ẽ_{>2} = E[v²] − W₀ − W̃₁ − W̃₂

Properties:
- The bias of W̃₁ and W̃₂ is at most ρ²E[v²], with no dependence on n.
- **Cost (our derivation, unproven):** estimating each g to ±η takes ≈ B⁴/η² pairs, and W̃₂ amplifies that error by 1/ρ².
  - Reaching ±ε means ρ² ≈ ε/B² (bias) and η ≈ ε²/B², so **≈ B⁸/ε⁴** queries for W̃₂.
  - For W̃₁ (amplification 1/ρ): ≈ B⁶/ε³.
- So an n-free cost with chosen queries at d = 2 follows directly, but its ε-rate is far from Bogdanov–Taschin's O(log³(1/ε)/ε²) for d = 1. They use many Chebyshev-placed noise rates, not three nearby points.

**Competitive rate with chosen queries [O].** Rates of order 1/ε² (up to logs) for W_{≤2} or E_{>2}, n-free, also with anytime validity. Extending the Chebyshev cancellation to isolate W_{≤2} with n-free cost is the clearest technical opening. No paper found.

### 3.4 Other routes, for comparison

- **Anytime-valid regression F-test [T].** Lindon, Ham, Tingley & Bojinov, arXiv 2210.08589 (JASA [U]): sequential F-tests on the C(n,3) order-3 regressors.
  - Off-the-shelf, but it costs one parameter per order-3 character, and it only sees order 3, not the whole tail.
- **DOE [T].** A regular 2^{n−p} design of resolution R aliases order-a effects with order ≥ R − a.
  - Order ≤ 2 estimates that are clean under order-3 effects need R ≥ 6 (strength-5 orthogonal array).
  - Rao bound for strength 4: N ≥ 1 + n + C(n,2).
  - Random masks turn aliasing into variance instead of bias (§2), so these resolution conditions are not needed.
  - No anytime-valid inference for factorial interactions was found.

## 4. Anytime validity for the E_{>2} certificate

**Existing tools.**
- **U-statistic CSs [T].** Manole & Ramdas, IEEE TIT 2023 (arXiv 2103.09267): reverse-submartingale CSs for convex functionals and U/V-statistics.
  - Its concentration is in terms of the kernel range. |v(x)v(y)K₂| can reach B²N₂, which would destroy the √N₂ advantage.
- **Pairing into i.i.d. terms + betting CS [C].** Valid, but costs ≈ N₂/ε².

**Open [O].** A time-uniform CS for W_{≤2} or E_{>2} that keeps the √N₂/ε rate, or n-independence under chosen queries.

## 5. Full-text reading completed (item 4)

- **SPEX** (2502.13870): only a deterministic decoding lemma (Lemma A.1). "We defer theoretical analysis to future work."
  - No sample-complexity theorem, CIs, FDR/FWER or residual-energy bound. Sampling is non-adaptive.
  - App. B.4 could not be read.
- **ProxySPEX** (2505.17495):
  - Method: gradient-boosted trees followed by a Fourier transform; no theorems.
  - Assumes hierarchy (>80 % of top coefficients have lower-order subsets) and is worse on non-hierarchical sparse functions.
  - Has a 96-head attention experiment with 5,000 ablations.
- **Goldwasser & Hooker** (2401.15800): see §1. Rankings, not a δ threshold. Assumes independent scores; no lower bounds.
- **Closed e-BH:** see §2. Stopping is not covered in the abstract.

## 6. Classification of the v3 candidate components

| Component | Status |
|-----------|--------|
| Three-way decision from a CS | **[C]** — equivalence testing + Ville; Sobel–Wald ancestry |
| FWER under adaptive stopping | **[C]** — Bonferroni over CSs; validity settled |
| FDR under stopping | **[T]** — stopped e-BH with global e-processes; running-maxima e-BH fails |
| Cost independent of 2ⁿ for order ≤ 2 | **[C]** — τ ∝ log N₂ / Δ² |
| Unbiased E_{>2} estimator, random samples | **[T]** for d = 1 (Bogdanov–Taschin); **[C/E]** for d = 2, rate unproven |
| Lower bound for the E_{>2} estimate, d ≥ 2 | **[O]** |
| n-free E_{>2} estimation with chosen queries, d = 2 | **[C]** — finite differences of Stab_ρ, ≈ 1/ε⁴ |
| …with a near-1/ε² rate | **[O]**: extension of Chebyshev cancellation |
| Anytime-valid CS for E_{>2} keeping the √N₂ rate | **[O]** |
| Variance reduction (residual-energy noise) under anytime validity | **[E]** |
| Joint certify-order-≤2 + bound-E_{>2} design, with optimality | **[O]** |
| Benchmark with planted mechanisms | Experimental contribution, not methodological |

**Reading.** Your concern is confirmed: points 1 and 2 are corollaries. Certifying omitted energy is the most promising part, but its d = 1 core already exists (Bogdanov–Taschin), and the random-sample d = 2 version looks like a natural generalisation. The parts that could still be non-trivial are the [O] rows: lower bounds, *rate-competitive* chosen-query estimation (n-freeness alone is a corollary), rate-preserving anytime validity, and joint design.

## 7. Not done / residual risk

- No direct OpenReview or Google Scholar queries.
- Not read: Gopalan et al. 2011 full text; Wimmer–Yoshida tolerant testers; Dinur–Friedgut–Kindler–O'Donnell constants; Eskenazis–Ivanisvili theorems; SPEX App. B.4; p-biased extensions.
- No [mem] citation has been checked in this session.
- The rates in §3.2 and §4 are our derivations, without proofs.
