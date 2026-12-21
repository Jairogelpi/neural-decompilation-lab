# NDL-H001 — INV-01.02 Originality audit of certified sparse interaction recovery (preliminary)

Date: 2026-12-21. **Status: preliminary; three key sources were read in full afterwards (see "Full-text checks").** Four parallel literature searches. Each covered one strand: spectral explainability, sparse Fourier / learning theory, selective inference, and sequential inference. Almost every entry below was checked on its **abstract or listing page only**, or only on a search snippet (marked *unverified*). No full text was read and nothing was run. Do not cite any item from here without checking it.

## Claim audited

Black-box access to v: {0,1}^n → [a, b] (a model output under component-ablation masks drawn from Π). Estimate the order ≤ 2 Walsh/Möbius coefficients, each a bounded mean E[v(m)·χ_S(m)], from random masks. Output:
- (a) a support {S : |c_S| ≥ δ} with FWER/FDR control that stays valid under adaptive/sequential sampling;
- (b) the coefficients that stay uncertified;
- (c) an alarm for order-3+ misspecification.

## Verdict: partially covered — every component exists, but no work found combines them

| Component | Closest prior work | Covered? |
|-----------|--------------------|----------|
| Sparse Walsh/Möbius interactions from mask queries | SPEX (2502.13870), ProxySPEX (2505.17495), Möbius transform (2402.02631), SPRIGHT (1508.06336) | Yes, with recovery guarantees under sparsity/noise models, but no inference |
| Anytime-valid CS for bounded ablation estimands in mech interp | **CIF**, Asiaee, UAI 2026 (2607.08349) | Yes, for scalar estimands; per its abstract, no interaction coefficients and no multiplicity control |
| Anytime FDR over many dependent means ("arms") | Xu, Wang, Ramdas, NeurIPS 2021 (2107.07322); Jamieson & Jain 2018 (1809.02235); e-BH, Wang & Ramdas (2009.02824) | **Nearly all of (a)** once each coefficient is treated as an arm with null \|c_S\| < δ |
| Stopped e-BH caveat under shared data | Wang, Dandapanthula, Ramdas (2502.08539) | Relevant: all coefficients share the same queries |
| Threshold identification with slack | Thresholding bandits (Locatelli et al., 1605.08671); all-ε-good arms (Mason et al., NeurIPS 2020, *authors unverified*) | Closest match to (b), but they ignore the interaction structure |
| Simultaneous inference over Walsh cells | Nakamura & Emoto (2609.37382; factorial RCT data, not queries) | (a) at fixed n (FWER via bootstrap, Romano–Wolf); not anytime, no δ |
| FDR-controlled interaction discovery | Diamond (2408.17016), DeepROCK (2309.15319) | FDR only, via model-X knockoffs over data features, not mask queries |
| FDR for pairwise interactions with e-BH | An, Xin, Feng, Zhang, *Stat* 2026 (doi 10.1002/sta4.70143) | Observational data, not a query setting |
| Heavy Fourier coefficients with high probability | Kushilevitz–Mansour / Goldreich–Levin; L∞ sample complexity (2606.17319) | A fixed-n analogue of (a) with δ; no FDR, not anytime |
| Order-3+ misspecification test | Fourier-degree property testing (Gopalan et al., SICOMP 2011); resolvable degree (2609.15595) | **Not found** as a statistical, anytime-valid test |
| "Insufficient evidence" output for interactions | Certified Inverse Feature Attribution (2612.03657) abstains on attribution signs | **Not found** for interactions |

## Full-text checks (2026-12-21)

**CIF, arXiv 2607.08349v1** (all 19 pages, including appendices; PDF page numbers below):
- Guarantees cover one scalar bounded mean at a time.
- Multiplicity is only discussed (§3.6, p. 5): it recommends Bonferroni-corrected CSs and proves no FWER/FDR theorem.
- No interaction, Fourier, Walsh, Shapley or Möbius coefficients appear anywhere.
- The decision is two-way, certified or not certified within budget (Algorithm 2, p. 6). Low-fidelity exclusion is a separate one-sided test.
- There is no misspecification check.
- §6 (p. 9) names e-value FDR control for component scans as "the immediate next step". **An "e-BH + CS" contribution is therefore anticipated by CIF itself.**

**Xu, Wang, Ramdas 2021 (2107.07322v2) and Wang, Dandapanthula, Ramdas 2025 (2502.08539v3):**
- Xu et al. allow arbitrary dependence between arms and superarms that observe every arm in one round (§3.1, App. D.1). e-BH controls FDR at any stopping time (Prop. 4), provided each e-process is valid on the joint filtration.
- Stopped e-BH fails with "local" e-processes (Wang et al., Example 2.2, Supp. 5.5). It is valid with "global" ones (Thm 2.4), and Assumption 3.1 with Thm 3.3 gives global e-processes.
- **Our reading:** with i.i.d. masks, the vector (v(mₙ)χ_S(mₙ))_S is i.i.d. over time. Assumption 3.1 then holds trivially, so **dependence through shared queries is already handled**: it is *not* a novelty.
- Adaptive mask distributions need importance weighting, so that each c_S stays fixed.
- Neither paper covers FWER under adaptive stopping or interval nulls |c_S| < δ. An e-process for that null can be built by averaging the two one-sided e-processes (our construction, following Wang et al. Supp. 5.4).
- Neither paper certifies non-rejected hypotheses as small, so (b) is not provided. Neither addresses (c).

**Extra search (OpenReview/Scholar could not be queried directly; general web and arXiv only):**
- iLOCO (2502.06661): distribution-free CIs for interactions by refitting with LOCO; asymptotic, no FDR/FWER.
- Learning to Understand (2402.02631): group-testing Möbius recovery with recovery bounds, not inference.
- Policy-augmented Bayesian network interactions (2411.15566, snippet only): CLT CIs and adaptive budget, not time-uniform.
- SAILS (2606.09404): shows that unmodelled higher-order terms inflate false positives, but gives no alarm.
- All five IDs flagged earlier were verified.

## Consequences for H001 v3

1. **No longer novel:** e-BH or FDR over coefficient e-processes from shared i.i.d. masks. It is a direct corollary of Wang et al. 2025, and CIF names it as its next step.
2. **Remaining candidate contributions**, all still to be shown non-trivial:
   - **(b) a three-way decision per coefficient** (certified ≥ δ / certified < δ / insufficient evidence) with simultaneous anytime validity, which needs a second family of tests with reversed nulls;
   - **FWER under adaptive stopping** for the order ≤ 2 family;
   - **(c) an anytime-valid alarm for order-3+ residual energy**, which no work found does;
   - **sample-efficient designs** that exploit Walsh structure (one mask informs every coefficient) with a power or sample-complexity analysis, which neither bandit paper gives;
   - **empirical:** planted-ground-truth benchmark and GPT-2 validation in mech interp.
3. These contributions are narrower than v3 as stated. The preregistration (INV-01.07) should centre on (b) and (c), and should present (a) as an application of existing results, citing Xu et al. 2021, Wang et al. 2025 and CIF.

## Residual risk

- OpenReview and Google Scholar were not queried directly.
- Late-2026 preprints may not be indexed yet.
- The SPEX/ProxySPEX theory sections, Goldwasser & Hooker, and closed e-BH (Xu et al. 2025) were not read in full.
