# NDL-H001 — INV-01.02 Originality audit of certified sparse interaction recovery (preliminary)

Date: 2026-12-21. **Status: preliminary, abstract-level.** Four parallel literature searches. Each covered one strand: spectral explainability, sparse Fourier / learning theory, selective inference, and sequential inference. Almost every entry below was checked on its **abstract or listing page only**, or only on a search snippet (marked *unverified*). No full text was read and nothing was run. Do not cite any item from here without checking it.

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
| Simultaneous inference over Walsh cells | Nakamura & Emoto (2609.37382, *unverified*) | (a) at fixed n (FWER via bootstrap, Romano–Wolf); not anytime, no δ |
| FDR-controlled interaction discovery | Diamond (2408.17016), DeepROCK (2309.15319) | FDR only, via model-X knockoffs over data features, not mask queries |
| FDR for pairwise interactions with e-BH | An et al., *Stat* 2026 (doi 10.1002/sta4.70143, *unverified*: page returned 403) | Observational data, not a query setting |
| Heavy Fourier coefficients with high probability | Kushilevitz–Mansour / Goldreich–Levin; L∞ sample complexity (2606.17319) | A fixed-n analogue of (a) with δ; no FDR, not anytime |
| Order-3+ misspecification test | Fourier-degree property testing (Gopalan et al., SICOMP 2011); resolvable degree (2609.15595) | **Not found** as a statistical, anytime-valid test |
| "Insufficient evidence" output for interactions | Certified Inverse Feature Attribution (2612.03657) abstains on attribution signs | **Not found** for interactions |

## Consequences for H001 v3

1. **Component (a) is close to a direct application** of bandit multiple testing (Xu et al. 2021) on top of betting CS (Waudby-Smith & Ramdas, 2010.09686). On its own it would not count as a contribution.
2. Any novelty has to come from:
   - using the shared-query structure, where one mask gives a reading for every coefficient, and checking the validity of e-BH and stopping rules under that dependence;
   - the three-way output per coefficient: certified ≥ δ, certified < δ, or insufficient evidence;
   - an anytime-valid alarm for order-3+ residual energy. ExactLLM (2612.11095, *unverified*) reports 11–23 % of variance in order 4+ for LLM games, which suggests the alarm is needed;
   - an empirical demonstration in mech interp with planted ground truth.
3. **CIF (2607.08349) is the main threat** in our own field. Its full text must be checked for multi-estimand or multiple-testing extensions.

## Pending before the verdict counts as established

- Full-text reading of: CIF; Xu, Wang & Ramdas 2021; Wang, Dandapanthula & Ramdas 2025; Nakamura & Emoto 2026; An et al. 2026; Goldwasser & Hooker (2401.15800, sequential top-K certification for SHAP/LIME); the SPEX/ProxySPEX appendices.
- Verify every arXiv ID and author list above.
- Search OpenReview and Google Scholar directly; none of the four searches did.
- Run a search on group testing for interactions with statistical guarantees; nothing was found so far.
