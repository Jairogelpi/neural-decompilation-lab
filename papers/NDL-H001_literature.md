# NDL-H001 — Literature review (initial)

Last checked: 2026-12-21. Epistatic Circuits, Are We Recovering Mechanisms? and Certified Interventional Fidelity were checked against their full text. The rest were checked against their public abstract or venue page only.

| Work | Venue / date | Source | Claim checked | Status |
|------|--------------|--------|---------------|--------|
| Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees (Hadad, Katz, Bassan) | ICLR 2026 · arXiv Feb 2026 | [arXiv:2602.16823](https://arxiv.org/abs/2602.16823) | Circuit discovery with verifier-based guarantees | Verified |
| Active Circuit Discovery: A Multi-Action POMDP Agent for Causal Feature Identification in Transformer Attribution Graphs | MDPI *Symmetry* 18(6), 2026 | [doi:10.3390/sym18061043](https://doi.org/10.3390/sym18061043) | Adaptive intervention selection via POMDP / active inference | Verified (journal, not a top ML venue) |
| Certified Circuits: Stability Guarantees for Mechanistic Circuits (Anani et al.) | ICML 2026, PMLR 306 | [arXiv:2602.22968](https://arxiv.org/abs/2602.22968) | Certifies circuit stability under dataset edits | Verified |
| Epistatic Circuits: Exhaustive Interaction Decomposition of Transformer Circuits (Tower) | Zenodo preprint, 2026-08 (not peer reviewed) | [doi:10.5281/zenodo.21913332](https://zenodo.org/records/21913332) · [code](https://github.com/elliottower/epistatic-circuits) | Walsh–Hadamard decomposition, LASSO-Walsh discovery | Verified in the paper source (`paper/main.tex`). See details below. |
| MechRL: Reinforcement Learning Agents Perform Circuit Discovery (Khadka) | arXiv May 2026; NeurIPS 2026 page | [arXiv:2605.26343](https://arxiv.org/abs/2605.26343) | RL agent (PPO) ablating GPT-2 small heads | Verified |
| Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic Interpretability (Geng et al.) | arXiv Oct 2026 | [arXiv:2610.02098](https://arxiv.org/abs/2610.02098) | Faithfulness metrics misrank circuits (EAP, EAP-IG, ACDC, Edge-SP) | Verified in the full text. See details below. |
| MIB: A Mechanistic Interpretability Benchmark (Mueller et al.) | ICML 2025, PMLR 267 | [arXiv:2504.13151](https://arxiv.org/abs/2504.13151) | Benchmark for circuit and causal-variable localization | Verified |

Full-text notes for each work are in [notes/](notes/), and the cross-paper synthesis is in [NDL-H001_synthesis.md](NDL-H001_synthesis.md).

## Verified details

### Epistatic Circuits

Source checked: `paper/main.tex` in the code repository. The Zenodo PDF returned HTTP 403 and was not compared.

- **"20 components, 1,048,576 → 140 evaluations":** correct in substance. The paper uses a 20-head IOI circuit in GPT-2 small (2^20 coalitions, k = 210 target coefficients) and reports M = 140, a "7,490× reduction over enumeration". However, **the 2^20 exhaustive sweep was never run**.
- **"r > 0.95":** the claim needs qualifying.
  - For the 20-head circuit, r = 0.96 at M = 140 is measured against a LASSO reference from M = 2,000 samples, **not** against the exact spectrum.
  - Comparison against the exact spectrum exists only for 15-head circuits (14 exhaustive sweeps): r > 0.95 at M = 100 and r > 0.99 at M = 500.
- **Other details:**
  - The method is LassoCV with 5-fold cross-validation, compared against OMP and Monte Carlo.
  - Top-10 recall is 91% at M = 140.
  - No formal recovery guarantee is given. The RIP-style bounds quoted (about 1,400 and 13,000 samples) are far above M = 140.

### Are We Recovering Mechanisms?

- **"9.4–41.2%, KL":** **incorrect as a range.** 9.4 is an unrelated table cell.
- **Headline result:** KL faithfulness under resampling ablation prefers the behaviorally worse candidate in **13.2–24.4%** of candidate pairs (Table 5: EAP 15.9, EAP-IG 24.4, ACDC 20.6, Edge-SP 13.2).
- **Where 41.2% comes from:** it is the pooled Human-suite KL rate under **zero** ablation (Table 20). Under resampling and mean ablation the pooled rates are 18.0% and 27.6%. InterpBench: 8.7% / 12.0% / 28.9%.
- **Scale and other metrics:** 14 tasks, 30 seeds per task, 1,680 discovery outputs. The metrics are KL, logit difference and probability difference.

### Certified Interventional Fidelity (Asiaee, UAI 2026, [arXiv:2607.08349](https://arxiv.org/abs/2607.08349))

- **Method:** writes interpretability claims as causal estimands. Gives fixed-budget confidence intervals and anytime-valid confidence sequences, valid under optional stopping and adaptive, failure-directed sampling.
- **Results:** betting-based sequences cut certification cost 10–30×.
- **Overlap with NDL-H001 v2:** high on "explicit guarantees + detecting insufficient evidence + fewer interventions".
- **What it does not cover:** it certifies a **given** circuit or claim and does **not** recover interactions, so it gives no guarantee on support recovery or false discoveries over a set of interactions. Its Section 5 states it addresses estimation, not identification.

## Also relevant (found during the check)

- SPEX: Scaling Feature Interaction Explanations for LLMs — sparse Fourier interaction search ([arXiv:2502.13870](https://arxiv.org/abs/2502.13870)).
- Certified Interventional Fidelity — anytime-valid adaptive evaluation of causal claims ([arXiv:2607.08349](https://arxiv.org/abs/2607.08349)).
- Have Faith in Faithfulness (Hanna et al.) — EAP-IG ([arXiv:2403.17806](https://arxiv.org/abs/2403.17806)).
- Mechanistic Interpretability as Statistical Estimation: A Variance Analysis ([arXiv:2510.00845](https://arxiv.org/abs/2510.00845)).
- What Can Activation Patching Actually Establish? ([arXiv:2611.39166](https://arxiv.org/abs/2611.39166)).

## Implication for NDL-H001

Reducing combinatorial ablations (LASSO/Walsh), adaptive intervention selection and certification of given circuits or claims already exist in 2026 work.

The remaining candidate gap is **sample-efficient interaction recovery with certified error** (support recovery / false-discovery control). It sits between Epistatic Circuits (recovery, empirical r only) and Certified Interventional Fidelity (guarantees, no recovery).

This gap is **not yet shown to be open**. SPEX and the sparse Fourier / group-testing literature must be checked first.
