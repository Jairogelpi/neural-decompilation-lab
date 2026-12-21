# NDL-H001 — Literature review (initial)

Last checked: 2026-12-21. "Verified" means the source exists and the claim matches what its public page or README states; the full papers have **not** been read yet.

| Work | Venue / date | Source | Claim checked | Status |
|------|--------------|--------|---------------|--------|
| Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees (Hadad, Katz, Bassan) | ICLR 2026 · arXiv Feb 2026 | [arXiv:2602.16823](https://arxiv.org/abs/2602.16823) | Circuit discovery with verifier-based guarantees | Verified |
| Active Circuit Discovery: A Multi-Action POMDP Agent for Causal Feature Identification in Transformer Attribution Graphs | MDPI *Symmetry* 18(6), 2026 | [doi:10.3390/sym18061043](https://doi.org/10.3390/sym18061043) | Adaptive intervention selection via POMDP / active inference | Verified (journal, not a top ML venue) |
| Certified Circuits: Stability Guarantees for Mechanistic Circuits (Anani et al.) | ICML 2026, PMLR 306 | [arXiv:2602.22968](https://arxiv.org/abs/2602.22968) | Certifies circuit stability under dataset edits | Verified |
| Epistatic Circuits: Exhaustive Interaction Decomposition of Transformer Circuits | Zenodo preprint, 2026-08-13 | [doi:10.5281/zenodo.21913332](https://zenodo.org/records/21913332) · [code](https://github.com/elliottower/epistatic-circuits) | Walsh–Hadamard decomposition, LASSO-Walsh discovery | Verified (not peer reviewed). Exhaustive sweeps cover circuits of 5–15 heads. **Not found:** the "20 components, 1,048,576 → 140 evaluations, r > 0.95" figures. Check in the paper before citing. |
| MechRL: Reinforcement Learning Agents Perform Circuit Discovery (Khadka) | arXiv May 2026; NeurIPS 2026 page | [arXiv:2605.26343](https://arxiv.org/abs/2605.26343) | RL agent (PPO) ablating GPT-2 small heads | Verified |
| Are We Recovering Mechanisms? Objective-Level Recovery Gaps in Mechanistic Interpretability (Geng et al.) | arXiv Oct 2026 | [arXiv:2610.02098](https://arxiv.org/abs/2610.02098) | Faithfulness metrics misrank circuits (EAP, EAP-IG, ACDC, Edge-SP) | Verified. Reported misranking rates seen: 13.2–24.4% (automated discovery) and 2.5–16.2% (InterpBench). **Not found:** the "9.4–41.2%, KL" range. Check in the paper. |
| MIB: A Mechanistic Interpretability Benchmark (Mueller et al.) | ICML 2025, PMLR 267 | [arXiv:2504.13151](https://arxiv.org/abs/2504.13151) | Benchmark for circuit and causal-variable localization | Verified |

## Also relevant (found during the check)

- SPEX: Scaling Feature Interaction Explanations for LLMs — sparse Fourier interaction search ([arXiv:2502.13870](https://arxiv.org/abs/2502.13870)).
- Certified Interventional Fidelity — anytime-valid adaptive evaluation of causal claims ([arXiv:2607.08349](https://arxiv.org/abs/2607.08349)).
- Have Faith in Faithfulness (Hanna et al.) — EAP-IG ([arXiv:2403.17806](https://arxiv.org/abs/2403.17806)).
- Mechanistic Interpretability as Statistical Estimation: A Variance Analysis ([arXiv:2510.00845](https://arxiv.org/abs/2510.00845)).
- What Can Activation Patching Actually Establish? ([arXiv:2611.39166](https://arxiv.org/abs/2611.39166)).

## Implication for NDL-H001

Reducing combinatorial ablations (LASSO/Walsh), adaptive intervention selection and circuit certification already exist in 2026 work. The remaining candidate — adaptive recovery with explicit error guarantees and detection of insufficient evidence — is **not yet shown to be novel**; Certified Interventional Fidelity must be checked first.
