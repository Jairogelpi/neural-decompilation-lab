# INV-01.03 · Results

Values printed by the notebooks (seeded; `tests/test_inv0103_notebooks.py` checks that they reproduce).

## Exact identities (tests/test_walsh.py, 19 tests)

- FWHT = definition; both inverses are exact; Parseval holds.
- OR → Möbius (0, 10, 10, −10), Walsh (7.5, −2.5, −2.5, −2.5).
- Krawtchouk kernel identity for W_{≤2}; exact Stab_ρ, including negative ρ.
- Finite-difference leakage formula; unbiasedness of the tail U-statistic.

## XOR network (labs 02, 03, 05)

- **The logit is additive in the masks:** its largest Möbius coefficient of order ≥ 2 is 0, and W_k(z) = 0 for k ≥ 2 on all four inputs.
- **The probability is not:** its Möbius coefficients of orders 2–4 reach 0.60, 1.11 and 1.13.
- **Zero vs mean ablation:** 3 of 24 order-2 Walsh coefficients of p change sign. This is one network, so it is an illustration.

## Tail estimators (lab 07, n = 10, ρ = 0.3, 30 repetitions)

Evaluations of v per estimate: U-statistic **300**; finite differences **120,000** (3 points × 2·10⁴ pairs × 2). Both estimate E[v²] from their own evaluations. The columns marked * use the full table (exact g and E[v²]), so they show bias and are not practical estimators.

| Function | E_{>2} | U-statistic | Upper bound* | Finite diff.* | Finite diff., estimated |
|----------|--------|-------------|--------------|---------------|-------------------------|
| additive | 0 | −0.0016 ± 0.027 | 0.072 | 0.0000 | 0.0009 ± 0.023 |
| + pairs | 0 | 0.0006 ± 0.032 | 0.130 | 0.0000 | −0.0051 ± 0.034 |
| + order 3 | 0.0225 | 0.0238 ± 0.028 | 0.153 | 0.0205 | 0.0151 ± 0.029 |
| + dense | 0.0357 | 0.0423 ± 0.030 | 0.166 | 0.0333 | 0.0340 ± 0.038 |

- **U-statistic:** unbiased. With m = 300 its standard deviation (≈ 0.03) is as large as the signal.
- **Finite differences:** biased **downwards** even with exact g (0.0205 < 0.0225, the gap being ρ²W₃), so they cannot serve as an upper bound on omitted energy.
  - With 400× more evaluations than the U-statistic they are no more precise at n = 10. Their only advantage is that their cost does not grow with n.
- **Stability upper bound:** valid, but 5–10× loose.

## Rates (labs 08, 10)

- **Tail U-statistic:** sd·m/√N₂ = 3.42, 1.68, 1.55, 1.47 for n = 6, 10, 14, 18. It tends to the predicted √2 ≈ 1.41 once the second-order term dominates, so **the √N₂/m rate is consistent in this range**.
- **W₁ U-statistic:** sd·m/√n = 2.17, 1.35, 1.42, 1.48 for n = 8, 12, 16, 20. This is consistent with the √n/m term that Bogdanov–Taschin prove necessary.
- **Finite differences:**
  - log–log slope of the sd vs ρ: −1.93 (predicted −2);
  - slope of the exact bias: +2.00 (predicted +2);
  - together these support the ≈ 1/ε⁴ cost derived in the audit.
- **Chebyshev interpolation (lab 10 b, our partial reconstruction, not a reproduction of Bogdanov–Taschin), n = 12:**
  - With exact g, the W₂ error falls from 5.9·10⁻² (D = 2) to 8.1·10⁻⁵ (D = 8).
  - With 2·10⁴ pairs per node, the W₂ standard deviation is 0.018 (D = 4) and 0.047 (D = 8): lower bias, more variance.

## Confidence sequences (lab 09)

- The CS is computed on a 1001-point grid with a conservative cell rule. K⁺ is nonincreasing and K⁻ nondecreasing in m, so a cell is discarded only if a lower bound on the capital inside it reaches 1/α. No interval assumption is needed. The notebook asserts the monotonicity at every step.
- Miscoverage at any time over 1000 steps:
  - betting CS: **0.027** (guarantee ≤ 0.05);
  - a classical 95 % interval recomputed at every step: **0.517**.
- **Three-way decision** (δ = 0.1, Bonferroni over 5 coefficients, budget 2·10⁴):
  - θ = 0.30 → relevant at t = 53;
  - θ = 0.12 → relevant at t = 3757;
  - θ = 0.02 → negligible at t = 327;
  - θ = 0.00 → negligible at t = 229;
  - θ = δ = 0.10 → undetermined (budget exhausted), as predicted.
