# INV-01.03 · Experiments

| Setting | Value |
|---------|-------|
| Mask distribution | Uniform on {0,1}ⁿ in every lab. p-biased masks are not covered. |
| Encoding | A mask or subset is an integer bitmask; bit i = component i |
| Seeds | `numpy.random.default_rng(0)` in each notebook; the XOR network uses seed 42 as in INV-00 |
| XOR network metrics | Output logit z and probability p, per XOR input, under zero ablation (lab 03 also uses mean ablation) |
| Planted functions (lab 07) | n = 10: additive; + pairs; + one order-3 term; + small dense noise on orders ≥ 4 |
| Rate checks (labs 08, 10) | Random ±1 tables, n = 6–20, m = 200 samples, 200 repetitions; finite differences at ρ ∈ {0.1, 0.2, 0.4, 0.8}, 4000 pairs per point, 40 repetitions |
| Confidence sequences (lab 09) | Hedged betting CS (Waudby-Smith & Ramdas), α = 0.05, grid of 1000 candidate means, 300 series of 1000 Beta(2, 5) observations |

## Limits

- **Rates are only checked empirically,** for the stated n, m and ρ. They are not proofs.
- **Lab 10 is a partial reconstruction, not a reproduction.** Part (a) follows the abstract's random-sample estimator. Part (b) is our own version of the Chebyshev-node idea, not Bogdanov–Taschin's algorithm.
- **The XOR network is a single 4-neuron model:** its sign-flip count (lab 03) is an illustration, not a frequency.
- **Lab 07's starred columns use the full table** (exact g and E[v²]) to show bias. The practical estimators count all their evaluations and estimate E[v²] from them.
- **The confidence sequence uses a finite grid.**
  - Waudby-Smith & Ramdas (arXiv 2010.09686, Thm 3) prove the interval property only for the *max* hedged process. For the *sum* we use, they report it only empirically.
  - The grid rule therefore relies on monotonicity instead. This is our derivation from Thm 3's conditions (m-independent bets, clipping at c/m and c/(1−m)), with no published proof. The notebook asserts the monotonicity numerically.
