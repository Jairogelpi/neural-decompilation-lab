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
- **Lab 10 (b) is our reconstruction** of the Chebyshev-node idea, not Bogdanov–Taschin's exact algorithm.
- **The XOR network is a single 4-neuron model:** its sign-flip count (lab 03) is an illustration, not a frequency.
- **E[v²] and g(0) are given exactly** in some columns of lab 07. A real experiment must estimate them too.
- **The confidence sequence uses a finite grid,** so its bounds are accurate to about 0.001.
