# INV-01.04 · Benchmark with planted interactions — preregistered design

**Status:** frozen design, committed before any INV-01.04 code or result exists. It must not be run until this commit has been reviewed and approved.

Any later change goes in a dated **Deviations** section at the end. The text above it is not edited.

## 1. Quantities (four different things)

| Symbol | Meaning | Value |
|--------|---------|-------|
| δ | Relevance threshold of one order ≤ 2 coefficient \|θ_S\| | 0.05 (with v ∈ [−1, 1]) |
| η | Relevance threshold of the aggregated omitted energy E_{>2} | 0.003 (10 % of the total energy T in mode E) |
| ε | Target precision (RMSE) of an estimate | primary {0.03, 0.01, 0.005}; secondary {0.002, 0.001} |
| α | Statistical risk allowed | 0.05 (primary), 0.01 |

**Primary error rate:** FWER over the order ≤ 2 family. FDR (stopped e-BH) is a secondary analysis. That order is fixed and does not change after results are seen.

**Known tension, recorded before running.** With v ∈ [−1, 1], a function made of s independent Walsh terms has max|v| = Σ|θ_S| (the ℓ₁ norm). So bounded functions with many terms have little energy: here T = 0.03. Relative to that scale, the approved absolute targets ε = 0.03 and 0.01 are coarse, which is why the secondary targets {0.002, 0.001} are added. Since evaluations-to-ε is interpolated over the budget M, the extra targets cost no extra runs.

## 2. Questions and metrics

| Question | Primary metric | Secondary metrics |
|----------|----------------|-------------------|
| **Q1** Cost at fixed precision | Evaluations needed for RMSE(Ê_{>2}) ≤ ε | CPU time, peak memory |
| **Q2** Dimension | Evaluations-to-ε as a function of n | Crossover n* between estimators |
| **Q3** Sparsity | RMSE of Ê_{>2}, and support recovery, vs s₂ and s₃ | Precision and recall of the recovered support |
| **Q4** Unmodelled energy | Power to detect E_{>2} ≥ η at level α | False-positive rate at E_{>2} = 0 |
| **Q5** Price of guarantees | R_cert = M_certified / M_point | FWER, abstention rate, fraction of coefficients correctly certified |

**Control C — metric-induced interactions.** Reported in every investigation: on the model ladder, W_k by level and Möbius max |c_S| by order, on the logit and on the probability.

## 3. Generator (spectrum planted, oracle independent of the estimators)

- **Evaluation.** Functions are evaluated directly from their planted coefficients: v(x) = Σ_S θ_S χ_S(x), at a cost of O(#terms) per mask. No 2ⁿ table is built when n > 16.
- **Truth.** It comes from the planted coefficients, never from an estimator. For n ≤ 12 the generator is cross-checked against an FWHT of the full table (a unit test).
- **Supports.** Drawn at random per repetition, disjoint across groups, with no repeated S.
- **Boundedness certificate.** The generator computes ℓ₁ = Σ|θ_S| and rejects any configuration with ℓ₁ > 1. It **never renormalises** after drawing, so a factor cannot drift silently. Each run records ℓ₁, T, E_{>2} and the energy per level.

### Mode E — fixed energy (used for Q1–Q4 and Pr6)

- Total energy T = E[v²] = 0.03, with θ_∅ = 0.
- Omitted energy E_{>2} goes to s₃ equal-magnitude order-3 terms. In P3, a further 0.002 is spread over 50 terms of order 4–6 and counts in E_{>2}.
- The remainder T − E_{>2} is split equally between order 1 (s₁ = 6 terms) and order 2 (s₂ terms). If s₂ = 0, it all goes to order 1.
- Factor levels and the ℓ₁ of each level, computed before running:

| Factor | Levels | Centre | ℓ₁ at each level (others at centre) |
|--------|--------|--------|--------------------------------------|
| n | 6, 10, 16, 32, 64, 128, 256, 1000 | 32 | 0.62 (does not depend on n) |
| s₂ | 0, 1, 5, 20, 30 | 5 | 0.49, 0.49, 0.62, 0.87, 0.98 |
| s₃ | 1, 2, 5, 20 | 2 | 0.59, 0.62, 0.69, 0.86 |
| E_{>2} | 0, 0.0015, 0.003, 0.006, 0.012 | 0.006 | 0.61–0.62 |
| M | 10², 10³, 10⁴, 10⁵, 10⁶ | 10⁴ | — |
| α | 0.05, 0.01 | 0.05 | — |

- **Infeasible, documented and not run:** s₂ = 50 (ℓ₁ = 1.15); s₂ = 100. At E_{>2} = 0 the s₃ terms are absent.
- **n = 6:** C(6,3) = 20 limits s₃ ≤ 20.
- **P3 at the centre:** ℓ₁ = 0.92.

### Mode A — fixed amplitude (used for certified support, Q5 and Pr3–Pr5)

- Planted order ≤ 2 terms have |θ| = 0.08, a gap of 0.03 above δ. All other order ≤ 2 coefficients are exactly 0.
- Omitted energy: s₃ = 2 order-3 terms with E_{>2} = 0.006.
- Centre: s₁ = 4, s₂ = 3. Sweep s₂ ∈ {0, 1, 3, 6}; ℓ₁ = 0.43, 0.51, 0.67, 0.91.
- **Infeasible:** s₂ = 8 (ℓ₁ = 1.07). Bounded functions cannot carry many large interactions. This limit is a property of the problem and will be reported as such.
- **P5 (threshold case):** two extra pairs with |θ| = δ = 0.05 exactly (ℓ₁ = 0.77 at the centre).

### P4 — wide gates (basis dependence; control only)

- AND and OR of k ∈ {3, 5, 8} components with amplitude 1. These are Möbius-sparse and Walsh-dense, with ℓ₁ ≤ 1 by construction.

### Model ladder (control C)

- Exact enumeration with n ≤ 16 hidden units: additive model with linear output, additive model with sigmoid output, and a 2-hidden-layer MLP ablating units of the first layer.

All masks are uniform; p-biased masks are out of scope.

## 4. Methods

**E_{>2}:**
- Krawtchouk U-statistic.
  - For M > 2·10⁴, where O(M²) compute is the cap, it uses the average of disjoint blocks of 2·10⁴. This is still unbiased, with larger variance.
- Finite differences at (−ρ, 0, ρ).
- Chebyshev interpolation of Stab_ρ, D ∈ {4, 6, 8} (our reconstruction; INV-01.03 lab 10).
- Stability upper bound, reported only as a bound.
- An order ≤ 2 sparse fit (LASSO-Walsh), with Ê_{>2} = Ê[v²] − Σ θ̂_S². This serves as the "sparse recovery" arm for Pr6.

**Detection (Q4):** reject "E_{>2} < η" when the batch lower bound exceeds 0.
- The m samples are split into 20 batches, a U-statistic is computed per batch, and a one-sided t lower bound is taken at level α. The decision is "relevant omitted energy" when that bound exceeds 0. Power is reported at E_{>2} ≥ η and false positives at E_{>2} = 0.
- Levels in (0, η) are reported but carry no requirement.
- This test is fixed-sample only. An anytime-valid version that keeps the √N₂ rate is open and is not attempted.

**Support:**
- exhaustive FWHT (n ≤ 16, reference);
- per-coefficient betting CS with Bonferroni over N₂ and the three-way decision (certified);
- plain Monte Carlo thresholded at δ (uncertified, for Q5);
- OLS on the order ≤ 2 design;
- LASSO-Walsh.
- SPEX/ProxySPEX are deferred to INV-01.05.

## 5. Definition of the price of certification (Q5, mode A)

- **Target:** label every order ≤ 2 coefficient with a gap ≥ 0.03 from δ as relevant or negligible, with family-wise error ≤ α. P5's threshold coefficients are excluded from the target and reported separately.
- **M_certified:** evaluations until the CS procedure has labelled every target coefficient, or until M_max.
- **M_point:** the smallest M on a fine grid at which thresholded Monte Carlo reaches empirical FWER ≤ α over the tuning seeds. That M is then re-checked on the evaluation seeds and reported with its own FWER.
- **R_cert = M_certified / M_point.**
- **Always reported alongside:**
  - the abstention rate (fraction "undetermined" at each M);
  - the fraction of coefficients correctly certified at each M.
  - A method that abstains on everything has zero errors and zero information. Both numbers are always shown.

## 6. Counting, seeds, budgets, censoring

- **Counted per estimate:**
  - evaluations requested, including those used for E[v²], g(0) and calibration;
  - unique masks evaluated;
  - wall time;
  - peak memory (tracemalloc).
- **Seeds:**
  - tuning seeds 0–99 are used only to choose hyperparameters: ρ for finite differences, D for Chebyshev, LASSO λ, and M_point. The choices are written to `results/tuning.json` before any evaluation run.
  - Evaluation seeds start at 1000 and never overlap with tuning seeds.
- **Repetitions:** R = 200 per cell, and 500 for FWER and false-positive checks (95 % binomial CI half-width ≈ 0.02 at 0.05).
- **Budget:** M_max = 10⁶ evaluations per estimate.
- **Censoring:** runs that reach M_max without reaching ε, or without labelling every target, are **kept**.
  - Evaluations-to-target is recorded as right-censored at M_max.
  - Results report the fraction that reached the target and the median of evaluations-to-target, which is "> M_max" if that fraction is under 50 %.
  - No run is excluded.

## 7. Predictions (fixed now; each can be refuted)

- **Pr1 (empirical rates):** at fixed precision,
  - the U-statistic needs ≈ c_U·√N₂/ε + c'_U/ε² evaluations;
  - finite differences need ≈ c_FD/ε⁴, independent of n.
  - **Prediction:** no crossover for n ≤ 1000 at any primary ε. Constants are fitted on n ≤ 16 and only then extrapolated.
- **Pr2:** Chebyshev interpolation reaches a given ε with fewer evaluations than finite differences at every n. The size of the gain is not predicted.
- **Pr3:** Bonferroni betting CSs keep empirical FWER ≤ α in every cell, judged by the upper end of the 95 % binomial CI. LASSO-Walsh, used as a classifier at δ, exceeds α in at least one mode-A cell.
- **Pr4:** in P5 the threshold coefficients end undetermined in ≥ 1 − α of the runs.
- **Pr5 (empirical, not a theorem):** at the mode-A centre, 1.5 ≤ R_cert ≤ 10. Across n, R_cert grows more slowly than linearly in log N₂.
- **Pr6:** at fixed n, T and E_{>2} (mode E), sparsity s₂ changes the RMSE of the U-statistic less than that of the sparse-recovery arm (LASSO-Walsh Ê_{>2}). The measure is the ratio RMSE(s₂ = 30)/RMSE(s₂ = 1) for each method.
- **Pr7:** on additive models, logit spectra have zero energy above order 1, up to 10⁻¹²; sigmoid outputs do not.

## 8. Decision rules

- **"A beats B at n":** A has the lower RMSE at equal M, and the 95 % bootstrap CIs over R repetitions do not overlap, at two consecutive budgets.
- **Coverage fails:** the lower end of the 95 % binomial CI of the empirical FWER exceeds α. The method is reported invalid in that cell and is not tuned afterwards.
- **Pr6 holds** if the U-statistic's RMSE ratio is closer to 1 than the sparse arm's, with non-overlapping bootstrap CIs.
- **Outcomes:** each prediction is reported as confirmed, refuted or inconclusive, with its numbers. Refuted predictions stay in the record.

## 9. Prerequisite for interpreting certification results

The betting CS on a grid uses the cell rule of INV-01.03 lab 09. Its argument is in the appendix. It is **our proof, not yet independently checked**.

- Results that depend on it (Pr3, Pr4, Q5) are reported as "conditional on Appendix A" until the proof has been reviewed.
- The benchmark asserts monotonicity of K⁺ and K⁻ on the grid at every step, and aborts if the assertion fails.

## 10. Outputs and out of scope

- **Outputs:**
  - `research/INV-01.04/run_benchmark.py`, using `src/ndl/walsh.py`;
  - `results/tuning.json`, written first;
  - `results/q1.json` … `results/q5.json` and `results/control.json`;
  - `RESULTS.md`, with deviations dated.
- **Out of scope:** GPT-2, SPEX reproduction (INV-01.05), any own method (INV-01.08), and non-uniform masks.

## Appendix A — Monotonicity and validity of the grid rule (our proof, pending review)

**Setting.**
- Observations x_i ∈ [0, 1]. Bets λ_i ≥ 0 are predictable: they depend only on x_1..x_{i−1}, and **not on m**.
- Clipping constant c ∈ (0, 1). For m ∈ [0, 1]:
  - λ_i⁺(m) = min(λ_i, c/m), and λ_i⁻(m) = min(λ_i, c/(1−m)), with c/0 = ∞;
  - K_t⁺(m) = Π_{i≤t} (1 + λ_i⁺(m)(x_i − m)), and K_t⁻(m) = Π_{i≤t} (1 − λ_i⁻(m)(x_i − m)).
- Hedged capital: M_t(m) = ½K_t⁺(m) + ½K_t⁻(m).

**Lemma 1.** Each factor of K⁺ is positive and nonincreasing in m. Each factor of K⁻ is positive and nondecreasing in m.
- *Positivity.* 1 + λ⁺(m)(x − m) ≥ 1 − λ⁺(m)·m ≥ 1 − c > 0.
- *Monotonicity on the unclipped part* (m ≤ c/λ): the factor is 1 + λ(x − m), with derivative −λ ≤ 0.
- *Monotonicity on the clipped part* (m > c/λ): the factor is 1 − c + c·x/m, nonincreasing because x ≥ 0.
- *Junction:* at m = c/λ both expressions equal 1 + λx − c, so the factor is continuous and nonincreasing on [0, 1].
- *K⁻:* the same argument with m ↦ 1 − m and x ↦ 1 − x.
- A product of positive nonincreasing functions is nonincreasing. ∎

**Lemma 2 (cell bound).** For m in a cell [a, b]: M_t(m) ≥ ½K_t⁺(b) + ½K_t⁻(a). This follows from Lemma 1. ∎

**Validity.**
- At the true mean m*, K⁺(m*) and K⁻(m*) are nonnegative martingales with initial value 1. Each factor has conditional mean 1 because λ is predictable, and is positive by Lemma 1. So M_t(m*) is too.
- By Ville's inequality, P(∃t: M_t(m*) ≥ 1/α) ≤ α.
- The grid rule discards a cell only if its lower bound ≥ 1/α. A discarded cell therefore cannot contain m* unless that event occurs. So the hull of the kept cells contains m* at all t with probability ≥ 1 − α. The running intersection of these hulls inherits the same event.
- **No interval property of {m : M_t(m) < 1/α} is used.**

**Hypotheses checked against the code (INV-01.03 lab 09).**
- λ_i = √(2 log(2/α)/(σ̂²_{i−1}·i·log(i+1))) uses only past data and i, not m.
- c = 0.5.
- The data are scaled to [0, 1] by y = (vχ_S + B)/(2B), with B = 1 ≥ max|v| (the ℓ₁ certificate).
