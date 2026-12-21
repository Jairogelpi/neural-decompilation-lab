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

---

## Addendum 1 — 2026-12-21 (before any run)

This addendum answers the review of commit 5534925. Sections 1–10 and Appendix A above are kept unchanged. Where they disagree with this addendum, **the addendum applies**. No benchmark code has been written and no evaluation experiment has run.

**Appendix A.** Approved, conditional on the code meeting its hypotheses. The benchmark asserts them at run time (see A1.6).

### A1.1 Labels at the exact threshold (corrects §1 and §5)

| True value | Correct label |
|------------|---------------|
| \|θ_S\| > δ | relevant |
| \|θ_S\| < δ | negligible |
| \|θ_S\| = δ | none: only abstention ("undetermined") is correct |

The certified rule is strict:
- **relevant** iff the confidence set is disjoint from [−δ, δ];
- **negligible** iff it lies inside (−δ, δ).

So at |θ| = δ every label is an error, and P5 measures exactly this.

### A1.2 Certified decision without a grid (replaces the grid CS in the benchmark)

Lemma 1 lets each decision be made from the capital at **two points**. Notation:
- y = (vχ_S + 1)/2 ∈ [0, 1];
- d± = (1 ± δ)/2 are the images of ±δ;
- level α' = α/N₂ (Bonferroni).

Decisions:
- **relevant (+):** ½K_t⁺(d₊) ≥ 1/α'. Then every m ≤ d₊ has M_t(m) ≥ ½K_t⁺(m) ≥ ½K_t⁺(d₊) ≥ 1/α'.
- **relevant (−):** ½K_t⁻(d₋) ≥ 1/α'.
- **negligible:** ½K_t⁻(d₊) ≥ 1/α' **and** ½K_t⁺(d₋) ≥ 1/α'.

**Validity.** On the event {∀t: M_t(m*) < 1/α'}, which has probability ≥ 1 − α' by Ville, no wrong label is ever given. This follows from Lemma 1 alone, with no grid and no interval property. Bonferroni over N₂ coefficients gives FWER ≤ α.
- The rule is slightly more conservative than the full hedged CS, because each side uses only half of the capital.
- The 1001-point grid CS stays in INV-01.03 as a teaching tool. It is not used in INV-01.04.

### A1.3 Q4 split into two tests (corrects §4 "Detection")

| Test | Null | Reject when | False positives measured at |
|------|------|-------------|-----------------------------|
| Presence | E_{>2} = 0 | batch lower bound > 0 | E_{>2} = 0 |
| Relevance | E_{>2} ≤ η | batch lower bound > η | E_{>2} = η (boundary) and E_{>2} = 0.0015 |

- **Power:** presence is measured at every E_{>2} > 0; relevance at E_{>2} ∈ {0.006, 0.012}.
- **Batch t:** 20 batches, one-sided t lower bound at level α. This is an **approximate fixed-sample reference**, with no exact level-α guarantee for bounded functions. Its empirical size is reported and judged with the rule of A1.4. It is never described as a guarantee.
- There is no anytime-valid version (open question).

### A1.4 Coverage verdicts (corrects §8 and Pr3)

Each cell gets one of three verdicts, from the Wilson 95 % interval [L, U] of the empirical FWER:

| Verdict | Condition |
|---------|-----------|
| evidence of conservative coverage | U < α |
| evidence of violation | L > α, at the multiplicity-adjusted level below |
| inconclusive | otherwise |

- A Wilson interval that contains α is **not** evidence of violation.
- **Multiplicity:** violation claims are tested at level 0.05/C, where C is the number of cells assessed for that method. The interval is a Wilson interval at 1 − 0.05/C.
- **Pr3 confirmed:** no cell of the certified method shows violation, **and** LASSO-Walsh (as a δ-classifier) shows violation in at least one mode-A cell.
- **Pr3 refuted:** the certified method shows violation in any cell.
- **Pr3 inconclusive:** otherwise.
- The simulation does not replace the mathematical guarantee; it checks that the implementation meets its hypotheses.

### A1.5 The full U-statistic is computed exactly for every budget (corrects §4 and Pr1)

Since Σ_{i,j} v_i v_j K₂(x_i ⊕ x_j) = Σ_{|S|≤2} A_S², with A_S = Σ_i v_i χ_S(x_i):

    U = mean(v²) − ( Σ_{|S|≤2} A_S² − N₂ Σ_i v_i² ) / (m(m−1)).

- The order-2 sums A_S are the off-diagonal entries of the Gram matrix Sᵀ diag(v) S, where S is the ±1 mask matrix.
- Cost is O(m·n²), streamed in chunks with O(n²) memory. The identity was checked numerically against the direct O(m²n) formula on m = 300, n = 10.
- **So the block estimator of §4 is not used.**

Variances, for the record (Hoeffding decomposition):
- full: Var U_M = 4σ₁²/M + 2σ₂²/(M(M−1));
- blocks of size b (not used): Var Ū = 4σ₁²/M + 2σ₂²/(M(b−1)), whose second-order term decays like 1/M rather than 1/M².

**Pr1 applies to the full estimator only.** If a block estimator is ever needed, it gets its own prediction, with the second term ∝ σ₂²/(M·b).

A side result of the identity: the U-statistic is exactly the sum over |S| ≤ 2 of the unbiased estimators (A_S² − Σ v_i²)/(m(m−1)) of θ_S². This is recorded as a fact; it is not part of any prediction.

### A1.6 Metrics, defined at the right level (corrects §2 and §6)

- **(a) Budget to reach an aggregate RMSE (Q1, Q2).**
  - RMSE(M) = √((1/R) Σ_r (Ê_r(M) − E_r)²) is computed at each budget level over the R repetitions.
  - M_ε is found by log–log interpolation between adjacent levels. If RMSE(M_max) > ε, M_ε is reported as "> M_max"; this censoring applies to the curve, not to individual runs.
  - The CI comes from a paired bootstrap over repetitions (the whole curve is recomputed in each resample).
- **(b) P(|Ê − E| ≤ ε) at each M**, per method.
- **(c) Evaluations to complete a certified classification (Q5).** This is per run, right-censored at that run's M_max. Results report the fraction completed and the Kaplan–Meier median.
- **Nested budgets.** Within one repetition, smaller budgets use the first M masks of the same sequence, so a single pass gives the whole curve. Estimates at different M within a run are therefore correlated. CIs always resample whole repetitions.
- **Runtime assertions.** At every update the benchmark asserts:
  - monotonicity of K⁺/K⁻;
  - that λ depends only on past data;
  - that y ∈ [0, 1];
  - that ℓ₁ ≤ 1.

### A1.7 Paired comparisons (corrects §8)

- In each repetition, all methods see the same planted function (same seed). Methods that use the same query type also share the same mask sequence.
- "A beats B" requires that the 95 % paired-bootstrap CI of the **difference** (in RMSE at equal M, or in log M_ε) excludes 0 at two consecutive budgets. Overlap of marginal CIs is no longer used.
- Pr6 uses the paired-bootstrap CI of the difference between the two methods' RMSE ratios.

### A1.8 Computational limits per method (fixed now)

**Machine.**
- 12 logical CPUs, 15.7 GB RAM; only 1.5 GB was free when this was measured.
- **Caps per worker:** RAM ≤ 2 GB, at most 6 workers.
- Masks are held in chunks of 10⁵ × n int8 and never stored whole.

| Method | Memory | Feasible where | Infeasible (recorded, not run) |
|--------|--------|----------------|--------------------------------|
| Planted evaluation | O(chunk) | all n, all M | — |
| U-statistic (Gram identity) | O(n²) | all n, all M | — |
| Finite differences, Chebyshev | O(chunk) | all n, all M | — |
| Dense design for OLS/LASSO (float64) | M·N₂·8 B ≤ 2 GB, so M ≤ 2.5·10⁸/N₂ | n ≤ 32: M ≤ 10⁵; n = 64: M ≤ 10⁵; n = 128: M ≤ 10⁴ | n = 32 at M = 10⁶; n = 64 at M = 10⁶; n = 128 at M ≥ 10⁵; all of n ≥ 256 |
| OLS (also needs M ≥ N₂) | as above | as above, M ≥ N₂ | n = 64 at M < 2081; n = 128 at M < 8257 |
| Certified two-point CS | O(N₂) | n ≤ 64 (N₂ ≤ 2081) | n ≥ 128 (time; not planned) |
| Exhaustive FWHT | 2ⁿ | n ≤ 16 | n > 16 |

- **LASSO-Walsh** uses scikit-learn's coordinate descent (scikit-learn to be pinned in requirements.txt), only for n ≤ 64 as in the table.
- **Planned use:** LASSO-Walsh only at n = 32 (Q3, Pr6, Pr3's LASSO cell).
- **Reduced budgets, chosen to fit the time:**
  - finite differences and Chebyshev run at n ∈ {6, 32, 256, 1000} only (their cost does not depend on n);
  - the Q3, Q4 and Q5 M_point searches use M ≤ 10⁵;
  - P5 runs are capped at M = 10⁵.

### A1.9 Estimated total (evaluation seeds; tuning adds ≈ 30 %)

The unit costs were measured on this machine with random data, not with benchmark runs:
- 8.4 µs per evaluated mask (110 planted terms, n = 1000);
- 4.9·10⁻⁵ s per mask for the Gram update at n = 1000, scaling with n²;
- 7.1 s per 10⁴ steps of the two-point CS at N₂ = 8257.

| Block | Runs | Evaluations | CPU hours |
|-------|------|-------------|-----------|
| Q1/Q2 U-statistic (8 values of n, nested to 10⁶) | 1,600 | 1.6·10⁹ | 6.7 |
| Q1/Q2 finite differences + Chebyshev (4 values of n) | 3,200 | 3.2·10⁹ | 7.5 |
| Q3 sweeps, U-statistic (14 configs, M ≤ 10⁵) | 2,800 | 2.8·10⁸ | 0.7 |
| Q3/Pr6 LASSO arm (n = 32) | 1,000 | 1.1·10⁸ | 3.1 |
| Q4 detection (6 configs, R = 500) | 3,000 | 3.0·10⁸ | 0.7 |
| Q5 certified (8 configs, R = 500, ≈ 2·10⁴ steps each, assumed) | 4,000 | 8.0·10⁷ | 1.3 |
| P5 threshold (capped at 10⁵) | 500 | 5.0·10⁷ | 0.7 |
| Q5 M_point search | 4,000 | 4.0·10⁸ | 0.9 |
| **Total (evaluation)** | **20,100** | **6.0·10⁹** | **21.5** |
| **With tuning seeds** | | | **≈ 28** |

- **Wall time:** about 5 h with 6 workers, provided about 12 GB of RAM is free.
- **Peak memory:** below 2 GB per worker by construction. The largest single object is the 10⁵ × 1000 chunk as float32 (0.4 GB).
- **Largest uncertainty:** the number of steps Q5 needs to finish. If it is 10× larger, Q5 costs about 13 CPU hours.
- **Abort rule:** if the tuning phase shows that any block will exceed 3× its estimate, the benchmark stops and its budget is revised in a new dated addendum before evaluation seeds are used.

## Addendum 2 — 2026-12-21 (implementation decisions, fixed before tuning)

These choices are made while implementing (`bench.py`, `run_benchmark.py`), before any tuning or evaluation run. They do not change the questions, predictions or decision rules.

1. **Crossing rule for M_ε (A1.6 a).**
   - M_ε is the budget at which the aggregate RMSE curve falls below ε **and stays below** at every larger budget: the last down-crossing.
   - It is interpolated log–log on that segment.
   - If RMSE(M_max) > ε, the curve is censored at M_max. If the curve is already below ε at the smallest budget, that budget is reported.
   - This rule decides multiple crossings of non-monotone curves.
2. **Mechanisms for Q1/Q2.**
   - P2 is used at every n.
   - P3 is run only at n = 32, because it is infeasible at n = 6: only 22 sets of order 4–6 exist, and 50 are needed.
3. **Q3 support recovery.**
   - Monte Carlo: the top-(s₁ + s₂) coefficients by |θ̂_S|, computed from the same masks as the U-statistic.
   - LASSO: its nonzero set.
   - Both are scored by precision and recall against the planted order-1/2 support.
4. **P4 (wide gates).**
   - The Walsh ℓ₁ of OR on k = 3 is 1.75 > 1, while |v| ≤ 1 because the gate is Boolean. The ℓ₁ certificate needs independent supports and does not apply here.
   - P4 is therefore analysed only from its exact table (control): numbers of nonzero Walsh and Möbius coefficients. It is never sampled.
5. **Tuning grids and selection rules** (tuning seeds only).
   - Finite differences: ρ ∈ {0.1, 0.2, 0.3, 0.5, 0.7}.
   - Chebyshev: r ∈ {0.5, 0.7, 0.9} for each D.
   - Stability bound: ρ ∈ {0.3, 0.5, 0.7, 0.9}.
   - For each budget M, the estimators use the argmin of aggregate RMSE, and the bound uses the smallest mean value.
   - LASSO: α ∈ {3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³}. It uses tuning seeds 0–19 only (cost). α_E minimises RMSE of Ê_{>2}; α_cls minimises the mean number of wrong δ-labels.
   - M_point: the last down-crossing of empirical FWER ≤ α on a 30-point log grid from 10² to 10⁵, over seeds 0–99. If FWER never falls below α, it is censored and reported as none.
6. **Random streams.**
   - `SeedSequence(entropy = seed, spawn_key = (block, config, …))`.
   - The planted function is keyed by seed and configuration only, so every method of one repetition sees the same function.
   - Tests use seeds 500–999, disjoint from tuning (0–99) and evaluation (≥ 1000).
7. **LASSO intercept.** The response is centred at its sample mean. The ±1 features have mean ≈ 0, so the intercept equals the sample mean up to O(1/√M).
8. **α as a factor in Q5:** one extra certified configuration at n = 32 with α = 0.01. Q4 is run at α ∈ {0.05, 0.01}.
9. **Engineering.**
   - One BLAS thread per process; mask chunks capped at 128 MB of float64 signs.
   - Unique masks are counted by `np.packbits` and `np.unique`.
   - Each finished task is appended to a `.jsonl` file, and re-running skips finished tasks.
   - `eval` refuses to run without `--approved`.
10. **Planned evaluation tasks:** 17,201 (the Addendum 1 estimate was 20,100). Q4 has 5 configurations, not 6. The block layout is in `run_benchmark.py: eval_blocks()`.

## Addendum 3 — 2026-12-21 (tuning done; budget measured; no evaluation seeds used)

**Tuning.**
- Seeds 0–99; LASSO used seeds 0–19 (Addendum 2.5). Wall time: 824 s, with 4 workers for the light blocks and 1 worker for LASSO.
- Hyperparameters are frozen in `results/tuning.json`; raw records are in `results/tuning/*.jsonl`.
- **Optima at the edge of the grid.** These tuned values sit at an edge of their preregistered grid:
  - Chebyshev r = 0.9, for every D and M;
  - stability bound ρ = 0.9, for every M;
  - finite differences ρ = 0.7, for M ≤ 10⁴;
  - LASSO classifier α = 3·10⁻⁵, for every M.
- The grids are **not** widened here, and the evaluation uses the frozen values. Any grid widening needs a new addendum and a fresh tuning run on seeds 0–99. These baselines may therefore be somewhat under-tuned. Results must report this, because it makes the comparisons favour the U-statistic.
- **LASSO convergence.** scikit-learn reported `ConvergenceWarning`s at the smallest α (max_iter = 5000, tol = 10⁻⁶). They are recorded, not fixed.
- **M_point.** These are the evaluations at which empirical FWER ≤ 0.05 on seeds 0–99, under the last down-crossing rule: n = 6/10/16 → 329; n = 32/64 → 417; s₂ = 0/1 → 259; s₂ = 6 → 529.

**Budget.** The measurement covered every evaluation configuration on tuning seeds 98–99. Details are in `results/budget.json`.

| Block | Runs | Measured CPU-h | A1.9 CPU-h | Ratio | Peak RSS / process |
|---|---|---|---|---|---|
| Q1/Q2 U-statistic | 1,800 | 9.8 | 6.7 | 1.46 | 0.51 GB |
| Q1/Q2 chosen queries | 1,000 | 6.1 | 7.5 | 0.81 | 0.52 GB |
| Q3 (U-stat + LASSO) | 2,400 | 2.0 | 3.8 | 0.53 | 1.28 GB |
| Q4 | 2,500 | 1.8 | 0.7 | 2.52 | 0.09 GB |
| Q5 certified | 4,500 | 1.4 | 1.3 | 1.11 | 0.67 GB |
| P5 | 500 | 0.16 | 0.7 | 0.23 | 0.20 GB |
| Q5 point | 4,000 | 0.15 | 0.9 | 0.17 | 0.13 GB |
| Pr3 LASSO classifier | 500 | 0.98 | — | — | 1.28 GB |
| **Total** | **17,201** | **22.4** | **21.5** | **1.04** | |

- **Abort rule:** no block exceeds 3× its estimate, so the benchmark does not abort.
- Q4 (2.5×) is the closest to the limit. It is also the least precisely measured: 2 repetitions per configuration, run under concurrent load.
- Certification finished after 2,000–6,000 steps in every measured run, against the ≈ 2·10⁴ assumed in A1.9.
- **Memory limits parallelism.** LASSO processes peak at about 1.3 GB each, and the other processes at ≤ 0.7 GB. With the currently free RAM (≈ 1.8 GB), the evaluation can safely run only 1 LASSO worker plus 1 light worker, which means about 11–20 h wall time. With ≈ 8 GB free, 6 light workers fit, plus 1 LASSO worker, which means about 4–5 h.
- The evaluation remains blocked until the tests, `tuning.json` and this budget are reviewed (`run_benchmark.py eval` needs `--approved`).

## Addendum 4 — 2026-12-21 (answers the pre-evaluation audit of 88a6927; fixed before re-tuning)

The audit found the mathematics correct, but blocked evaluation for five reasons:
- paired comparisons were not implemented as A1.7 requires;
- the price of certification included chunking overhead;
- no trivial comparator existed;
- the budget in evaluations was under-reported;
- memory safety was insufficient.

Everything below is fixed **before** re-running tuning. The tuning records of Addendum 3 are superseded: the random streams changed and the grids were widened. No evaluation seed has been used.

### A4.1 Shared streams and chunk-invariant masks (A1.7)

- **Chunk-invariant masks.** Masks are built from one raw 64-bit draw per 64 components (`random_raw`, then `unpackbits`). The sequence does not depend on how calls are chunked. This is tested at n = 6, 10, 16, 64 and 100. The old `integers(..., int8)` sequence did depend on chunking for n = 6 and 10.
- **Random-sample methods share masks.** These methods are the U-statistic, the certified CS, thresholded Monte Carlo, LASSO/OLS and the Q4 batches. They use **one mask stream per (function, n, seed)**, keyed by the planted function and not by the block or method. Every random-sample method on the same function therefore sees the same masks, as nested prefixes.
  - Example: the Q5 certified run and the M_point run at n = 32 share masks.
  - The α = 0.01 certified configuration shares the masks of α = 0.05.
  - The Q4 bounds at α = 0.05 and α = 0.01 come from the same masks.
- **Chosen-query methods do not share observations with random-sample methods.** These are finite differences, Chebyshev and the stability bound. Their pairs (x, y) depend on the node ρ, and the node depends on the method and on the tuned value at each budget.
  - Each (method family, budget) has its own stream.
  - Within a stream, every node has two child streams: base masks and flips. The pairs therefore do not depend on chunking.
  - Tuning values of one family share the stream (common random numbers across ρ or r).
  - All methods share the planted function, so every comparison is still paired by function and seed.

### A4.2 Price of certification: exact vs executed (Q5, Pr5)

Two quantities are recorded per run:
- **M_cert_exact:** the first step at which every target coefficient is labelled, max_S t_S;
- **M_cert_executed:** the evaluations consumed. Completion is checked once per chunk of 2,000, so executed − exact < 2,000.

R_cert = KM-median(M_cert_exact) / M_point is the **primary** measure (the price of the mathematics). The executed version is always reported next to it. In P5, threshold coefficients are observed until the target set is certified (or 10⁵), not necessarily for 10⁵ evaluations.

### A4.3 Negative control: the zero estimator

- Ê_{>2} ≡ 0 costs no evaluations, and its RMSE is √mean(E²) (0.006 in P2/P3).
- It is reported in every Q1/Q2 cell.
- An ε is **informative** for a cell only if the zero estimator's RMSE is above ε. In P2 this holds for 0.005, 0.002 and 0.001, but not for 0.03 or 0.01.
- All preregistered ε are kept. Verdicts that need a method to be *better* only count informative cells (A4.6).

### A4.4 LASSO and OLS

- **Centring.** Both the features and the response are centred. The intercept is v̄ − Φ̄·θ̂. This is tested on a biased sample.
- **Same call in tuning and evaluation.** Both fit the full α path, and evaluation selects the frozen α from it.
- **Iterations.** max_iter = 20,000 and tol = 10⁻⁶.
- **Diagnostics.** ConvergenceWarnings and iterations are recorded per fit.
- **Ties.** Ties in the tuning score go to the **largest α** (the most regularised). This matters because in Addendum 3 every α had zero wrong labels, and the old code took the first value, 3·10⁻⁵.
- **OLS** is added as a reference by chunked normal equations (memory O(N₂²)), in the Q3 LASSO configurations and the Pr3 cell, only when M ≥ N₂. It is descriptive, and no prediction uses it.
- **If LASSO performs well enough that Pr3 is inconclusive or refuted, that result stands.** Scenarios are not changed afterwards.

### A4.5 Grids widened (edge optima of Addendum 3)

- Finite differences ρ: {0.1, 0.2, 0.3, 0.5, 0.7, **0.8, 0.9**}.
- Chebyshev r: {0.5, 0.7, 0.9, **0.95, 1.0**}.
- Bound ρ: {0.3, 0.5, 0.7, 0.9, **0.95, 0.99**}.
- LASSO α: {**10⁻⁵**, 3·10⁻⁵, 10⁻⁴, 3·10⁻⁴, 10⁻³, 3·10⁻³, **10⁻²**}.
- **Chebyshev D** is now tuned as §6 asks. It is the D with the smallest mean over budgets of log RMSE, each at its tuned r, and it is the D used by Pr2.
- **M_point** is also tuned for α = 0.01 at n = 32 (FWER ≤ 0.01), so that the α = 0.01 certified configuration is compared at the same risk. That configuration is added to Q5-point.
- Tuning re-runs on seeds 0–99 (LASSO: 0–19).
- Values still at an edge are listed in `tuning.json:edge_optima` and reported as such. Further widening would need another addendum.

### A4.6 Analysis program and verdict rules, frozen now (`analyze.py`)

`analyze.py` writes the results files:
- `q1.json`, which covers Q1 and Q2: all n;
- `q3.json`, `q4.json`, `q5.json` and `control.json`;
- `verdicts.json`.

The bootstrap uses B = 2000, resampling whole repetitions (seeds) jointly across paired methods, with seed 20261221. The rules:

- **Pr1.**
  - Cells: n ∈ {6, 32, 256, 1000} (P2) × primary ε.
  - Each cell uses the paired-bootstrap CI of log₁₀ M_ε(U) − log₁₀ M_ε(FD), where censored = ∞, and cells with both curves censored are uninformative.
  - **Refuted** if FD is significantly cheaper in any cell.
  - **Confirmed** if no cell refutes and U is significantly cheaper in every *informative* cell.
  - Otherwise **inconclusive**.
  - Descriptive part: c_U and c'_U are fitted on n ≤ 16 (uncensored M_ε above the first budget, relative non-negative least squares). Observed/predicted ratios are reported for n > 16.
- **Pr2.** The same rule with Chebyshev at the tuned D in place of U. The A1.7 "beats" rule (RMSE at equal M, two consecutive budgets) is reported for U vs FD, Cheb vs FD and U vs Cheb.
- **Pr3.**
  - Certified cells: the 9 Q5 configurations plus P5 (C = 10). The FWER counts every wrong label, threshold coefficients included.
  - LASSO cells: M ∈ {10³, 10⁴, 10⁵} (C = 3).
  - Verdicts follow A1.4.
  - **Refuted** if any certified cell shows violation; **confirmed** if none does and at least one LASSO cell does; else **inconclusive**.
  - Results are reported as conditional on Appendix A. "No violation detected" is never reported as proof of coverage.
- **Pr4.** The decided fraction is the share of P5 runs in which any threshold coefficient got a label. **Confirmed** if its Wilson-95 upper bound is < α; **refuted** if its lower bound is > α; else **inconclusive**.
- **Pr5.**
  - **Centre:** the bootstrap CI of R_cert (exact) at n = 32. Confirmed if it lies within [1.5, 10]; refuted if it lies entirely outside; else inconclusive.
  - **Growth:** the slope of log R_cert on log log N₂ over n ∈ {6, 10, 16, 32, 64}. Confirmed if its CI is < 1; refuted if its CI is > 1.
  - **Overall:** refuted if either part is refuted; confirmed if both are confirmed; else inconclusive.
- **Pr6.**
  - stat = |r_U − 1| − |r_LASSO − 1| at M = 10⁴, where r = RMSE(s₂ = 30)/RMSE(s₂ = 1).
  - **Confirmed** if its paired CI is < 0; **refuted** if it is > 0; else **inconclusive**.
- **Pr7.**
  - **Confirmed** if both additive logit spectra have energy above order 1 of at most 10⁻¹², and the sigmoid probability spectrum has more.
  - **Refuted** otherwise.
- **Q4 sizes** (presence at E = 0; relevance at E = η and at 0.0015) get A1.4 verdicts with C = the number of size cells. Power is descriptive.

### A4.7 Records, timing and resume

- **Every record contains:**
  - truth, ℓ₁, energy per level and generator metadata;
  - evaluations and unique masks;
  - wall **and** CPU time, per method and per budget (cumulative for nested curves);
  - the peak RSS of the process and the effective number of BLAS threads.
- **Peak RSS** is the Windows PeakWorkingSetSize or Linux ru_maxrss. It is a per-process peak, so it is exact per task only in the `budget` phase, which uses one fresh process per task.
- **Version hash.** Records carry the hash of `bench.py` + `run_benchmark.py` (+ `tuning.json` when used). A results folder holding records of another version is refused, so versions never mix.

### A4.8 Execution safety

- **Workers:** at most 6, enforced in code (the default is min(6, CPUs − 2)).
- **Admission by free RAM:** workers × measured peak plus a 512 MB margin must fit in the free RAM. The measured peaks are 750 MB light and 1,400 MB LASSO.
- **LASSO tasks** run in a separate single-worker pool, after the light pool.
- **Stop conditions:** the run stops if a process peak exceeds 2 GB or if a worker reports more than 1 BLAS thread.
- **BLAS threads** are forced through environment variables (overriding previous values) and `threadpoolctl`.

### A4.9 Deferred, and corrections to the text

- **FDR (stopped e-BH)** is **deferred** to a later investigation. It is not implemented in INV-01.04, and the primary rate stays FWER.
- **Stability bound.** The population inequality E_{>2} ≤ (E[v²] − Stab_ρ)/(1 − ρ³) holds. Its Monte Carlo plug-in is a noisy estimate and can fall below E_{>2}. The fraction of runs where it does is reported, and it is never called a guaranteed bound.
- **Budget in evaluations.** One chosen-query task runs 5 methods × 5 separate budgets. The projected total is therefore ≈ 8.6·10⁹ evaluations, not 6.0·10⁹ (+44 %). The new budget measurement (Addendum 5) reports evaluations per block.
- **Correction to §1/§3 and Addendum 2.4: the ℓ₁ bound.** max|v| ≤ ℓ₁ always holds for any Walsh expansion, by the triangle inequality. Independent supports only make it attainable (equality). For OR on k = 3, ℓ₁ = 1.75 is a valid but loose bound, since max|v| = 1. P4 stays control-only, analysed from its exact table.
- **Correction to §3 (P4).** AND is Möbius-sparse (1 non-zero coefficient). **OR is not**: it has 2ᵏ − 1 non-zero Möbius coefficients (7 for k = 3, as `gate_sparsity` shows). Both are Walsh-dense.

## Addendum 5 — 2026-12-21 (re-tuning and budget under Addendum 4; no evaluation seeds used)

**Tuning.**
- Seeds 0–99 (LASSO: 0–19); records version `1dc85e3785d8`; 2,036 s wall time.
- The RAM guard admitted only 2 workers for the light pool (2.2 GB free at launch).
- A bug in the tie-break (`argmin_first` failed on negative scores, i.e. log RMSE) was fixed **after** the tasks ran. The fix touches only the summary function, not the task code, so the records were summarised again without re-running. `tuning.json` stores both `records_version` and the code `version`.
- **Frozen values:**
  - finite differences ρ = 0.9, 0.8, 0.7, 0.5, 0.3 for M = 10²…10⁶;
  - Chebyshev r = 1.0 for every D and M, with **D = 4**;
  - stability bound ρ = 0.99 (0.95 at M = 10³);
  - LASSO α_E = 3·10⁻⁵, 10⁻³, 10⁻⁴, 3·10⁻⁵ for M = 10²…10⁵;
  - LASSO α_cls = 10⁻² at every M. This value is a **tie**: zero wrong labels, resolved to the largest α by A4.4.
- **M_point:**
  - n = 6/10/16 → 329; n = 32/64 → 417;
  - s₂ = 0 → 204; s₂ = 1 → 259; s₂ = 6 → 529;
  - n = 32 at α = 0.01 → 529.
- There were no LASSO ConvergenceWarnings with max_iter = 20,000.
- **Optima still at an edge** (`edge_optima`):
  - Chebyshev r = 1.0 and bound ρ = 0.99 are at, or next to, the natural limit ρ ≤ 1, so these grids cannot be widened further in a meaningful way;
  - finite differences ρ = 0.9 at M = 10² only;
  - LASSO α_cls = 10⁻², which is the tie rule, not an optimum.

**Budget.**
- The measurement ran every evaluation configuration on seeds 98–99, with one fresh process per task, for exact per-task peaks; it took 483 s.
- Raw records are in `results/budget/`, and the summary in `results/budget.json`.
- The CPU figures below are process_time; wall-clock is in budget.json.

| Block | Runs | Evaluations | CPU-h | A1.9 CPU-h | Ratio | Peak RSS |
|---|---|---|---|---|---|---|
| Q1/Q2 U-statistic | 1,800 | 1.80·10^9 | 12.01 | 6.7 | 1.79 | 0.52 GB |
| Q1/Q2 chosen queries | 1,000 | 5.56·10^9 | 7.21 | 7.5 | 0.96 | 0.50 GB |
| Q3 (U-stat + LASSO + OLS) | 2,400 | 2.40·10^8 | 3.97 | 3.8 | 1.04 | 1.25 GB |
| Q4 | 2,500 | 2.78·10^8 | 1.71 | 0.7 | 2.45 | 0.09 GB |
| Q5 certified | 4,500 | 1.35·10^7 | 1.67 | 1.3 | 1.28 | 0.66 GB |
| P5 | 500 | 2.00·10^6 | 0.2 | 0.7 | 0.29 | 0.19 GB |
| Q5 point | 4,500 | 4.50·10^8 | 0.29 | 0.9 | 0.32 | 0.13 GB |
| Pr3 LASSO/OLS classifier | 500 | 5.00·10^7 | 1.82 | — | — | 1.25 GB |
| **Total** | **17,701** | **8.39·10^9** | **28.88** | **21.5** | **1.34** | |

- **Abort rule:** no block exceeds 3× its estimate. Q4 (2.45×) is the closest. Total CPU is 1.34× the A1.9 estimate, mostly because of the longer U-statistic and LASSO paths.
- **Evaluations:** 8.4·10⁹ in total, against 6.0·10⁹ in A1.9. The difference comes from the chosen-query block (5.6·10⁹, since 5 methods × 5 separate budgets).
- **Certification cost**, exact vs executed, on seeds 98–99. The exact instant is 1,033–3,702 evaluations, while the executed count is 2,000–4,000. At the centre (n = 32) the runs gave 1,918 / 2,000 and 2,098 / 4,000. So chunking can roughly double the observed cost, as the audit warned, and A4.2 keeps the two apart.
- **BLAS:** every worker reported exactly 1 BLAS thread.
- **Wall time:** ≈ 29 CPU-h. At the measured peaks (≤ 0.7 GB light, 1.3 GB LASSO) this means:
  - ≈ 6 h with 6 light workers (needs ≈ 5 GB free) followed by the LASSO pool (≈ 5.8 CPU-h on 1 worker);
  - ≈ 15 h with 2 light workers.
- **Pipeline check.** `analyze.py` was run on these 2-seed budget records as a check that it works end to end (CI test `test_analysis_runs_on_budget_records`). With R = 2 its verdicts carry no information. They are not results and are not reported.
- Evaluation stays blocked until review (`--approved`).

## Addendum 6 — 2026-12-21 (answers review findings A01–A05 on da4e882; no evaluation seeds used)

**A02 — LASSO cost.**
- The estimate still comes from the full α path, the same call as in tuning (A4.4).
- Each Q3 LASSO fit is now **also** timed alone at the frozen α (`lasso_single_times`, `lasso_single_est`).
- Cost comparisons use the selected-α time; the path time is reported too.
- Measured mean CPU per fit (path vs selected α):

| M | Path | Selected α |
|---|---|---|
| 10² | 0.65 s | 0.58 s |
| 10³ | 0.055 s | 0.034 s |
| 10⁴ | 0.39 s | 0.39 s |
| 10⁵ | 5.08 s | 5.08 s |

- The path barely costs more than the single fit, because warm starts make it cheap.

**A04 — oracle-k.**
- The Monte Carlo top-k support uses k = the true support size. It is renamed `oracle_k_*` and reported as a diagnostic with privileged information, not as discovery.
- A **non-oracle** rule is added and fixed now: |θ̂_S| > z_{1−α/(2N₂)}·sd/√M, with sd = √mean(v²) and α = 0.05 (Bonferroni, uncertified), as `bonf_*`.
- LASSO's non-zero set was already non-oracle.
- No prediction uses support recovery, so Pr1–Pr7 are unchanged.

**A05 — provenance.**
- The records hash now covers `bench.py`, `run_benchmark.py` and `requirements.txt` (+ `tuning.json`).
- Every record stores the effective Python/numpy/scipy/scikit-learn versions and the git commit, with a "dirty" flag for tracked changes.
- `verdicts.json` stores `provenance`, with these fields:
  - `analysis_hash` of `analyze.py`;
  - the analysis environment;
  - the record versions and environments it read.
- **Note:** in the budget records below, `dirty = true` appears because the flag first counted the untracked result files being written. The flag now ignores untracked files. That fix changes the records hash, so the evaluation will run under a version different from these budget records, with otherwise identical task code.
- **The tuning records (version 1dc85e3785d8) are not re-run.** Between da4e882 and this addendum the task code of the tuning blocks is unchanged: `t_chosen`, `t_q3_tune`, `t_lasso_cls`, `t_point` and the bench functions they call. The changes are in `t_q3` (evaluation only), the record wrapper, provenance and the hash.

**A01 — budget on 5 seeds.** The measurement re-ran every evaluation configuration on tuning seeds 95–99, with one fresh process per task; it took 1,359 s. Records are in `results/budget/` (version 1174acb44022) and the summary in `results/budget.json`. "Slowest seed" applies, per configuration, the slowest of the 5 seeds.

| Block | Runs | CPU-h (mean) | CPU-h (slowest seed) | A1.9 | Ratio | Ratio (slowest) | Peak RSS |
|---|---|---|---|---|---|---|---|
| Q1/Q2 U-statistic | 1,800 | 9.6 | 11.02 | 6.7 | 1.43 | 1.64 | 0.55 GB |
| Q1/Q2 chosen queries | 1,000 | 6.89 | 7.03 | 7.5 | 0.92 | 0.94 | 0.54 GB |
| Q3 (U-stat + LASSO path + selected-α fit + OLS) | 2,400 | 5.39 | 5.78 | 3.8 | 1.42 | 1.52 | 1.25 GB |
| Q4 | 2,500 | 1.25 | 1.33 | 0.7 | 1.78 | 1.89 | 0.11 GB |
| Q5 certified | 4,500 | 1.82 | 2.08 | 1.3 | 1.4 | 1.6 | 0.69 GB |
| P5 | 500 | 0.19 | 0.22 | 0.7 | 0.27 | 0.32 | 0.23 GB |
| Q5 point | 4,500 | 0.26 | 0.3 | 0.9 | 0.29 | 0.33 | 0.16 GB |
| Pr3 LASSO/OLS classifier | 500 | 1.5 | 1.76 | — | — | — | 1.25 GB |
| **Total** | **17,701** | **26.91** | **29.51** | **21.5** | **1.25** | **1.37** | |

- **Abort rule:** no block exceeds 3× its estimate, even at the slowest seed. The highest ratio is now Q4 at 1.89×. The 2.45× of Addendum 5 came from 2 seeds measured under heavier concurrent load.
- **Evaluations:** 8.39·10⁹.
- These figures are still extrapolations from 5 seeds, not measurements of the full run.

**A03 — wall time, corrected.**
- Addendum 5's "≈ 6 h" assumed the light and LASSO pools run at the same time, but the runner runs them **one after the other**.
- **Light / LASSO split:** 20.71 CPU-h light and 6.2 CPU-h LASSO (Q3 LASSO configurations + Pr3).

| Schedule | Wall time | Free RAM needed |
|---|---|---|
| 6 light workers, then 1 LASSO worker (as implemented) | 9.65 h | ≈ 5 GB |
| 2 light workers, then 1 LASSO worker | 16.56 h | ≈ 2 GB |
| 5 light + 1 LASSO at the same time (not implemented) | 6.2 h | ≈ 6 GB |

- Coordination overhead is not included.

## Addendum 7 — 2026-12-21 (answers review findings A06–A10 on 9221141; no evaluation seeds used)

This addendum fixes the verdict rules before any evaluation. Where it disagrees with A4.6, **this addendum applies**. Scenarios, seeds, budgets, estimators and tuned values are unchanged.

**A06 — integrity manifest.**
- `analyze.py` compares the records with the plan generated from `eval_blocks()`: 52 configurations and 17,701 (block, config, seed) keys, all with evaluation seeds.
- Missing, duplicated, unexpected or unreadable records (non-finite numbers included) stop the analysis **before anything is computed or written**.
- `--diagnostic` accepts partial data. It writes to `results/diagnostic` by default, blanks every verdict field, and lists the problems found.
- As a second barrier, Pr1/Pr2 are inconclusive unless all 12 cells exist, and the Pr5 slope needs all 5 values of n (before: at least 3).

**A07 — multiplicity in Pr1 and Pr2.**
- **Refuting** needs only one of the 12 cells (4 n × 3 primary ε), so it is a union of tests. It now needs a simultaneous interval, at 1 − 0.05/12 per cell. By Bonferroni, the probability of any false refutation is at most 12 · (0.05/12)/2 = 2.5 % per prediction, for any dependence between cells, as far as each bootstrap interval has its nominal level.
- **Why not Holm:** the rule only asks whether *some* cell rejects. Holm's first step is Bonferroni, so both give the same verdict.
- **Why not a joint max-t bootstrap:** it needs finite standard errors, and censored replicates are infinite.
- **Confirming** needs every informative cell at once. That is an intersection-union test: its level is that of a single cell, so the 95 % intervals stay.
- The family size is always 12, even if cells are censored or uninformative.
- Q1/Q2 now use B = 10,000 replicates, so that the 0.21 % tail is about 20 replicates (it would be 4 with 2,000).
- **Same flaw in Pr5, not in the review:** either of its two parts can refute it. Refutations there now use 97.5 % intervals; confirmation needs both parts and keeps 95 %.
- **Limit:** percentile bootstrap tails this far out are approximate at R = 200. The correction handles multiplicity, not bootstrap error.

**A08 — censoring and infinities.**
- A censored budget is only known to lie in [M_max, ∞). Each bootstrap replicate is therefore an interval. The lower end of the CI is a quantile of the lower ends, and the upper end a quantile of the upper ends.

| Replicate of log M(A) − log M(B) | Interval |
|---|---|
| neither censored | the value itself |
| only B censored | (−∞, log M(A) − log M_max] |
| only A censored | [log M_max − log M(B), ∞) |
| both censored | (−∞, ∞): unidentified |

- **No replicate is dropped.** Before, replicates with both censored were removed (up to 50 % of them), which conditions the bootstrap on the identified ones. Now, if they reach the 2.5 % tail, the interval is (−∞, ∞) and the cell is unclear.
- Quantiles are order statistics, without interpolation, so ∞ − ∞ never occurs. A tail that B cannot resolve is infinite.
- The same rule applies to M_ε, to the KM medians, to R_cert and to the Pr5 slope (unknown if any of the 5 medians is censored).
- The JSON files are strict: infinities are written as "inf", and NaN or Infinity literals are rejected.

**A09 — what R_cert means.** Two statements are kept apart:
1. **Price relative to the frozen M_point.** This is what Pr5 tests. M_point is a constant by definition, and the verdict claims nothing else.
2. **Price at equal risk**, meaning that both methods meet FWER ≤ α (not that they attain the same FWER). It may be stated for a configuration only if the thresholded baseline, at M_point and on evaluation seeds, gets the A1.4 verdict **conservative**. The growth statement needs this at all five n. Otherwise only statement 1 is made.

- With R = 500, "conservative" needs at most 15 errors at α = 0.05, and 0 at α = 0.01. M_point was chosen as the last crossing of α, so its true FWER may be close to α. **Statement 2 may well turn out not to be available.** That outcome stands; M_point is not re-tuned.
- **Uncertainty of M_point.** R_cert and the slope are also reported with M_point resampled over its 100 tuning seeds (`ci_with_m_point_uncertainty`), and statement 2 must quote that interval. It does not enter the Pr5 verdict. The 95 % bootstrap interval of M_point at n = 32 is [329, 529] around 417. It is limited by the tuning grid and by 100 seeds.

**A10 — provenance is validated, not only recorded.** Verdicts need all of these:
- every record carries the version hash of the current `bench.py`, `run_benchmark.py`, `requirements.txt` **and** `tuning.json`, so another `tuning.json` is refused;
- one single environment and one commit, with a clean tree;
- the same numpy, scipy and scikit-learn versions in the records and in the analysis;
- 1 BLAS thread in every record;
- `tuning.json` matches the version of its tuning records, and M_point is recomputed from them. A test also regenerates the whole `tuning.json` from its records.

`run_benchmark.py eval` now refuses to start without a clean commit, so that the problem appears before the CPU time is spent. **No commit may be made while the evaluation is interrupted and resumed**, or the records would carry two commits and be refused.

**Version hash and line endings.** The hash used raw bytes, so a Windows (CRLF) and a Linux (LF) checkout of the same commit gave different hashes. It now ignores line endings. This changes the records version. The budget records (1174acb44022) keep theirs and are not re-run: no task function changed.

**LASSO: single fit vs path.** Largest |difference| of the estimate over the 5 LASSO configurations × 5 budget seeds:

| M | Largest difference | Same fit (≤ 10⁻⁶) |
|---|---|---|
| 10² | 3.7·10⁻⁴ | **no** |
| 10³ | 1.3·10⁻⁸ | yes |
| 10⁴ | 3.2·10⁻⁹ | yes |
| 10⁵ | 2.5·10⁻¹⁰ | yes |

- **At M = 10² the two fits are not equivalent.** There M < N₂ − 1 = 528, and coordinate descent stops at its tolerance (10⁻⁶) in different places. In three cases tried with tolerance 10⁻⁸, the difference fell below 10⁻¹¹ in two; in the third it stayed at 6·10⁻⁵, with a convergence warning in the single fit.
- **Consequence:** the selected-α cost is attributed to the path estimate only where the difference is ≤ 10⁻⁶ in every evaluation run (`lasso_cost_attributable`). This corrects Addendum 6 for M = 10². The solver settings are not changed, because the tuning used them.
- Pr6 uses M = 10⁴ and the path estimate, so it is not affected.

**Clarification of A04.** `bonf_*` uses a normal approximation with a plug-in sd. It has no finite-sample FWER guarantee.

Evaluation stays blocked until review (`--approved`).

## Addendum 8 — 2026-12-22 (third review: conditional GO; recorded before any evaluation seed is used)

**Resolution.** The review of b052b41 accepts A01–A10 within their scope (A10 with reservations) and authorises the evaluation, conditional on integration in `main` and passing CI on the final commit. It expressly approves the Pr5 rule of Addendum 7: 97.5 % intervals to refute, 95 % to confirm. It is a methodological approval, not a mathematical certification: Appendix A has not been formally reviewed, and the reviewer has not re-run the tests or reproduced the raw records.

**Accepted limitations** (no code change):
- **JSON validation.** `parse_constant` rejects NaN and Infinity literals, but a number such as 1e309 is read as infinite and passes. The fields of each record are not checked against a schema.
- **Tuning integrity.** At run time only M_point is rebuilt from the tuning records. The other hyperparameters are rebuilt by a test, so passing CI is mandatory.
- **Bootstrap calibration.** More replicates reduce Monte Carlo error, not the approximation error of extreme percentile intervals. Nominal coverage is not guaranteed.

**Frozen for the run.**

| Item | Value |
|---|---|
| Records version (code + requirements + tuning.json) | `118ce6670629` |
| Analysis hash (`analyze.py`) | `6463b8f082e0` |
| SHA-256 of `tuning.json` (LF, first 12) | `22a38def58f9` |
| Environment | Python 3.14.10, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0; Windows 11, i7-1365U, 16 GB |
| Commit | the one that contains this addendum; every record stores it |
| Planned records | 17,701 in 52 configurations, evaluation seeds only |
| Budget | 26.91 CPU-h (29.51 at the slowest seed), 8.39·10⁹ evaluations, ≈ 9.65 h with 6 light workers and then 1 LASSO worker |

**During the run** there are no changes to code, seeds, hyperparameters or criteria, and no commits. The stop conditions are those of A4.8 (process peak above 2 GB, more than 1 BLAS thread). The final analysis runs only if the manifest confirms the 17,701 records. All results are published, including refuted, inconclusive and censored ones.

## Addendum 9 — 2026-12-22 (the evaluation moves to Google Colab; recorded before any evaluation seed is used)

**Why.** The laptop named in Addendum 8 was on battery, and the run needs about 10 h. The local launcher was stopped while waiting for power: it created no records and used no evaluation seed.

**What changes:** only the machine. The run uses a Colab CPU runtime (Linux) through `colab_eval.ipynb`.

**What does not change:**
- The notebook checks out commit `000a9e8` (the one with Addendum 8), and every record stores that commit. This addendum and the notebook come later and change no code.
- Records version `118ce6670629`, `tuning.json`, seeds, verdict rules, stop conditions, Python 3.14.10 and the pinned libraries are those of Addendum 8.

**Sessions and resuming.**
- Colab may end a session before the run finishes. Complete records are copied to Google Drive every minute, and a new session continues from that copy.
- A last line cut short by an interruption is dropped, and its task runs again with the same seed. No complete record is dropped or repeated.
- `SESSIONS.txt` keeps one line per session: start time, CPU model, vCPUs, workers, free RAM, environment and number of records so far.
- Workers: the smaller of 6 and the number of vCPUs, subject to the RAM admission of A4.8.

**Consequences.**
- **CPU and wall times are not comparable with the budget of Addendum 6**, which was measured on the laptop. If sessions get different CPUs, times are not comparable between records either. Times are descriptive, and no prediction uses them.
- Results may differ from a Windows run in the last floating-point digits. The manifest checks library versions and the commit, not the CPU or the operating system.
- The wall time is unknown until the machine is assigned. The 9.65 h of Addendum 6 does not apply.

The notebook's saving and resuming functions were tested locally. The whole notebook has not been run on Colab before the evaluation.

## Addendum 10 — 2026-12-22 (the evaluation runs on Modal; recorded before any evaluation seed is used)

This replaces the Colab plan of Addendum 9, which was never run. Only the scheduling changes. `modal_eval.py` sends the planned (block, config, seed) keys to up to 100 containers. Each one runs `run_benchmark._run` from a clean clone of commit `000a9e8` (records version `118ce6670629`), with one process and one BLAS thread. The approved code is not modified. The cap of 6 workers and the single LASSO worker (A4.8) protected the memory of one machine; here each container has its own. The stop conditions of A4.8 still apply. An interrupted container repeats its tasks with the same seeds.

**Equivalence check** on the 256 budget tasks (tuning seeds 95–99), against the laptop records of Addendum 6 (`results/modal_check/`): all discrete values are identical, and the largest difference in any other recorded value, times and memory aside, is 9.2·10⁻¹⁵. CPU time was 0.27 of the laptop's, so times are descriptive and not comparable with the budget. Expected: about 7.1 core-hours.
