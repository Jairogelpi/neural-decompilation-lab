# INV-01.05 · SPEX and LASSO-Walsh against known interactions — design for review

**Status:** approved on 2026-12-22, with the recommendations of §9 (D1-D3). Code written and pilot run; see Addendum 1. The evaluation is not authorised yet.

After approval, changes go in a dated addendum at the end.

## 1. Question and scope

> How many evaluations do SPEX and LASSO-Walsh need to recover interactions that are known in advance, and how accurate are they?

- We measure **recovery of interactions** (Walsh coefficients), not recovery of mechanisms.
- LASSO-Walsh is the recovery procedure of Epistatic Circuits: LASSO on order ≤ 2 Walsh features.
- **Not compared here:** the U-statistic, finite differences and Chebyshev (they estimate omitted energy, not interactions), and the certified method (it labels coefficients under an error guarantee).
- **Out of scope:** ProxySPEX, any adaptive or own method, H001 v3, and the start of INV-01.06.

| Part | Type | What it is |
|------|------|------------|
| Phase A | **New experiment** | Both methods on planted functions. Neither paper has this test |
| Phase B, author arm | **Partial reproduction** of Epistatic Circuits | Their code and recovery recipe, on 12 heads instead of 15 |
| Phase B, corrected arms | **New experiment** | Corrected read-out position, and pairs scored separately |
| SPEX's published faithfulness (R² on language tasks) | **Not reproduced** | See decision D1 in §9 |

## 2. Reference code

| Source | Pinned version | Use |
|--------|----------------|-----|
| [spectral-explain](https://github.com/basics-lab/spectral-explain) (MIT) | `61400b53` | SPEX: `sampling_strategy` and `support_recovery`, soft decoding, t = 5 |
| `sparse-transform` (PyPI) | 0.2.1, by hash | The decoder that SPEX calls |
| [epistatic-circuits](https://github.com/elliottower/epistatic-circuits) (MIT) | `6e3d0688` | Coalition sweep and LASSO recipe |

- **Risk:** the SPEX decoder is in `sparse-transform`. Its GitHub page returns 404 and PyPI declares no licence. We install it but do not copy it into this repository. Its source has not been read yet; it is read before the code freeze.
- SPEX's published settings include `regress: lasso`. SPEX is therefore not fully independent of LASSO.
- **Hyperparameters are the authors' own.** Nothing is tuned by us.
  - SPEX: C = 3, t = 5, residual cutoff 0.9.
  - LASSO: `LassoCV`, 20 alphas in [10⁻⁶, 10⁻¹], 5 folds, intercept, 10,000 iterations.

## 3. Mathematical compatibility

All three sources write v(x) = Σ_S θ_S (−1)^{|S∩x|} with x ∈ {0,1}ⁿ and uniform weights: `src/ndl/walsh.py`, SPEX eq. 1 and Epistatic Circuits eq. 1. Coefficients are directly comparable, with these conditions:

| Point | Treatment |
|-------|-----------|
| `walsh_discovery.py` in Epistatic Circuits uses +1 for active heads, which flips odd orders | We use the paper's convention. A unit test checks signs at orders 1, 2 and 3 |
| `shapiq` returns converted indices (Möbius, Shapley) | Not used. The original repository returns Walsh coefficients |
| SPEX can return any order; LASSO-Walsh only orders ≤ 2 | The primary comparison uses **pairs only**. LASSO at order 3 is "not applicable", never 0 |
| SPEX chooses its masks; LASSO uses random ones | Both see the same function. Evaluations are compared, not observations |
| Walsh-sparse functions favour both methods | One AND-gate cell, dense in Walsh, is included as a limit case |

## 4. Phase A — planted functions

**Generator.** `mode_e` of INV-01.04, unchanged: total energy 0.03, 6 order-1 terms, ℓ₁ ≤ 1. The truth comes from the planted coefficients.

| Cell | n | Pairs s₂ | Energy above order 2 | Spread over orders 4–6 |
|------|---|----------|----------------------|-------------------------|
| **Centre** | 32 | 5 | 0.006 (2 triples) | 0 |
| Dimension | 64, 128 | 5 | 0.006 | 0 |
| Sparsity | 32 | 1, 20 | 0.006 | 0 |
| Omitted energy | 32 | 5 | 0, 0.012 | 0 |
| Dense tail | 32 | 5 | 0.006 | 0.002 of it, in 50 terms |
| AND gate of 5 inputs (descriptive) | 32 | 10 | orders 3–5 | — |

**Methods.** SPEX, LASSO-Walsh (order ≤ 2) and the **zero estimator**. At the centre only, LASSO with order ≤ 3 is added, so that triples have a like-for-like comparison (descriptive).

**Budgets.** SPEX only accepts some sizes. These come from Table 2 of its paper, for b = 3…7:

| n | SPEX budgets |
|---|--------------|
| 32 | 672 · 1,344 · 2,688 · 5,376 · 10,752 |
| 64 | 864 · 1,728 · 3,456 · 6,912 · 13,824 |
| 128 | 984 · 1,968 · 3,936 · 7,872 · 15,744 |

LASSO runs at the same budgets and also at 100, 200 and 400, which SPEX cannot use with t = 5. The code recomputes these sizes from the library; if they differ from the table, the library's values apply and the difference is reported.

**Repetitions.** 100 per cell, seeds 2000–2099. The pilot uses seeds 0–9.

## 5. Metrics

Each metric is reported **per order** (1, 2, 3), never only pooled.

- **Support:** precision, recall and F1. An interaction counts as reported if |θ̂| ≥ τ, with **τ = 0.01** for both methods. Every planted term of order ≤ 3 is at least 0.024 in `mode_e`. Dense-tail terms (0.0063) are below τ and are not targets. Results with every nonzero coefficient are also shown.
- **Coefficient error:** NRMSE_k = ‖θ̂_k − θ_k‖ / ‖θ_k‖. **The zero estimator scores exactly 1**, so a value ≥ 1 is no better than answering zero.
- **Evaluations:** requested and unique.
- **Time and peak memory** of the recovery step, without the function evaluations (descriptive).
- **M₉₀, the primary cost:** the smallest budget at which F1 on pairs is ≥ 0.9 in at least 90 % of the repetitions, there and at every larger budget. If it is never reached, it is censored: "> M_max".

For the zero estimator, recall and F1 are 0 and precision is undefined. SPEX crashes, empty outputs and timeouts count as an empty support; no run is dropped.

## 6. Phase B — GPT-2 small

**Fixed now, before any run:**

| Element | Choice |
|---------|--------|
| Heads (12) | L3H0, L4H11, L5H5, L6H9, L7H3, L7H9, L8H6, L8H10, L9H9, L9H6, L10H7, L11H10 |
| Selection | The authors' 15-head `ioi` list, minus L0H1, L2H2 and L10H0. One head goes from each of three roles (duplicate-token, previous-token, name-mover). The choice is ours. We had read the paper's published results for some of these heads, but have no results of our own |
| Negative control | The first 12 heads of their `random15` list |
| Inputs | Their 8 IOI templates × 8 × 8 names: at most 512 prompts. Names that are not one token are dropped, as in their code |
| Output | v(x) = mean over prompts of logit(IO) − logit(S) at the last real token. Logits, not probabilities (INV-01.04 Pr7) |
| Ablation | x_i = 1: the head runs normally. x_i = 0: its output is replaced at every position |
| Reference | All 2¹² = 4,096 configurations and an exact Walsh transform. It is exact for these prompts and this ablation only |

**Four exhaustive sweeps:**

| Arm | Heads | Ablation | Mean and read-out |
|-----|-------|----------|-------------------|
| **B1 author** | IOI | mean | Their code, unchanged: mean over all positions, read at index −1 |
| **B2 corrected** | IOI | mean | Padding excluded from the mean, read at the last real token |
| B3 | IOI | zero | Read at the last real token |
| B4 | random | mean | As B2 |

**Recovery test.** Coalitions are drawn from each table without replacement, 100 draws per size, at M = 39, 65, 78, 156, 312, 624 and 1,248. There are 78 coefficients of order ≤ 2, so M = 65 matches the paper's ratio (100 for 120).
- Methods: LASSO-Walsh, centred Monte Carlo, OLS (only for M ≥ 156) and zero.
- SPEX is **descriptive only**: its budgets for n = 12 are 672, 1,344 and 2,688, that is 16–66 % of the full table.

**Scores:** Pearson r on orders 1 and 2 together (the paper's metric), **r on order 1 alone and r on pairs alone**, NRMSE per order, and sign agreement on the 10 largest pairs. For the zero estimator r is undefined, so only NRMSE is given. Precision and recall are not used, because real coefficients have no natural zero.

**What it can settle for INV-01.06** (evidence only; INV-01.06 is not started):

| Open question in our synthesis | Settled here? |
|---|---|
| Does `coalition_sweep.py` read some prompts at a padding token? | **Yes**, by direct inspection. Its effect is B1 against B2 |
| Do large order-1 effects hide poor pair recovery? | **Yes** for these 12 heads (Pr5) |
| Is the Monte Carlo baseline weak because it is not centred? | **Yes**, by running both versions |
| Do pair signs change between mean and zero ablation? | **Partly**: one head set (B2 against B3) |
| Mislabelled EAP value, path patching, resample noise, CIF | **No** |

## 7. Predictions and decision rules

Intervals are 95 % percentile bootstraps over repetitions (B = 2,000). Censored values enter as +∞.

| | Prediction | Confirmed | Refuted |
|---|---|---|---|
| **Pr1** cost | With s₂ = 5, LASSO needs at most half of SPEX's evaluations at n = 32, 64 and 128: M₉₀(LASSO)/M₉₀(SPEX) ≤ 0.5 | Upper limit ≤ 0.5 in all three | Lower limit > 0.5 in any one (98.33 % intervals) |
| **Pr2** accuracy | At the centre with 10,752 evaluations, SPEX's median NRMSE₂ is at most half of LASSO's | Upper limit of the ratio ≤ 0.5 | Lower limit > 0.5 |
| **Pr3** dense tail | The dense tail at least doubles SPEX's M₉₀, and LASSO's grows less than twofold | SPEX lower limit ≥ 2 **and** LASSO upper limit < 2 | SPEX upper limit < 2 **or** LASSO lower limit ≥ 2 |
| **Pr4** reproduction | In B1 with M = 65, LASSO's median r on orders 1 and 2 together is ≥ 0.95 | Lower limit ≥ 0.95 | Upper limit < 0.95 |
| **Pr5** pairs | In B2 with M = 78, LASSO's median r on pairs alone is < 0.90 | Upper limit < 0.90 | Lower limit ≥ 0.90 |

- Any other case is **inconclusive**. A ratio with both sides censored is undefined, and so inconclusive.
- **Why we expect this.** Pr1: SPEX has a high minimum cost. Pr2: triples act as noise for an order ≤ 2 LASSO, while SPEX can model them. Pr3: many small terms collide in SPEX's bins. Pr5: order 1 dominates the pooled r.
- **Limits.** M₉₀ is only resolved to about a factor of 2, because of SPEX's budgets. Pr4 and Pr5 vary the sampled coalitions only: they say nothing about other prompts, heads or models.
- **Fixed rule or adaptive choice:** nothing here tests it. We only tabulate which method costs less in each cell, as input for H001 v3. A simple fixed rule remains the baseline to beat.

## 8. Protocol, budget and stopping

1. **Implement** after approval of this design. Reuse from INV-01.04 the generator, the mask streams, the record manifest, the clean-commit check and the Modal runner.
2. **Pilot** on seeds 0–9 and on 64 configurations per Phase B arm. It measures cost and checks the interface only. Scenarios, thresholds and predictions do not change because of it.
3. **Freeze** code, versions and analysis in one commit.
4. **One audit** of the design, code and measured cost. A second one only for a material error, meaning one that could change a verdict.
5. **Run** once, after explicit approval. Publish every result, including refuted, inconclusive and censored ones.

**Checks that must pass before the audit:**
- SPEX recovers all planted terms at the largest budget in at least 9 of 10 pilot functions **with no energy above order 2**. If not, we suspect our interface and look for the cause before going on.
- The Walsh transform inverts, and Parseval's identity holds, on every table.
- With all heads active, v equals the unmodified model's output within 10⁻⁴.

**Budget:**

| Item | Estimate | Hard limit |
|------|----------|------------|
| Phase A | 12,500 fits; time unknown until the pilot | 40 CPU core-hours |
| Phase B | About 2.5 h on an A10G GPU for the four sweeps, scaled from the authors' "5 h per 2¹⁵ sweep" | 5 GPU-hours |
| Total on Modal | Confirmed with current prices after the pilot | **15 $** |

**Stop the run if** a hard limit is reached, a check above fails, a record comes from another version, or a worker exceeds 8 GiB. A fit that exceeds 20 minutes is recorded as a failure. If a limit is reached, the finished records are published as incomplete, and predictions with missing repetitions are inconclusive.

## 9. Decisions for the reviewer

- **D1 — SPEX's published R².** Recommended: leave it out and say so. Phase A answers a question the paper does not, while repeating the R² needs its language models and datasets. The consequence is that INV-01.05 **tests** SPEX but does not **reproduce** its published results.
- **D2 — Heads.** Confirm the 12 heads of §6, or replace them now. They cannot change after the pilot.
- **D3 — Success criterion.** Confirm F1 ≥ 0.9 in 90 % of repetitions, and τ = 0.01.

---

## Addendum 1 — 2026-12-22 (after the pilot, before the audit)

Sections 1–9 are unchanged. Where they disagree with this addendum, the addendum applies. No evaluation seed was used. **Scenarios, metrics, predictions and decision rules do not change.**

### Corrections from reading the SPEX decoder

- **SPEX does not refit with LASSO.** §2 says that `regress: lasso` makes SPEX partly dependent on LASSO. That is wrong. `transform()` returns before the regression unless it is called with `report=True`, and neither `spectral-explain` nor `shapiq` does so. We run the code as published, so SPEX's coefficients come from peeling alone.
- **Possible mismatch with the paper, for INV-01.06.** The code accepts a candidate when less than 90 % of the bin's energy remains. Our notes read the paper as requiring that it explains more than 90 %. *To verify.*

### Dependencies

- `galois` is pinned to 0.4.13. Version 0.5.0 (2026-12-18) renamed a keyword that `sparse-transform` 0.2.1 uses, and SPEX then fails on every input. The positive control of §8 caught it.
- **Crash rule narrowed (§5).** Interface errors (`TypeError`, `AttributeError`, `ImportError`, `NameError`) now stop the run. As written, the rule would have scored that dependency error as an empty SPEX result.
- Phase B pins `pyarrow`, `pandas` and `datasets`, which the authors left open. Their newest versions do not work with the authors' NumPy.

### Pilot

| Check | Result |
|---|---|
| SPEX positive control | Every planted term recovered in 10 of 10 functions (needs 9) |
| SPEX budgets against its Table 2 | Equal at n = 32, 64 and 128 |
| All heads active against Hugging Face GPT-2 | Mean differs by 7·10⁻⁷; largest difference on one prompt 2·10⁻⁴ |
| Our evaluator against the authors', on prompts without padding | Largest difference 3·10⁻⁵ |
| Failed or timed-out fits | 0 of 1,250 records |
| LASSO convergence warnings | 48 records, all at M = 672 with n = 32 |

| Cost of the evaluation | Projected | Limit |
|---|---|---|
| Phase A | 27.6 CPU core-hours; peak memory 3.6 GB | 40; 8 GiB |
| Phase B sweeps | 2.2 GPU-hours | 5 |
| Total on Modal | About 5 $ at current prices | 15 $ |

- Phase B recovery runs on the laptop inside `analyze.py`.
- The first Phase B pilot projected 5.5 GPU-hours. Our evaluator (B2–B4) now uses larger batches; the authors' code (B1) is unchanged.
- The Phase A pilot ran with code version `f2e2384b112e`. Since then only a missing final newline was restored in the SPEX file.

### What we already know before the evaluation

- **Padding.** The authors' code reads 384 of the 512 prompts at a padding token. The effect on the results has not been computed.
- **Pr1 depends on LASSO at small budgets.** In the pilot functions inspected by hand, SPEX often recovered every pair at its smallest budget. Its M₉₀ may therefore be that minimum, which means "at most this". At n = 32, LASSO can then only confirm Pr1 with M₉₀ ≤ 200, because its next budget (400) is more than half of 672. The prediction and the budgets stay as they were.
- Pilot scores were seen for a few functions with seeds 0 and 1. The analysis was rehearsed on all pilot records without showing its results.

---

## Addendum 2 — 2026-12-22 (answers the audit of `32dd6d2`; before the evaluation)

The audit asked for four corrections. No evaluation seed was used. **Scenarios, budgets, metrics, predictions and thresholds do not change.** Where this addendum disagrees with the text above, it applies.

### 1. Censored budgets (replaces "Censored values enter as +∞" in §7)

- **The error.** If SPEX never reaches the target within 10,752 evaluations and LASSO needs all 10,752, the ratio is only known to be below 1. The code counted it as 0 and confirmed Pr1. Pr3 had the same problem.
- **The rule now.** A censored M₉₀ is only known to be above the largest budget, so each ratio has a lower and an upper bound. The interval takes its lower end from the lower bounds and its upper end from the upper bounds. Censoring can only widen it.
- With both sides censored, the bounds are 0 and +∞, and so the result is inconclusive.

### 2. Provenance of the GPT-2 tables

- `analyze.py` accepts a table only if its SHA-256, code version, clean commit, authors' commit, GPT-2 revision, heads and shape match, and if all heads active reproduces the unmodified model within 10⁻⁴. The reference is Hugging Face for B2–B5, and the same model without interventions, read at the authors' position, for B1.
- All arms must use the same prompts. B1 and B5 must agree within 10⁻³ on the prompts without padding, where both read the same token.
- Phases A and B must come from the same commit.

### 3. Spending limits

- Work is now reserved before it is launched. A task or sweep starts only if the total stays within the limit even when everything running reaches its timeout.
- Phase A limits core-hours at one core per task. Phase B runs one sweep at a time, with a 2-hour timeout, and counts start-up time.
- **Not covered:** container start-up in Phase A, idle time and restarts by Modal. The two limits together cost about 10 $ at current prices, which leaves a margin below 15 $. Only a budget set in the Modal workspace is an absolute limit.

### 4. New arm B5: separating the two changes between B1 and B2

| Comparison | What changes |
|---|---|
| B1 → B5 | Only the read-out position (index −1, or the last real token) |
| B5 → B2 | Only the mean (with or without padding positions) |

- B5 uses the 12 IOI heads, the authors' mean and our read-out. It is descriptive: Pr4 still uses B1 and Pr5 still uses B2.
- The two effects are measured in this order only. An interaction between them would be counted in the second step.
- This replaces "Its effect is B1 against B2" in §6.

### Pilot repeated with the corrected code

| Check | Result |
|---|---|
| Phase A against the first pilot | Same 1,250 records; no difference in recovered interactions or counts at τ |
| SPEX positive control | 10 of 10 |
| All heads active against the unmodified model, in the five arms | Largest difference 1.2·10⁻⁶ |
| Resuming after an interruption | Tested by deleting 150 records |
| Projected cost | Phase A 28.9 core-hours (limit 40); Phase B 2.6 GPU-hours (limit 5) |

- **Numerical ties in LASSO.** In 4 records of the cell without energy above order 2 (M = 100 and 200), the coefficient error changed between pilots, by up to 0.03 in norm. Several penalties are almost tied there, and rounding on each machine decides which one is chosen. No prediction uses that cell.
- **Seen before the evaluation.** With the unmodified model, the mean output is 2.76 at the last real token and 0.61 at the position that the authors' code reads. The effect on the interactions has not been computed.
