# INV-01.05 · Results

Evaluation run on 2026-12-22 under `DESIGN.md` and its Addenda 1 and 2, from commit `57c2b70`. All 12,500 planned records of Phase A and the five GPT-2 tables of Phase B passed the integrity checks, with no failed fit. The predictions and decision rules were fixed before any evaluation seed was used.

We measure **recovery of interactions** (Walsh coefficients), not recovery of mechanisms. The results audit kept the five verdicts and asked for the limit of SPEX's budgets to be explicit; see [After the audit](#after-the-audit). Nobody has reproduced the results independently.

## Verdicts

| Prediction | Verdict | Main evidence |
|---|---|---|
| **Pr1** LASSO needs at most half of SPEX's evaluations at n = 32, 64 and 128 | **Inconclusive** | M₉₀ ratio 0.60, 0.46 and 0.41. At n = 32 the 98.33 % CI is [0.30, 0.60] |
| **Pr2** With 10,752 evaluations, SPEX's error on pairs is at most half of LASSO's | **Confirmed** | Median NRMSE₂ 4·10⁻¹⁶ (SPEX) against 0.036 (LASSO) |
| **Pr3** A dense tail at least doubles SPEX's cost, but not LASSO's | **Refuted on the tested budgets** | Measured M₉₀ does not change for either method (growth 1.0) |
| **Pr4** Epistatic Circuits' r ≥ 0.95 is reproduced on 12 heads | **Refuted (partial reproduction)** | Median r = 0.935, CI [0.930, 0.938] |
| **Pr5** On pairs alone, r is below 0.90 | **Confirmed** | Median r = 0.803, CI [0.788, 0.824] |

Read them with these cautions:

- **Pr1 and Pr3 are limited by SPEX's smallest budget.** SPEX already met the target there, so its M₉₀ means "at most this". Its true cost may be lower, which weakens LASSO's advantage in Pr1. In Pr3, any increase below that minimum is invisible. So we do **not** claim that LASSO is always cheaper, nor that a dense tail cannot double SPEX's true cost.
- **Pr2 favours SPEX.** The planted functions have no noise, and this LASSO only models orders ≤ 2. With order 3 allowed, its NRMSE₂ falls to 0.009, which is still far from exact.
- **Pr4 is a partial reproduction.** We used 12 heads instead of 15. Two of the authors' own committed results (0.937 and 0.927) are also below 0.95.
- **Pr4 and Pr5 vary the sampled coalitions only.** Their intervals say nothing about other prompts, heads or models.

## Phase A: planted functions

M₉₀ is the smallest budget with F1 ≥ 0.9 on pairs in at least 90 % of the 100 repetitions, there and at every larger budget. "≤" marks the smallest budget tested for that method.

| Cell | SPEX | LASSO, order ≤ 2 |
|---|---|---|
| Centre (n = 32, 5 pairs) | ≤ 672 | 400 |
| n = 64 | ≤ 864 | 400 |
| n = 128 | ≤ 984 | 400 |
| 1 pair | ≤ 672 | 400 |
| 20 pairs | ≤ 672 | 400 |
| No energy above order 2 | ≤ 672 | ≤ 100 |
| Twice the energy above order 2 | ≤ 672 | 400 |
| Dense tail | ≤ 672 | 400 |
| AND gate of 5 inputs | 5,376 | 672 |

- **Finding the pairs and measuring them are different tasks.** On the budgets tested, LASSO finds them with fewer evaluations in all nine cells; in eight of them SPEX's cost is only an upper bound. SPEX measures them almost exactly in the sparse cells, while LASSO's median NRMSE₂ at the centre is 0.23 at 400 evaluations and 0.036 at 10,752.
- **The dense tail does affect SPEX's accuracy**, although not its M₉₀. At 672 evaluations its NRMSE₂ is 0.10 and its precision on triples is 0.90. Both errors vanish from 5,376 on.
- **The AND gate is SPEX's hard case.** At 672 evaluations its recall on pairs is 0.06.
- **LASSO with order ≤ 3** (centre only) has M₉₀ = 200 and also recovers the triples. Its number of features grows with n³, and it was not tested at n = 64 or 128.
- **Zero estimator:** NRMSE = 1 and F1 = 0 by definition.
- **Recovery time at n = 128:** 26 s for SPEX at every budget, and 2–470 s for LASSO. These are CPU times on shared machines.

## Phase B: GPT-2 small

Median over 100 draws of coalitions, in the corrected arm B2. The error is NRMSE on pairs.

| Method | Evaluations | r, orders 1 and 2 | r, order 1 | r, pairs | Error on pairs |
|---|---|---|---|---|---|
| LASSO | 65 | 0.943 | 0.978 | 0.747 | 0.71 |
| LASSO | **78** | 0.958 | 0.988 | **0.803** | 0.62 |
| LASSO | 156 | 0.990 | 0.997 | 0.952 | 0.31 |
| LASSO | 624 | 0.999 | 1.000 | 0.993 | 0.12 |
| SPEX | 672 (575 unique) | 0.972 | 0.995 | 0.857 | 0.52 |
| SPEX | 2,688 (1,950 unique) | 0.999 | 1.000 | 0.997 | 0.08 |

- **The pooled correlation hides errors on pairs at small budgets.** Order 1 holds 82 % of the energy and pairs 16 %, so order 1 dominates the pooled r. Doubling the evaluations from 78 to 156 mostly solves it.
- **OLS matches LASSO** from 156 evaluations on.
- **SPEX is less accurate than LASSO here at similar budgets.** This is descriptive: there was no prediction, and SPEX's budgets cover 16–66 % of the whole table. It is the opposite of Phase A at large budgets. Real coefficients are not exactly sparse, which may explain it, but we did not test that.
- **Random heads (B4)** are almost additive: order 1 holds 98 % of the energy.

### What changes between arms

| Change | Arms | r on pairs | Pairs that change sign |
|---|---|---|---|
| Read-out position only | B1 → B5 | 0.980 | 6.1 % |
| Padding in the mean only | B5 → B2 | 1.000 | 0 % |
| Both | B1 → B2 | 0.979 | 6.1 % |
| Mean or zero ablation | B2 → B3 | 0.835 | 15.2 % |

These compare the exact coefficients of each table, without sampling. Correlation ignores scale, so size was checked separately (exploratory, after the evaluation, `posthoc_arms.py`):

- **The wrong read-out position shrinks the interactions.** Reading the last real token makes order-1 coefficients 2.45 times larger and pairs 2.36 times larger (ratio of norms). The pattern is kept: 9 of the 10 largest pairs are the same, and the 4 that change sign hold 0.2 % of the pair energy.
- **Mean and zero ablation give the same overall size but not the same pairs.** Only 6 of the 10 largest are shared. Most of the 10 pairs that change sign are small, but one is the 6th largest under mean ablation. Together they hold 9 % of the pair energy under mean ablation and 2 % under zero ablation.

### Dependence on the prompt template (exploratory)

Added after the evaluation; no verdict uses it (`posthoc_templates.py`). The 512 prompts are 8 sentence templates with 64 pairs of names each. The table compares the exact pair coefficients of different subsets of prompts, by their correlation.

| Subsets compared | B2, mean ablation | B3, zero ablation |
|---|---|---|
| Random halves of all prompts (median) | 0.997 | 0.997 |
| Same template, different name pairs (median) | 0.989 | 0.989 |
| Two different templates (median) | **0.54** (from -0.05 to 0.97) | **0.46** (from -0.02 to 0.95) |
| Four templates against the other four (median) | 0.94 (minimum 0.68) | 0.91 (minimum 0.58) |

- **The coefficients depend on the template, and this is not noise from the choice of names.** They are nearly the same for other name pairs in the same template.
- **We do not know why.** Templates differ in wording, length and verb at once, so no condition can be singled out.
- The reference of Phase B is therefore precise for the average of these 8 templates. It is not a general property of GPT-2, nor of this task.
- Of the 10 largest pairs in B2, 5 have the same sign in all 8 templates; the others agree with the mean in 6 or 7.

## Evidence for INV-01.06

INV-01.06 has not been started. For these heads and prompts only:

| Open question | Evidence |
|---|---|
| Does `coalition_sweep.py` read some prompts at a padding token? | **Yes**, 384 of 512. It lowers the mean output of the intact model from 2.76 to 0.61 and makes the interactions about 2.4 times smaller, but keeps their pattern (r = 0.98 on pairs) |
| Do order-1 effects hide poor recovery of pairs? | **Yes** at 65–78 evaluations, and hardly from 156 on |
| Is the Monte Carlo baseline weak because it is not centred? | **Only partly.** At 78 evaluations, centring raises r on pairs from 0.27 to 0.41 in B2 and does not help in B1. LASSO reaches 0.80 and 0.79 |
| Do pair signs depend on the ablation? | **Yes**, 10 of 66 change between mean and zero ablation, in one head set. Most are small pairs |
| Mislabelled EAP value, path patching, resample noise, CIF | Not studied |

*To verify:* whether SPEX's code and paper use the same residual-energy threshold (Addendum 1).

## Input for H001 v3

- In these cells one fixed rule was enough to choose by measured cost of detection: LASSO met the target at a smaller tested budget in all nine. An adaptive choice would have to beat that rule, and nothing here shows that it can.
- The better method depends on the goal (finding or measuring) and on how sparse the function is.
- Results on planted functions did not carry over to GPT-2 for SPEX. A new method should be tested on both.
- On GPT-2, the simple alternative to beat is to spend more evaluations with LASSO or OLS: 156 instead of 78 raises r on pairs from 0.80 to 0.95.
- Which pairs are large depends on the ablation. Robustness to the intervention is a candidate question, with evidence from one head set only.

## Limitations

- **Phase A** uses noiseless functions whose Walsh spectra are sparse by construction, except for the dense tail and the AND gate.
- **Phase A is easy.** Apart from the AND gate, all terms of one order have the same size, and every target is at least 2.4 times the threshold τ. Many small, unequal and noisy interactions, as a real network may have, were not tested.
- **Phase B** covers one model, one task and two sets of 12 heads. The heads were chosen after reading the paper's results.
- **M₉₀** is only resolved to about a factor of 2, because of the budgets SPEX accepts.
- **SPEX's published results** on language tasks were not reproduced (decision D1).
- **Bootstrap intervals** over a few discrete budgets can collapse to a single point, as in Pr1 at n = 128. That is not certainty.

## After the audit

Changes to this document on 2026-12-22, after the audit of `3044ca7`. The verdicts, the data and the frozen analysis did not change.

- The limit of SPEX's budgets is now stated in Pr3 and wherever costs are compared.
- **Correction.** The first version said that the interactions "change little" when the read-out position is corrected. That holds for their pattern, not for their size.
- The size of the pairs that change sign was added.
- Two limitations were added: Phase A is easy, and the GPT-2 coefficients depend on the prompt template.

## Execution

| | Used | Limit |
|---|---|---|
| Phase A | 27.2 core-hours in 82 minutes; peak memory 3.6 GB | 40 core-hours; 8 GiB |
| Slowest fit | 16.6 minutes | 20 minutes |
| Phase B | 2.5 GPU-hours | 5 GPU-hours |
| Modal | About 5.8 $ metered, covered by credits | 15 $ |

With all heads active, every arm reproduced the unmodified model within 1.2·10⁻⁶. The code did not change during the run. Modal restarted some tasks; each one uses a fixed seed, so it started again with the same input.

## Files

- `results/verdicts.json`: verdicts and intervals.
- `results/phase_a.jsonl` and `phase_a.json`: raw records and summary.
- `results/tables/`: the five exhaustive GPT-2 tables, with their provenance.
- `results/phase_b.json`: recovery scores and comparisons between arms.
- `posthoc_arms.py` and `posthoc_templates.py`: exploratory comparisons of arms and of prompt templates; no verdict uses them.
- `results/pilot_a.jsonl` and `pilot_b.json`: pilot, not used in the verdicts.

Reproduce the analysis with `python research/INV-01.05/analyze.py` (about one hour on a laptop).
