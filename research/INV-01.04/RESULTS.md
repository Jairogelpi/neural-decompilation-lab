# INV-01.04 · Results

Evaluation run on 2026-12-22 (UTC) under `DESIGN.md` and its Addenda 1–10. The manifest accepted all 17,701 planned records (52 configurations, evaluation seeds only, one commit, one environment). Every number here comes from `results/`; the verdict rules were fixed before any evaluation seed was used.

## Verdicts

| Prediction | Verdict | Main evidence |
|---|---|---|
| **Pr1** U-statistic never needs more evaluations than finite differences for n ≤ 1000 | **Refuted** | Finite differences are cheaper in 5 of 12 cells: n = 256 (ε = 0.03, 0.01) and n = 1000 (all three ε) |
| **Pr2** Chebyshev needs fewer evaluations than finite differences at every n | **Refuted** | Finite differences are cheaper in all 12 cells |
| **Pr3** Certified method keeps FWER ≤ α, LASSO classifier does not | **Inconclusive** | No certified cell shows violation, but neither does any LASSO cell: 0 errors in 500 runs at each budget |
| **Pr4** Coefficients exactly at the threshold stay undetermined | **Confirmed** | 0 of 500 runs decided any (Wilson 95 % upper end 0.8 %) |
| **Pr5** 1.5 ≤ R_cert ≤ 10 at the centre, and slow growth with n | **Confirmed** | R_cert = 5.10, CI [4.99, 5.20]; slope 0.17, CI [0.13, 0.20] |
| **Pr6** Sparsity changes the U-statistic less than LASSO | **Inconclusive** | RMSE ratios 1.13 (U) and 1.08 (LASSO); statistic 0.05, CI [−0.09, 0.16] |
| **Pr7** Additive logits have no energy above order 1, sigmoid outputs do | **Confirmed** | 3·10⁻³² against 2.2·10⁻⁴ |

Pr3, Pr4 and Pr5 are conditional on Appendix A. An AI review found no error and supplied its unstated hypotheses ([review](APPENDIX_A_REVIEW.md)); a review by an independent mathematician is pending. No evidence of violation is not proof of coverage.

Two verdicts need care (added after the review; the verdicts do not change):
- **Pr4 is weak evidence.** If the theorem holds, only about 0.09 of 500 runs are expected to decide a threshold coefficient, so 0 of 500 was nearly automatic.
- **Pr5 measures an oracle cost.** Each run stops when every coefficient of the *true* target set is labelled, and a real user does not know that set. R_cert is not the cost of a deployable procedure.

## Pr1 and Pr2: evaluations to reach ε

Point estimates of M_ε for mechanism P2. "100" is the smallest budget, so the true value may be lower.

| n | ε | U-statistic | Finite differences | Chebyshev D = 4 |
|---|---|---|---|---|
| 6 | 0.03 | 100 | 100 | 264 |
| 6 | 0.01 | 100 | 100 | 2,423 |
| 6 | **0.005** | 100 | 1,453 | 11,376 |
| 32 | 0.03 | 100 | 100 | 252 |
| 32 | 0.01 | 110 | 112 | 2,204 |
| 32 | **0.005** | 253 | 1,388 | 8,708 |
| 256 | 0.03 | 250 | 100 | 245 |
| 256 | 0.01 | 779 | 121 | 2,131 |
| 256 | **0.005** | 1,581 | 1,537 | 9,849 |
| 1000 | 0.03 | 1,005 | 100 | 305 |
| 1000 | 0.01 | 3,071 | 113 | 2,457 |
| 1000 | **0.005** | 6,215 | 1,587 | 9,545 |

- **Only ε = 0.005 is informative.** The zero estimator, which costs nothing, has RMSE 0.006 and already meets 0.03 and 0.01.
- **Pr1 at ε = 0.005.** The U-statistic is 9–20 times cheaper at n = 6 and 3.5–8 times at n = 32 (95 % CIs). At n = 256 there is no clear difference. At n = 1000 finite differences are 3–6 times cheaper. The refutation therefore does not rest on uninformative cells alone.
- **Pr2 at ε = 0.005.** Chebyshev needs 4–13 times more evaluations than finite differences, depending on n.
- **At finer precision the order changes** (secondary ε, point estimates, no verdict). At ε = 0.002 and n = 1000: U 15,676, Chebyshev 57,797, finite differences 83,163. At ε = 0.001 finite differences do not reach the target within 10⁶ evaluations at n = 6, 256 and 1000 (censored).

## Pr3, Pr4 and Pr5: certification

- **Certified method:** 0 errors in 500 runs in each of its 10 cells, all "conservative" under A1.4. Every run completed. Some cells share masks, so these are not 5,000 independent trials.
- **LASSO and OLS classifiers:** also 0 errors in 500 runs at M = 10³, 10⁴ and 10⁵. The predicted LASSO failure did not appear in this scenario, and the scenario is not changed afterwards.
- **Price of certification at n = 32:** 5.10 times the frozen M_point. With the uncertainty of M_point, the CI is [3.98, 6.54]. Counting the evaluations actually executed, it is 9.59; completion is only checked every 2,000 evaluations, so a median of 2,128 becomes 4,000.
- **Equal risk (Addendum 7).** At n = 32 the uncertified baseline had FWER 0.6 % at M_point and is "conservative", so the price can also be read at equal risk (both methods meet FWER ≤ 5 %), with the CI [3.98, 6.54]. **The growth part cannot:** the baseline is inconclusive at n = 6, 10 and 16. Growth is stated only relative to the frozen M_point; with its uncertainty, the slope CI is [−0.34, 0.48].

## Q3 and Q4 (descriptive)

- **Q3.** From M = 10⁴ on, the U-statistic, LASSO and OLS have similar RMSE at n = 32 (3–5·10⁻⁴ at 10⁴, about 10⁻⁴ at 10⁵). At M = 10² LASSO is better than the U-statistic, and at 10³ OLS is much worse than both.
- **LASSO single fit vs path:** not equivalent at M = 10² (difference up to 1.0·10⁻³); at most 5·10⁻⁸ from M = 10³ on. Costs are attributed only there.
- **Q4 size: one violation.** The approximate batch-t presence test at M = 10³ and α = 0.01 rejects 2.4 % of the time when E_{>2} = 0. The other 17 size cells show no violation. The test is not calibrated in that cell.
- **Q4 power.** At M = 10⁴ and α = 0.05, presence is detected in 76 % of runs at E_{>2} = 0.0015 and in at least 99.8 % from 0.003 on. At M = 10³ power is low (38 % at 0.006).
- **Stability bound.** Its plug-in estimate falls below the true value in 5.5–48.5 % of runs at M = 10² (P2), and never from 10³ on.

## Deviations and limitations

- **Execution (Addendum 10).** The run used Modal instead of the laptop: 100 containers at most, 4.8 minutes, 7.1 core-hours. The code is the frozen commit `000a9e8` (version `118ce6670629`). CPU times are not comparable with the budget.
- **Bootstrap intervals** are approximate, above all the simultaneous ones of Pr1 and Pr2 at R = 200.
- **Scope.** Planted Walsh spectra with bounded values and uniform masks only. Nothing here has been tested on a real network.
- **Baselines.** Several tuned values sit at the edge of their grid (`tuning.json: edge_optima`), including the finite-difference ρ at M = 10² and the Chebyshev r at every budget.
- The run has been repeated (see below) but not reproduced independently.

## Repetition

On 2026-12-22 the whole evaluation was run again on Modal, in a separate clone, with the same frozen code and seeds, and analysed again.

| Comparison with the published run | Result |
|---|---|
| Records | 17,701 of 17,701; the manifest accepted them |
| Bitwise identical (times, memory and environment aside) | 15,113 |
| Largest difference in the other 2,588 | 2.4·10⁻¹⁴ |
| Labels, errors and counts | No difference |
| Verdicts Pr1–Pr7 | The same |

This shows that the result is repeatable and does not depend on scheduling. It does **not** show that the code is correct or that the conclusions hold for other seeds, and it is not an independent reproduction. The repeated records are not stored in the repository; `modal_eval.py` generates them again.

## Files

- `results/eval/`: raw records and `PRERUN.json`.
- `results/verdicts.json`: verdicts with every interval and the provenance.
- `results/q1.json` (Q1 and Q2), `q3.json`, `q4.json`, `q5.json`, `control.json`.

Reproduce the analysis with `python research/INV-01.04/analyze.py`.
