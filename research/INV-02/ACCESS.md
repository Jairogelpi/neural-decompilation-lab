# INV-02 · Do the weights help to find a hidden branch?

**Status:** 2026-12-23. Written and committed **before** running the new networks. It is a separate comparison, not the evaluation of [DESIGN.md](DESIGN.md), which is still not approved.

## 1. Why

Q2 compared D and E, but both read the weights ([F4_PILOT.md](F4_PILOT.md)). Here the comparison is **with and without** weights, on one step: finding that a program ignores a branch.

## 2. What development showed

- **Hidden faults (error above 0.2, 60 s, 32 networks).** A strong search with questions only found 10. The verifier found 5, all among those 10. **No advantage of the weights.** The verifier also certified 9, which questions can never do.
- **The branch of F4 is too easy.** It is in a corner, and any search tries the ends of the range. Everyone finds it in less than 0.1 s, also with k = 8.
- **A branch in the interior is not.** k inputs must be near k interior values. 8 networks per cell, median seconds:

| | Best search | Uniform points | Verifier |
|---|---|---|---|
| Trained, k = 6 | 0.15 | 0.09 | 0.05 |
| Trained, k = 8 | 2.2 | 1.5 | 0.10 |
| Hand-built, k = 6 | 0.73 | 0.34 | 5.6 |
| Hand-built, k = 8 | 51 | 12 | not found in 5 of 8 |

- **Uniform points beat our search**, so the first figures were flattering to the weights. Against the best of the two in each network, the ratio for trained k = 8 goes from 0.09 to 34, with median 4.4.
- **In hand-built networks it is the other way round.** We do not know why.

## 3. Comparison

- **Networks:** trained with the recipe of `access.py`, k = 6 and 8, seeds 2000 to 2029, never used. All count, learned or not; their errors are reported.
- **Task:** the program without the branch, on the whole cube, without any hint. Find a point with error above 1, checked in exact arithmetic. 60 s per method, one core, random order of methods.
- **Without weights:** the faster of our search and uniform points **in each network**. No real method could choose so well: it favours the questions.
- **With weights:** the verifier.

**Measure:** time without weights / time with weights. Median and 95 % bootstrap over networks. If only one method finds the point, the 60 s of the other are a bound, on the side against the weights. If none does, the ratio counts as 1.

| 95 % interval for k = 8 | Conclusion |
|---|---|
| All ≥ 2 | The weights help to find the branch, in these networks |
| All > 1 | They help, by less |
| Contains 1 | No difference shown |
| All < 1 | They do not |

k = 6 is reported with the same table, as secondary. **Prediction:** k = 8 above 1, and k = 6 contains 1.

## 4. What it cannot show

- Times depend on our programs. The number of questions is also reported.
- With questions, the weights of a ReLU network can be recovered in polynomial time, except for units that almost never change sign ([2310.08708](https://arxiv.org/abs/2310.08708)). That rival is not here.
- One family of tasks, small networks, one recipe.

## 5. Result (run after commit `96917e2`)

`results/access.json`, 60 new networks. All four methods found the branch in all of them.

| | Best search | Uniform points | Verifier | Ratio, median (95 %) | Networks where the verifier is faster |
|---|---|---|---|---|---|
| k = 6 | 0.14 s | 0.06 s | 0.05 s | 0.94 (0.68 to 1.16) | 11 of 30 |
| **k = 8** | 3.2 s | 1.4 s | 0.56 s | **2.95 (0.81 to 7.27)** | 20 of 30 |

**By the rule of section 3, no difference is shown for k = 8.** The interval contains 1. The prediction for k = 8 fails; the one for k = 6 holds.

**Strict reading**
- This is not evidence that the weights are useless. The ratio goes from 0.02 to 46: the verifier is much faster in some networks and much slower in others, and 30 networks are few for that spread.
- More networks could narrow the interval, but deciding it now, after seeing the result, would be choosing when to stop. It would need a new registration.
- In 25 of the 30 networks with k = 8, the largest error seen inside the branch is above 0.2. They have the branch, but did not learn it well.
- **What the weights have given in all our tests is the certificate, not the discovery.** Questions can never certify.
