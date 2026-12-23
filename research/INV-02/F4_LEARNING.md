# INV-02 · Why do the networks not learn the rare branch?

**Status:** 2026-12-23. Sections 1 to 3, 5 and 8 were written before running what they describe. Development seeds only (1000 to 1003). The success criterion of [F4_PILOT.md](F4_PILOT.md) is **not** relaxed: largest error ≤ 0.2 inside and outside. D and E are not compared.

## 1. Four possible causes

| Cause | What would show it |
|---|---|
| **Representation**: no network of this shape computes the program well enough | A network built by hand with the same shape cannot be certified |
| **Coverage**: training does not visit the points where it fails | The largest error is ≤ 0.2 on fresh points of the training distribution, and above it in the search |
| **Optimisation**: a good solution exists and is visited, but training does not reach it | It learns when it starts from the hand-built network, or with more steps, and not from random weights |
| **Objective**: training lowers the mean error, and we ask for the largest one | It moves **away** from the hand-built network; raising the power of the loss helps |

## 2. One change at a time

Base: width 64, 40,000 steps, squared error, no choice of points. k = 2, 4, 6 and 4 seeds. Each row changes one thing.

| Name | Change | Isolates |
|---|---|---|
| `built` | Built by hand, width 32, not trained, certified with the verifier | Representation |
| `steps` | 160,000 steps | Optimisation |
| `width` | Width 128 | Architecture |
| `power4` | Fourth power of the error | Objective |
| `start` | Starts from the hand-built network; spare units random | Optimisation against objective |
| `no_irrelevant` | Without the inputs that do not matter | The task: dimension |
| `wide_gap` | Outside means ≤ 0.3 instead of ≤ 0.6 | The task: steepness of the condition |
| `only_condition` | The branches are 1 and −1 | The task: the condition alone |
| `only_operation` | No condition | The task: the operation alone |

The last four change the task. They explain; they are not candidate recipes.

## 3. Reading, fixed now

- **A change explains the failure for a k** if at least 3 of 4 networks learn with it and at most 1 of 4 with the base.
- Otherwise the median over seeds of (largest error with the change / largest error of the base) is reported, without a conclusion.
- **Representation is ruled out** for a k if the 4 hand-built networks are certified at 0.2.
- **Coverage is ruled out** for a network if its largest error on 300,000 fresh training points is already above 0.2.
- With 4 seeds these are large effects or nothing. A recipe found here must be tested with **new** seeds before it is used.

## 4. Result

`results/f4_learning.json`, 108 networks. Networks that learn, out of 4:

| | k = 2 | k = 4 | k = 6 |
|---|---|---|---|
| `built` (not trained) | 4 | 4 | 4 |
| `base` | 1 | 0 | 0 |
| `steps` | 2 | 0 | 0 |
| `width` | 2 | 0 | 0 |
| `power4` | 0 | 0 | 0 |
| `start` | 4 | 0 | 0 |
| `no_irrelevant` | 2 | 0 | 0 |
| `wide_gap` | 4 | 0 | 0 |
| `only_condition` | 3 | 0 | 0 |
| `only_operation` | 4 | 4 | 4 |

1. **Coverage is the cause that shows its sign.** In the 12 base networks the largest error on 300,000 fresh points of the training distribution is 0.02 to 0.14, inside the limit. The search finds up to 2.54 in the same domain. The networks learn what they see.
2. **It is not representation.** The hand-built network is exact except for a * b, where the error is at most 1/16. That follows from its construction and the search agrees. The rule of section 3 is **not** met for k = 4 and 6, though: see point 5.
3. **It is not a lack of steps or width.** For k = 4 and 6, more steps give larger errors (median ratio 1.30 and 1.85).
4. **The condition is what is hard**, not the operation: without it the 12 networks learn. Training also moves **away** from the hand-built solution for k = 4 and 6 (from 0.06 or less to as much as 1.15), because the loss does not see the points where it gets worse.
5. **A second problem: the verifier.** In 60 s it certified the hand-built network in 4 of 4 for k = 2, 2 of 4 for k = 4 and 0 of 4 for k = 6. An earlier run with the same networks gave 4, 2 and 1. A perfect network with k = 6 may still not be certifiable.

This also explains why choosing the hard points did not help in the pilot: they were chosen among sampled points.

## 5. A test that can refute the explanation, written before running

If coverage is the cause, training at points that sampling almost never gives must be enough, **with the same width, steps and loss**.

| Recipe | Change in the training points |
|---|---|
| `edges` | Half of the points have some coordinates moved to the ends of their range. No search |
| `search` | A quarter of each batch comes from climbing to larger errors of the current network |
| `both` | The two |

- Seeds 1000 to 1003, and four **new** ones, 1010 to 1013. The base runs on the new ones too.
- **Prediction:** for k = 4 and k = 6, at least one recipe learns in 3 of the 4 new seeds. **If none does, coverage is not the whole explanation.**
- **A recipe is valid for a k** if it learns in at least 3 of 4 new seeds. The first valid one in the order of the table is chosen.
- `search` climbs with the same method as the final check, which could flatter it. So the verifier also runs on the true program for 60 s and its counterexamples are counted.

## 6. Result of the test

`results/f4_coverage.json`, 84 networks: 72 with the three recipes and 12 of the base on the new seeds.

| Median of the largest error found (limit 0.2) | k = 2 | k = 4 | k = 6 |
|---|---|---|---|
| Base, new seeds | 0.280 | 0.607 | 1.133 |
| `edges`, 8 seeds | 0.027 | 0.040 | 0.085 |
| `search`, 8 seeds | 0.041 | 0.047 | 0.236 |
| `both`, 8 seeds | 0.021 | 0.022 | 0.028 |

**By the rule of section 5 the prediction holds.** Networks that learn, of the 4 new seeds: `edges` 4, 4 and 3 for k = 2, 4 and 6; `both` 4, 4 and 4; the base 1, 1 and 0. Only the training points changed, so **coverage is a main cause of the failure**.

**But the measure of that rule was too weak.** The search accepted 60 networks, and the verifier then found, in exact arithmetic, a point with error above 0.2 in **15 of them**:

| | Accepted by the search | Certified | Refuted by the verifier | Undetermined |
|---|---|---|---|---|
| k = 2 | 23 | 22 | 0 | 1 |
| k = 4 | 20 | 1 | 9 | 10 |
| k = 6 | 17 | 0 | 6 | 11 |

A refuted network has not learned, whatever the search says. Counting only those not refuted, of the 4 new seeds:

| | k = 2 | k = 4 | k = 6 |
|---|---|---|---|
| `edges` | 4 | 2 | 3 |
| `search` | 3 | 0 | 1 |
| `both` | 4 | 3 | 2 |

**Strict reading**
- **k = 2 has a valid recipe:** `edges`, 3 of 4 new networks certified and one undetermined.
- **k = 4 and k = 6 do not have one yet.** Some recipes reach 3 of 4 networks not refuted, but none of those new networks is certified. "Not refuted" is not "learned".
- This strict count was decided after seeing the result. It makes the criterion harder, not easier.

## 7. What follows

1. **The criterion of `DESIGN.md` §5 (search over 100,000 points and ascent) accepts networks that fail.** For k = 4 and 6 it was wrong in at least 15 of 37. The answer of the verifier must count too.
2. **For k = 6 the limit is now certification.** 0 of the 24 trained networks were certified in 60 s, and the hand-built one almost never is. Without that, no method can solve k = 6, and Q2 needs it.
3. **A hint for the central question, not a result.** With the weights, the verifier found failures that a search with questions only had missed. That search was modest and was not designed as a rival. A fair test needs a strong one with a budget fixed beforehand.
   **The hint did not hold** against a stronger search: see the correction in section 9.

**Next (section 8):** (a) add the verifier's counterexamples to the training points, a known idea (CARe, `DESIGN.md` §3); (b) measure how long certification takes for k = 4 and 6 with more than 60 s. Neither relaxes the error of 0.2.

## 8. Counterexamples of the verifier, and more time to certify. Written before running

k = 4 and 6. Every network starts with the recipe `both` (40,000 steps).

| Arm | After that |
|---|---|
| `verifier` | Up to 8 rounds: 20 s of verification; the counterexample and 63 points around it go into the training points; 4,000 more steps. It stops if it is certified |
| `more` | The same 8 rounds of 4,000 steps, without the verifier. It separates the effect of the counterexamples from that of training longer |
| `built` | Hand-built, not trained: what the verifier can do with an almost perfect network |

At the end, one verification of the true program with **600 s** instead of 60. Seeds 1000 to 1003, and 1020 to 1023, never used before.

**Reading**
- **Valid recipe for a k:** at least 3 of the 4 unseen networks are **certified** at 0.2 in 600 s. The search no longer counts.
- **The counterexamples help** if `verifier` has fewer refuted networks than `more` over the 8 seeds, by at least 3. Otherwise no difference is claimed.
- **The verifier is the limit for a k** if fewer than 3 of the 4 hand-built networks are certified in 600 s. Then better training cannot be enough by itself.
- 600 s is ten times the limit of the controls. If it is adopted, the cost of the evaluation changes and `DESIGN.md` must say so.

## 9. Result of section 8

`results/f4_certify.json`, 40 networks, 4.0 core-hours. True program at 0.2, with 600 s.

| | Networks | Certified | Refuted | Undetermined |
|---|---|---|---|---|
| k = 4, `built` | 4 | 4 (in 3 s) | 0 | 0 |
| k = 4, `more` | 8 | 4 | 4 | 0 |
| k = 4, `verifier` | 8 | **6** | 1 | 1 |
| k = 6, `built` | 4 | 2 (in 83 and 89 s) | 0 | 2 |
| k = 6, `more` | 8 | 0 | 7 | 1 |
| k = 6, `verifier` | 8 | 0 | 6 | 2 |

**By the reading of section 8**
- **No valid recipe for k = 4 or k = 6.** Unseen networks certified with `verifier`: 2 of 4 and 0 of 4; 3 were needed.
- **The counterexamples help for k = 4** (1 refuted against 4, the difference of 3 that was asked for). **For k = 6 no difference is claimed** (6 against 7).
- **For k = 6 the verifier is a limit by itself:** it certifies only 2 of the 4 hand-built networks. For k = 4 it is not.

**What else it shows**
1. **More time does decide.** For k = 4, 15 of the 16 trained networks are certified or refuted within 600 s. A certificate costs 79 to 603 s in trained networks, and 3 s in hand-built ones with the same function.
2. **The search with questions is blind here.** It found no error above 0.2 in any of the 32 trained networks. The verifier found one in **18**, up to 0.47 in `verifier` and 0.56 in `more`. This adds to the 15 of section 6. That search is still not a strong rival, so it is a reason to do the comparison and not its result.
   **Corrected later the same day: it was that search, not questions in general.** A stronger one ([ACCESS.md](ACCESS.md)), also with questions only, found errors above 0.2 in 8 of 16 networks trained with recipe `more` and the same seeds, in at most 35 s each. In those runs the verifier found 5, with the same limit of 60 s.
3. **Why the counterexamples did not help for k = 6.** In 4 of the 6 refuted networks the rounds, of 20 s each, found one counterexample or none; in 3 of them the final one took more than 80 s. Longer rounds are the first thing to try. This is an explanation after the fact, not tested.
