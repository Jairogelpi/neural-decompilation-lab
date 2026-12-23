# INV-02 · Rare branches: can the networks of F4 be trained and certified?

**Status:** 2026-12-23. Sections 1 to 3 were written before running. Development networks (seeds from 1000), never to be used in the evaluation. D and E are not compared here: E has no conjunctions yet.

## 1. Before measuring times: the verifier

Its two phases, light and full, took one third and two thirds of the time limit. A case that the light phase cannot solve wastes that third. New order: light 2 %, full 8 %, light 30 %, full 60 %. The bounds do not change, only how long each phase runs.

**It is adopted only if** the 1,000 controls pass again with the criterion of `DESIGN.md` §6: no wrong answer and at most 5 % undetermined per family.

## 2. The networks

- 10 inputs in [−1, 1]. **Inside** the branch, k chosen inputs are all ≥ 0.8. **Outside**, at least one is ≤ 0.6. The rest of the cube is left out, as the band around c = 0 was.
- Two other inputs, a and b, give the output: two different operations among a + b, a − b and a·b, one inside and one outside. Each threshold leaves 10 % of its range, as in the design. Ignoring the branch costs at least 4ε there.
- ε = 0.2, which is 5 % of an output range of 4.
- **Training:** two hidden layers, Adam, 40,000 steps. A third of the points inside, a third just outside (some of the k conditions missing) and a third uniform.
- **Tried:** k = 2, 4, 6; width 32 and 64; with and without choosing the points with the largest error; 2 seeds. 24 networks.

## 3. Reading, fixed now

- **Learned:** the largest error found, by search over 100,000 points and local ascent, is ≤ ε inside and outside.
- **Certifiable:** the verifier certifies the true program in 60 s. It is the ceiling of any method.
- **D:** its result and time, 120 s, at most two operations per expression.
- For each k, the recipe for the evaluation is the narrowest one that learns in both seeds. **If none does, that k is not evaluated with this recipe.**
- **What D's time decides.** If D meets the rare branch in a small share of its total time, E cannot be twice as fast however good it is, and Q2 should be reconsidered before building E.

## 4. Result (2026-12-23)

**The verifier: the new order is adopted.** 0 wrong answers in 1,000 controls and the same 6 cases undetermined as before (V2 5 of 200, V4 1 of 300). Total cost 0.39 core-hours instead of 1.14. K4 and K5 at ε = 1 % now take 3 to 4 s instead of 41 s (`results/step3_k4_k5_new_order.json`). The check against Z3 was repeated later, after the correction in [ROUNDING.md](ROUNDING.md): 40 of 40.

**The networks: no recipe is valid, for any k.** 2 of 24 learned, both with k = 2, and no recipe did in both seeds. By the rule of section 3, no k is evaluated with this recipe.

| k | Learned | Best network: largest error inside / outside (limit 0.2) |
|---|---|---|
| 2 | 2 of 8 | 0.167 / 0.179 |
| 4 | 0 of 8 | 0.487 / 0.087 |
| 6 | 0 of 8 | 0.390 / 0.075 |

"Best" is the one whose worse side is smallest. In the other 22 the verifier finds a counterexample to the true program, so no method could certify it at 5 %. Choosing the hard points did not clearly help. More steps, wider networks or a wider gap have not been tried.

**D.** It recovered the program in the two networks that learned. It met the branch in 0.01 and 0.04 s, out of 1.4 and 20.8 s. Almost all the rest is the final certificate, which E must also pay.

## 5. Follow-up: how long does the verifier take to meet the branch?

Exploratory, decided after seeing section 4, with no criterion fixed before. `results/f4_leak.json`. The verifier receives the program **without** the branch, on 9 exact networks built by hand and 12 trained ones (k = 2, 4, 6). Most of the trained ones do not meet the criterion of section 3, so ε = 1 is used there to ignore their own errors.

- The domain of F4 gives the branch away: its first box **is** the branch. So the whole cube was also tried, without that hint.
- In all 21 networks, with and without the hint, a point inside the conjunction appears in **less than 0.07 s**. On the whole cube, always in the first region examined. The time does not grow visibly with k.
- "Inside" means that the k inputs are above 0.6. On the whole cube this includes the band from 0.6 to 0.8.

**Why.** The verifier bounds the network with its weights, and the point where that bound is worst is already a good candidate. **D reads the weights too**, through its verifier.

## 6. What follows

1. **Q2 cannot be confirmed as it is written.** It asks E to be twice as fast as D in total time, but there is almost no discovery time left to save in these networks.
2. **D against E does not answer "do the weights help?".** It compares two ways of reading them. The method without weights is B, and at k = 6 it needs about 3 million random questions to see the branch.
3. This does not show that the weights are useless, nor that they win. A strong search with questions only has not been tried, and random sampling is a weak rival.

**Proposed change, not adopted:** make the central comparison *with* against *without* access to the weights. D stays as the method with access. The rival is a strong search that only asks questions. Discovery and certification are timed apart. E becomes secondary.

**Before that,** F4 needs networks that learn the branch. Hand-built ones can test the methods, but not whether trained networks behave the same.
