# INV-01.07 · H4: curved redundancy, and a repair test that failed

**Status:** 2026-12-23. **Development**: no criterion was fixed before looking. Follows [H4_LIMITS](H4_LIMITS.md), section 7. The proof has not been reviewed by anyone else.

**In short.** No criterion can resist all curved redundancy. A second test, "how easily can the network be repaired so that it forgets?", found the true order where H4 did not. Then an attack showed that it looks at what is **stored**, not at what is **used**. It is kept only for what it can still say: that something is absent.

## 1. A limit of the problem, not of the method

**Claim.** Take a criterion that looks at one layer h and the rest of the network T, and gives the same answer
1. when a unit without use is added or removed, and
2. when T is changed without any effect on the output for real inputs.

Then it gives the same answer for **all** networks with the same function, at any layer.

**Proof.** Let (h, T) and (h′, T′) be two of them. Put them side by side: the layer is (h, h′). With the output taken from T, h′ has no use. Now take the output from T′. For every real input the result is the same, so this is a change of type 2, and h has no use. Remove it: what is left is (h′, T′). ∎

- Curved redundancy is a change of type 2. **H4 is not covered because it does react to it**: it tests activations that no input produces. That is why it can tell programs apart, and also why it can miss a true one.
- Exact answers only. A criterion that measures **how large** the change must be is not covered. That is the idea of section 3.
- The claim is about criteria of this kind. It does not say that mechanisms do not exist.

## 2. H4 with more and more curved redundancy

Networks trained by parts, 4 per order. Layer 2 also holds 16 functions of the input; they reach layer 4 by two ways that cancel. The output does not change. Strength: size of those weights against the normal ones.

| Strength | H4 at layer 2, first condition | Second condition (use) |
|---|---|---|
| 0 | 12 of 12 | 12 |
| 0.1 | 12 | 12 |
| 0.3 | 10 | 12 |
| 1 | 2 | 5 |
| 3 | **0** | **0** |

**A defect of the construction:** the two ways meet before the end of the stage, so layer 3 was clean and H4 still met its first condition there. The table is about layer 2 only.

## 3. The repair test

For a layer and a program, train only what comes after the layer so that it forgets what the program says, with the same output for real inputs (2,500 steps). Then compare the error that remains for A, B and C. **Advantage** = error of the second best / error of the best.

| Layer 2 | Best is the true one | Advantage, median (range) |
|---|---|---|
| Strength 0 | 12 of 12 | 23 (9.5 to 38) |
| 1 | 12 of 12 | 6.7 (4.9 to 10) |
| 3 | **12 of 12** | 3.7 (2.3 to 6.5) |
| **From zero**, 12 networks | — | **1.09 (1.01 to 1.38)** |

In the networks from zero the best program is not always the same one, and in layers 1 and 3 the medians are 1.21 and 1.07.

## 4. The attack, and why the test is rejected

A whole network with **another** order is put next to the first one and connected with weight 0. It has no effect on the output. 12 + 12 networks, layer 2:

| | Best is the true one | Best is the added one | Advantage |
|---|---|---|---|
| Known order, strength 3 | 10 of 12 | 2 | 1.35 (1.05 to 2.1) |
| **From zero** | — | **12 of 12** | **2.7 (2.0 to 3.2)** |

**False positive in all the networks from zero.** The test gives them an order that they do not use, with an advantage like that of a true one. It follows the proof of section 1: raising a weight that is 0 is a cheap repair.

**H4 is not deceived:** it kept no false program in any of the 24.

## 5. What each test can say

| H4 | Repair | Reading |
|---|---|---|
| Keeps a program | — | The network uses it at that layer |
| Keeps none | One stands out | It is stored there. **Used or not: undecided** |
| Keeps none | None stands out | No sign of these programs, stored or used, **in the form tested** |

**The networks from zero are in the third row.** The attack helps here: when an order was present in layer 2, even unused, the test saw it in 12 of 12 (advantage of at least 2.0); without it, the advantage was at most 1.38.

**For the three explanations**

| | Effect of these data |
|---|---|
| **A.** There are operations and H4 does not see them | Less likely for A, B and C stored as in our networks: the second test would see them |
| **B.** Operations that are distributed and entwined | **Open.** Another form of storage could escape both tests |
| **C.** An approximation of the whole function, without these stages | It fits the data. **Not proved** |

At layer 3 the test is weak: with the added network the advantage was only 1.02 to 1.98. Nothing is concluded there.

## 6. Next

The question becomes: **when does training from zero produce stages?** So far, never in our networks, and the only known orders were put there by us. The smallest experiment is to train from zero with one change at a time and look with H4, which is the test that was not deceived:
- a middle layer of 2 or 3 units, which leaves no room to keep everything;
- several outputs that need the same middle step;
- weight decay.

If one of them makes an order appear, there will be the first case of an order that **training** found, and H4 can be judged on it. If none does, C becomes stronger for this function.
