# INV-01.07 · Do the errors of a network show the order of its calculation? Design

**Status:** 2026-12-23. **Closed in development** (section 9): right order in 8 of 12 networks, and 10 were needed. It never named a wrong one, but it cannot see order B, for a reason that is not the size of the sample. The evaluation was not run.

**Question.** For y = s·a·b (s is the sign of c), a network may choose the sign first or multiply first. The right answers are the same. **Are the mistakes different, and do they tell which one it was?**

**Why this one.** EXTRACT gave the network layers that no input can produce, and SAME_PARTS looked for a clean division of the units. This uses only real inputs and the output.

## 1. The idea

**Deduction (exact).** If a layer is the same for two inputs, everything after it is the same, so the output is the same **and so is the error**.

**Hypothesis.** Take two inputs with the same right answer. If their errors are much closer than those of two such inputs taken at random, the network had already joined them.

| Order | Inputs it joins first |
|---|---|
| **A:** sign of b, then multiply | (a, b, s) and (a, −b, −s) |
| **B:** a·b, then the sign | (a, b, s) and (−a, −b, s); also (t·a, b/t, s) |
| **C:** sign of a, then multiply | (a, b, s) and (−a, b, −s) |

These are the four changes of [H4](H4.md). H4 looks for them inside, layer by layer. Here we look only at the output.

## 2. What is known

- **The idea is not ours.** Zhong et al. ([2306.17844](https://arxiv.org/abs/2306.17844), read in full) tell two ways of adding modulo 59 from how the output changes among inputs with the same answer. To explain one pattern they conjecture that such inputs "collapse to the same point" and that a later, imperfect step gives them the same output. That is the mechanism of section 1. Ours would be a test of it in networks of known order, with continuous numbers, and for the order of the steps.
- **The output can hold a lot about the inside.** Rolnick and Körding ([1910.00744](https://arxiv.org/abs/1910.00744), read in full) prove that the weights of many ReLU networks can be recovered from the output alone, up to the order and scale of the units. It needs conditions: that the borders of connected units cross, and free choice of inputs. In their experiments they recover the first layer of networks of up to 4 layers, and the second one of networks of 2. **To have the weights is not to have the mechanism**, but it means that "looking inside adds nothing over the output" would not refute a mechanism.

## 3. Measure

Fix |a|, |b|, |c| and the right answer y. Only four inputs are left: a and b may each be positive or negative, and then the sign of c is given by y. The error on these four inputs is, exactly, a sum of four parts (the same decomposition by signs, Walsh, as in INV-01.04):

| Part of the error | Stays the same under | Order that shares it |
|---|---|---|
| Common to the four | everything | none: it says nothing |
| Follows the sign of **a** | (a, −b, −s) | **A** |
| Follows the sign of **c** | (−a, −b, s) | **B** |
| Follows the sign of **b** | (−a, b, −s) | **C** |

**Measure:** the energy (mean square) of each of the last three parts, as a share of their sum, over many values of |a|, |b| and |c|. So S_A + S_B + S_C = 1, and the three orders are treated alike.

**Reading:** the order with **more than half**. If none has it, or if the three parts are only rounding noise, the answer is **"cannot say"**. One half is not adjusted: it means "more than the other two together".

No random pairs are needed, and there is no division by the difference between them, which could be almost 0.

## 4. What can be proved, and what cannot

**Proved (short, not reviewed).**

1. *Errors made after joining never mislead.* If the last part of the network sees only the middle step of A, (a, s·b), then with y fixed it sees only a. So its error has no part that follows the sign of b or of c. The same holds for B and C.
2. So if the inputs are joined exactly, the share of the true order is 1. **A share below 1 only says that some error came before.**
3. *A share of 1 does not prove the order.* Take a network of order A that keeps v = s·b + δ·b and then multiplies by a. Its error is δ·a·b, that is δ·s·y: it follows only the sign of c. The measure says B, with a share of 1, and the network is A.

**So this gives evidence, not proof,** and all that can mislead it is error made before joining.

**Not proved.** If the error of the first part is spread evenly over the three parts and is not related to that of the second:

> share of the true order = (ε₂² + ε₁²/3) / (ε₁² + ε₂²)

ε₁² and ε₂² are the energies in the three parts of the errors made before and after joining. This is above one half when ε₁² is less than 3 times ε₂². **The even spread is the assumption that may fail**, as in the example of point 3.

## 5. Development

**12 networks joined by parts, of known order** (4 each of A, B and C, seeds used before). There we know the exact middle step, so the error can be divided in two without training anything else: the second part fed with the exact middle step gives the later error, and the rest is the earlier one.

| Check | If not |
|---|---|
| The later error is only in the part of the true order (point 1) | The code is wrong |
| Is the earlier error spread evenly? | The formula is dropped; the measure may still work |
| Right order in at least 10 of the 12 | **Closed without evaluation** |

Then, only with arithmetic: make the earlier error larger or smaller, and see when the answer is lost.

**Controls that must not give a wrong order with confidence:** hand-made errors. Only a function of y: "cannot say". Exact network: "cannot say". The example of point 3: it must say B, and it is kept as a known failure.

**8 networks from zero without a narrow layer:** which order it names when H4 sees none. If it is almost always the same one, the reading has a bias, and it must be known before the evaluation.

## 6. Evaluation

New seeds. Fixed and published after development.

| | Networks | Met if | If not met |
|---|---|---|---|
| **E1** | 30 joined by parts, 10 of each order | Right order in at least 27. "Cannot say" counts as not right | **Closed.** The reading is not corrected |
| **E2** | 120 from zero with a narrow layer (2 and 3 units) | S_B is higher in those where H4 finds B than in those where H4 finds nothing (one-sided rank test, p < 0.01) | It works only in networks that we prepare |

**Rivals, checked before writing the method**
- **Always say B.** In the earlier evaluation 25 of the 29 orders found were B, so "agrees with H4" would give 86 % to a rival that looks at nothing. That is why E2 compares networks **with** B and **without** an order.
- **Zeros or ranks of the weights:** the joined networks have a visible seam, but the measure never sees the weights, and the seam is there for the three orders.
- **H4 itself** is right in 30 of 30 of the earlier joined networks. This measure cannot beat it there. What it would add is not needing the inside.

Also 60 networks from zero without a narrow layer: described, they decide nothing.

**H4 is not the truth** in networks from zero: of its 29 orders, only 10 held for all inputs. E2 says if two different readings agree, not if they are right.

## 7. What it would not show

- In which layer the inputs are joined, or with which operation. (a·b, s) and (y, s) join the same inputs, so B does not mean that the sign is still to be applied.
- That a network has no order.
- A program. At most it says which middle step to look for, from real inputs. The step from there to a program, which failed in EXTRACT, stays open.

## 8. What changed after the review of 7f6f4ea

| Raised in the review | Now |
|---|---|
| The formula needs the covariance of the errors, not only independence | Right. The parts of section 3 are that covariance, divided by signs, and the one assumption left is written and tested |
| It must be able to say "cannot say" | Added |
| The division may be by almost 0 | Removed |
| Errors that mislead | Added. The example of the review, an error 0.01·(a·b)², does **not** mislead: (a·b)² = y², so it is common to the four inputs. The one that does is in section 4 |

**Left out: small changes of the weights.** If the weights after a layer are changed a little, inputs that are equal in that layer still give equal outputs. It is a good way to ask *where* they are joined. But the changed weights also read what is stored in the layer and not used, so two inputs that the network treats as equal would look different. That is the problem of stored and used that we already know ([LIMITS_OF_USE](LIMITS_OF_USE.md)). To change only the constants avoids it, but it sees only slopes, and a sum has the same slope everywhere. It may be a second reading, not a correction of this one.

**Left out: joining many kinds of evidence to reduce the list of programs.** The verifier cannot take part in choosing the order: A, B and C are the same function, and all three are certified. And each filter may throw away the right program, so the losses add up. It needs first one source of evidence that is reliable, and a function that a direct search does not find; for s·a·b a direct search is enough.

## 9. Development: 20 networks (2026-12-23)

Code: [shared_errors.py](shared_errors.py). Results: [shared_errors_dev.json](results/shared_errors_dev.json).

| Networks | Right | Wrong | Cannot say | Share of the true order |
|---|---|---|---|---|
| Order A | 4 of 4 | 0 | 0 | 0.57 to 0.67 |
| **Order B** | **0 of 4** | 0 | **4** | 0.32 to 0.37 |
| Order C | 4 of 4 | 0 | 0 | 0.59 to 0.66 |
| From zero (order unknown) | | | 8 of 8 | the three between 0.32 and 0.35 |

| Check of section 5 | Result |
|---|---|
| The later error is only in the part of the true order | Yes, in the 12 |
| The earlier error is spread evenly | Yes: every part between 0.30 and 0.37 |
| The formula | Right within 0.04 in the 12 |
| **Right order in at least 10 of 12** | **8: not met. Closed** |

**Why B is not seen.** In A and C the hard step, to multiply, comes after joining, and the earlier error has between 1 and 2 times the energy of the later one. In B the multiplication comes **before**, and what is left is to change a sign, which a ReLU network does almost exactly. There the earlier error has more than 10,000 times the energy of the later one, and the limit is 3.

**So this is a limit of the idea and not of this measure: a step that is done without error leaves no trace in the errors.** Errors show an order only if something hard is done after the inputs are joined. And B is the order that networks from zero choose most (25 of the 29 that H4 found). The second criterion, about B, would have been looked for where nothing can be seen.

**What remains**
- The formula says before starting if a network of known parts can be read, and it was right.
- It did not invent an order in the 8 networks from zero, nor in the 4 of order B.
- "Cannot say" does not mean "no order": the 4 of order B have one.

**Not done, by the rule written before:** the reading is not corrected and the evaluation is not run.
