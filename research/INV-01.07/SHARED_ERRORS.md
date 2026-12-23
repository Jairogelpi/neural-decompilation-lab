# INV-01.07 · Do the errors of a network show the order of its calculation? Design

**Status:** 2026-12-23. Design only. No code, no network trained, not approved to run.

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

For each change: D = size of N(x) − N(x′) for pairs joined by that change, divided by the same size for **random pairs with the same right answer**. Both are root mean squares.

- D near 0: joined before the errors were made. D near 1: not joined.
- An error that depends only on y disappears by itself, because both inputs have the same y.
- **Reading:** for each order, the largest D of the changes it joins, divided by the smallest D of the others. The order with the lowest value is the answer. There is no threshold, so it always names one: **it cannot say "no order"**.

## 4. When it must fail

The errors made **before** joining are not shared. If ε₁ is the error that reaches the output from the first part and ε₂ that of the second, and they are independent:

> D² ≈ ε₁² / (ε₁² + ε₂²) for the changes that are joined, and ≈ 1 for the others.

So **if almost all the error comes from the first part, nothing can be seen**. If both are equal, D ≈ 0.7. In our joined networks both parts are trained in the same way, so the difference may be small. **This is the greatest risk, and the formula can be tested,** because there we know the two parts.

## 5. Development

12 networks joined by parts, of known order (4 each of A, B and C, seeds used before), in three versions: as they are, with the first part trained less, and with the second part trained less.

| Check | If not |
|---|---|
| D follows the formula of section 4 in the three versions | We do not understand the measure: stop |
| Right order in at least 10 of the 12, as they are | **Closed without evaluation** |

Also 8 networks from zero without a narrow layer: which order it names when H4 sees none. If it is almost always the same one, the reading has a bias, and it must be known before the evaluation.

## 6. Evaluation

New seeds. Fixed and published after development.

| | Networks | Met if | If not met |
|---|---|---|---|
| **E1** | 30 joined by parts, 10 of each order | Right order in at least 27 | **Closed.** The reading is not corrected |
| **E2** | 120 from zero with a narrow layer (2 and 3 units) | The value for order B is lower in those where H4 finds B than in those where H4 finds nothing (one-sided rank test, p < 0.01) | It works only in networks that we prepare |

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
