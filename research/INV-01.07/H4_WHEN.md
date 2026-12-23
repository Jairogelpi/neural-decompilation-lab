# INV-01.07 · H4: when does training from zero produce stages?

**Status:** 2026-12-23. Sections 1 to 4 are **development**. Section 5 is an evaluation written before running it (commit `2768f6d`); section 6 has its result. Follows [H4_CURVED](H4_CURVED.md), section 6.

**In short.** With a very narrow middle layer, some networks trained from zero find an order by themselves, and it is always the same one: multiply first, then choose the sign (B). Sharing outputs and penalising large weights did not produce a clear one.

**Limit found later:** "multiply first" (B) says too much. Knowing (a·b, s) is the same as knowing (y, s), because s² = 1. So a and b are already joined in that layer, but the sign may have been applied too ([EXTRACT](EXTRACT.md), section 1).

## 1. What was tried

Networks of 4 layers of 64 units, trained from zero for y = s·a·b, one change at a time, 8 networks each:

| Change | Detail |
|---|---|
| Narrow | The second layer has 2, 3 or 4 units |
| Shared outputs | Three outputs that need only the middle step of A, or only that of B |
| Decay | Every weight shrinks a little at each step: 0.01, 0.1 or 0.3 |

## 2. How it is read

An order is **found** if a layer before the last hidden one has d ≤ 0.125 for exactly the changes that the program forgets, and clearly keeps the others: d ≥ 0.5 for the flips and ≥ 0.2 for `stretch`, which is always smaller. Only networks with error ≤ 0.01 count.

**This rule was changed after seeing the data.** The one of H4_LIMITS (forget some, not all) also accepted layers where y was almost finished and everything was small, as with strong decay. The new one is stricter. On earlier networks it is right in 90 of 90 joined ones and finds nothing in 66 of 66 from zero.

## 3. Result

| Change | Valid networks | Order found |
|---|---|---|
| None | 8 | 0 |
| **Narrow, 2 units** | 7 | **2, both B** |
| **Narrow, 3 units** | 8 | **2, both B** |
| Narrow, 4 units | 8 | 0 |
| Shared outputs, A or B | 16 | 0 |
| Decay, the three values | 24 | 0 |

**The clearest one** (2 units, error 0.003): from the first layer to the third, `flip_ab` and `stretch` are at 0.06 or less, and the other two flips between 1.35 and 2.0.

**Other things seen**
- **Decay moves the end of the calculation forward.** With 0.3, y is almost finished at layer 3, and in some networks at layer 2. On the way `flip_ab` goes first, as in B, but the picture is not clean.
- **Shared outputs did not help**, although the task asked for the middle step. We expected the opposite.
- **The second condition (use) fails in all the networks where an order is found.** It assumes that the layer holds the variables along straight lines. A layer of 2 units can hold them along a curve. So the evidence here is only the first condition: **which inputs are the same**, not how the rest is calculated.

## 4. What it changes

**Explanation C is not general.** "Training from zero does not learn stages" is false as a rule: it depends on the network. In wide ones we have never seen them.

**Hypothesis H4c: the order found is the one whose middle step keeps the least.** After B's middle step there is one number and one sign (a·b, s). After A's or C's there are two numbers. If the network is short of room, B is the cheapest.
- *Known ideas behind it:* the information bottleneck, and compression in general. Novelty is not established and was not searched.
- *Different from:* "a narrow layer makes networks simpler". H4c says **which** order appears.
- *What would refute it:* a function in which the order that keeps the least is another one, and the networks still choose the one that multiplies first.

**Against it**
- 4 networks are few. Most narrow networks show no order.
- B may be favoured for other reasons: it treats a and b in the same way, or it is easier to learn.
- The narrow layer was our decision. The network chose the order, not the place.

## 5. Evaluation, written before running it

**Networks, new seeds (4000 to 4059):** 60 without change, 60 with 2 units and 60 with 3. Rule of section 2, unchanged.

| Criterion | If met | If not |
|---|---|---|
| More orders found in the narrow networks (2 and 3 units together) than in those without change: one-sided Fisher test, p < 0.01 | **Training from zero can find an order**, and a narrow layer makes it more likely | It is not shown; the 4 of section 3 could be luck |
| At least 12 orders found, and at least 80 % of them are B | The order is not chosen at random | H4c loses its basis |

**Prediction:** an order in 15 to 40 % of the narrow networks, none in the others, and almost all of them B.

**What it cannot show:** H4c itself. That needs another function, where the order that keeps the least is a different one. It is the next step if both criteria are met.

## 6. Result of the evaluation

| Networks | Error ≤ 0.01 | A | B | C | Orders found |
|---|---|---|---|---|---|
| No change | 60 of 60 | 0 | 0 | 0 | 0 |
| Narrow, 2 units | 41 of 60 | 0 | 16 | 2 | 18 (44 %) |
| Narrow, 3 units | 57 of 60 | 1 | 9 | 1 | 11 (19 %) |

- **First criterion met.** 29 of 98 against 0 of 60, p = 1.5·10⁻⁷. Training from zero can find an order, and a narrow layer makes it more likely.
- **Second criterion met.** 29 orders found, 25 of them B (86 %).
- **Predictions:** 15 to 40 % with an order, and it was 30 %. None in the others, right.

**What does not fit so well**
- **4 of the 29 are A or C.** B is preferred, not compulsory. In development all were B.
- **7 of 10 narrow networks show no order.** We do not know if they have none or if H4 does not see it.
- **22 narrow networks did not count**, because of their error: 19 of those with 2 units.
- **The old condition of use** (≤ 0.3) holds in only 1 of the 29. What it means, and a better test, in [H4_COST](H4_COST.md).

**Added later:** in only 10 of the 29 the order holds for all inputs. In at least 15 it holds for one sign of c only, and the median hid it ([H4_COST](H4_COST.md), section 7).

**This does not show H4c.** Its first test, also in [H4_COST](H4_COST.md), failed.
