# INV-00 · Where is the knowledge stored? Pilot

**Status:** 2026-12-23. Sections 1 to 6 were written before running it (commit `5ad60ef`). Section 7 is the result: **the three criteria failed**. Category: foundations. No claim of novelty.

**In short.** "Where" has no single answer until we say what we mean by it: where training **writes**, what the network **uses**, or where it **can be changed**. A successful edit answers only the third. The pilot measures whether the first has a stable answer in the simplest case. It has none good enough to use: the change can seldom be moved cleanly, no single layer holds it, and it does not pass to networks with another start.

## 1. The question and the project

- This question is not written in INV-00 or in any other document of the repository. INV-00 trains a network on XOR and looks inside.
- The written objective is another one: extract programs that are independent, interpretable and verifiable. **That does not require knowing where things are stored.** A program that is right over its domain is right wherever the network kept its constants.
- The reverse is also true: to extract programs does not answer this question. The two must not be confused.

So this is a short pilot with a way out (section 5), not a new main line.

## 2. A successful transfer does not show where something is stored

**Deduction.** Take any network with ReLU layers that gives y = 3x + 5 on the inputs used. Two changes turn it into y = 7x + 5:

| Change only | How | Why |
|---|---|---|
| **The last layer** | Weights × 7/3, bias d → 7/3 (d − 5) + 5 | The output y becomes 7/3 (y − 5) + 5 = 7x + 5 |
| **The first layer** | Weights × 7/3, biases as they were | The network now sees 7x/3, and gives 3 (7x/3) + 5. It needs the network to be right up to 7/3 of the range |

Both are exact, both keep the 5, and they have no parameter in common. **So "I changed it here and it worked" cannot mean "it was here".**

Two more consequences:
- **None of the two needs network B.** To transfer the 7 proves nothing unless it beats writing it by hand.
- **"Where" needs a reference.** What changed is a relation between two networks, not a property of one.

Hase et al. ([2301.04213](https://arxiv.org/abs/2301.04213), abstract read) found the same gap in language models: where a fact seems to be says little about which layer is best to edit.

*What this does not cover:* knowledge that is not a scale. It is a counterexample, and one is enough against the general rule.

## 3. Three meanings

| Meaning | Question | How it is measured |
|---|---|---|
| **Written** | Which parameters change if only this knowledge changes in the training data? | Same start, same order of data, other constant |
| **Used** | Which parameters does the output need? | Take each one back to its value without the knowledge |
| **Can be changed** | Where can another value be put? | Section 2: in several places |

In a computer memory the three are the same address. **Hypothesis S1: in a network they are not.** What would refute it: that the same layer wins in the three, in most networks.

## 4. Pilot

**Networks:** A (3, 5), B (7, 5), C (3, 9), D (7, 9), for slope and constant. Size 1 → 32 → 32 → 1, ReLU, x between −1 and 1. 20 groups of four; in each group the same start and the same data.

**The transfer that needs no copy of the answer:** A + (D − C). The change from 3 to 7 is learned next to a 9 and added to a network with a 5. **B is only used to check.** This is known as task arithmetic; the design is not new.

| Condition | What it tells |
|---|---|
| A + (D − C), all the parameters | Can it be moved? |
| The same, one layer at a time | Where was it written? |
| The same, all layers but one | Which layer is needed? |
| D and C from another start | Does the place depend on the start? |
| The same, with the units put in the best matching order | Is it only the names of the units? |
| A random change of the same size | Control |
| Writing 7 by hand (section 2) | Control: it always works and locates nothing |

**Measures:** slope and constant of the best line, for x between −1 and 1; distance to that line; and the same for x between 1 and 2, never seen in training.

## 5. Criteria, written before running

| | Criterion | If met | If not |
|---|---|---|---|
| **P1** | Same start: slope within 0.4 of 7 and constant within 0.4 of 5, in at least 16 of 20 | The change can be moved, and it does not drag the other constant with it | The two are mixed even in the simplest case |
| **P2** | One layer alone gives at least 80 % of the change of slope, and it is the same layer in at least 16 of 20 | Training writes it in a stable place | **"Where" has no stable answer here, even with the same start** |
| **P3** | Another start, units matched: as P1 | The place can be compared between networks | It is a place in one training, not in the network in general |

0.4 is 10 % of the change from 3 to 7, and of that from 5 to 9.

**Predictions:** P1 met. P2 not met: the change is shared between layers. P3 not met.

**Decision, also written now**
- **P2 fails:** we stop looking for a place in the parameters. Knowledge is then described by what the network does and by which changes keep it, as H4 tries. The pilot has served to close the question.
- **P2 and P3 are met:** repeat with a function that is not a straight line, before believing it.
- **P2 is met and P3 is not:** there is a place, but only relative to a start. It would not help with a network whose training we have not seen, which is our case.

## 6. Limits known from now

- A straight line has two numbers, and 32 units for them. Real knowledge is not like this.
- The size of a change in the parameters depends on how each layer is scaled, and that can change without changing the function. So P2 is measured in the output and not in the weights.
- The layers act together: their effects one by one need not add up to the whole. That is why "all but one" is measured too.

## 7. Result

Code: [storage.py](storage.py). 20 groups, seeds 0 to 19; the 80 networks learned their line almost exactly. The code was tried first on two other groups.

| Criterion | Needed | Result | Prediction |
|---|---|---|---|
| **P1** moved, same start | 16 of 20 | **4: not met** | Wrong: we expected it to be met |
| **P2** one layer is enough, always the same | 16 of 20 | **6 (layer 2): not met** | Right |
| **P3** moved, another start, units matched | 16 of 20 | **0: not met** | Right |

| Network, starting from A (3, 5) | Slope: median and range | Constant |
|---|---|---|
| Wanted | 7 | 5 |
| A + (D − C) | 6.3 (5.1 to 9.7) | 5.0 (3.7 to 6.9) |
| Another start, matched | 4.9 (2.2 to 6.2) | 5.1 (3.4 to 6.2) |
| Another start | 2.8 (−0.1 to 5.6) | 5.0 (3.7 to 6.5) |
| Random change of the same size | 3.2 (1.8 to 6.0) | 5.3 (4.4 to 7.0) |
| By hand, last layer | 7.0 (7.0 to 7.0) | 5.0 (5.0 to 5.0) |

**What it shows**
- **The change moves, but badly.** The slope goes above 5 in 20 of 20 groups, and with a random change in 1 of 20. But it is seldom exact, it often moves the constant too, and the result is no longer a straight line.
- **Writing the 7 by hand in the last layer is better than transferring it**, in every group, and it does not locate anything.
- **Matching the units helps** (above 5 in 9 of 20, against 1) but it is not enough.

**What does not fit the simple answer "it is nowhere".** Layer 2 has the largest effect in 19 of 20 groups, measured alone and also by taking it away. Its share is 65 % in the median, from 18 % to 107 %. So there is a tendency, not a place.
- *Hypothesis, not tested:* it is not about the 7. Layer 2 has 1,056 of the 1,153 parameters, and training moves them all at a similar speed.
- *What would refute it:* that layer 2 still wins when it is no longer the largest.

**An error of section 4:** "by hand, it always works" is true only for the last layer. In the first one it needs a network that is right in a wider range (section 2 said so), and these are not: slope 6.8, constant 5.9, and a clear bend. The argument of section 2 stands for networks that are right there.

**Decision, as written in section 5:** we stop looking for a place in the parameters. This is not a proof that no method can find one. It covers one small architecture, one way of training, whole layers and straight lines.
