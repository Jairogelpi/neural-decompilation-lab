# INV-01.07 · Diagnosis after the negative pilot

**Status:** 2026-12-22. Development work, not an evaluation. Same five development networks and five untrained ones as the pilot. No T2 network, no evaluation seed. H001 v3 is not reformulated here.

## 1. Plan (written before running)

| | Question | How |
|---|---|---|
| **A** | Why does our method miss a gate unit in K1? | Compare replacement values for that unit: zero, mean and maximum |
| **B** | Can we find the directions of K3 without being told? | Learn them from interventions; the known rotation is not used |
| **C** | Do linear directions do better than whole units in the trained networks? | Against the unit search of the pilot (0.69) |
| **D** | Do they predict new interventions? | Learn on one variable at a time; test on new inputs, and on **pairs of variables from two different sources**, a kind never used for learning |
| **E** | Do we also "find" mechanisms that are not there? | Untrained networks, and a **wrong program**: the same form with the condition a > 0 instead of c > 0 |

**Method.** As in DAS: each variable gets a block of k orthonormal directions in one layer. Interchange replaces only that block. The rest of the space must have no effect. Directions are learned by gradient descent on the squared error between the network and the program's prediction, from 4,000 fixed inputs.

**Restrictions, fixed now**
- Linear and orthogonal only. The network's weights do not change.
- k = 4 per variable is the main setting. k = 1 and k = 8 are reported as sensitivity.
- Three random starts; the one with the lowest *learning* error is kept.
- Score, tolerance (0.15) and numerical error as in the pilot. Untrained networks are rescaled to the output spread of the trained ones, and their "program" uses their own outputs, so that it is exact before intervening.

**How the results will be read, fixed now** (medians over the 5 networks, test interventions, mean of the two layers, form *select* in layer 1 and *gated* in layer 2, as in K1)

| Reading | Condition |
|---|---|
| Directions work better than units | Score ≥ 0.79 (0.10 above the unit search) |
| The result is specific | At least 0.10 above the wrong program **and** above the untrained networks |
| It generalises | On new pairs, at most 0.10 below new single interventions |

If any of the three fails, linear directions are not adopted.

**Change before running on any trained or untrained network.** The first optimiser did not pass the control: on K3 it reached 0.75 on single interventions and 0.70 on pairs, although an exact solution exists. It was corrected using K1 and K3 only (gradient projected on the tangent space, and one step size for all entries). It then scores 1.00 on both for k = 1, 4 and 8 and learning rates 0.01, 0.03 and 0.1. The rate 0.03 is used. The readings above did not change.

## 2. Results

`diagnosis.py`, 47 minutes on a laptop, 0 $. All numbers are in `results/diagnosis.json`. Score 0.50 = predicting "nothing changes".

### A. The K1 failure was a fault of our procedure

| First hidden layer, our method | Zero and mean (pilot) | Adding the maximum |
|---|---|---|
| K1 | 0.66, one gate unit found | **1.00**, both found |
| K2 | 0.43 | 0.71 |
| Trained networks | 0.40–0.48 | **identical** |

Replacing that gate unit by zero or by its mean never drives the gate low enough to wake the other branch; its maximum does. `DESIGN.md` blamed ablating only one or two units, and that was wrong. Correcting this **changes nothing in the trained networks**, so it does not explain their negative result.

### B. The directions of K3 are found without being told

Score 1.00 on new single interventions and on new pairs, with k = 1, 4 and 8. Same in both layers of K1.

### C, D and E. Trained and untrained networks (k = 4)

| Median of 5 networks, mean of the two layers | New single interventions | New pairs |
|---|---|---|
| **Trained, right program** | **0.93** (0.90–0.97) | **0.90** (0.85–0.97) |
| Trained, wrong program | 0.68 | 0.58 |
| Untrained, right program | 0.68 | 0.57 |
| Unit search of the pilot, for reference | 0.69 | |

| Reading fixed in advance | Required | Observed | |
|---|---|---|---|
| Better than units | ≥ 0.79 | 0.93 | met |
| Specific: above the wrong program / untrained networks | ≥ 0.10 / ≥ 0.10 | 0.25 / 0.25 | met |
| Generalises: loss on new pairs | ≤ 0.10 | 0.03 | met |

**Sensitivity.** k = 8 gives 0.95. **k = 1 gives 0.787 and would miss the first condition**: in layer 1 a single direction per variable is not enough (0.61–0.80), while in layer 2 it is (0.91–0.97).

### What the averages hide

| Single interventions, median | Trained | Wrong program | Untrained |
|---|---|---|---|
| Layer 1 | 0.91 | 0.60 | 0.65 |
| Layer 2 | 0.93 | **0.76** | **0.74** (one network reaches 0.88) |

- **Layer 2 is weak evidence.** The output is linear in that layer, so it is easy to split it into two parts that add up to it. Controls score high there.
- **In layer 1 we cannot say which program the network runs.** The medians of the six forms go from 0.85 to 0.91. *Select* is the best form in three networks out of five, and only in one by more than 0.05. In layer 2, *gated* is the best form in all five, by 0.03 to 0.14.

## 3. What this does and does not show

- **Supported here:** in these five networks the variables of the program are better described by a few linear directions than by whole units, and those directions predict interventions of a kind not used to find them.
- **Not shown: decompilation.** We supplied the operations and the candidate programs. The method tests a hypothesis of ours; it does not write a program.
- **Not shown: a unique mechanism.** See layer 1 above.
- **The comparison with units is not like for like.** Directions are fitted by gradient, with more freedom (12 of 32 dimensions in layer 1, 8 of 32 in layer 2), and the unit score comes from a hill climb scored on a different set of interventions. The controls, not that comparison, carry the weight.
- **Known method.** This is the idea of DAS applied to a small task. It is not a contribution of ours.
- Five networks, one size, one task, all of them development networks. The wrong program is only one of many possible ones.

## 4. Recommendation

By the rule fixed in advance, linear directions are adopted for the next design. Before any evaluation, that design should solve two problems found here: **telling the forms apart in layer 1**, and **a stricter control in layer 2**. H001 v3 stays unformulated until the reviewer decides.

## 5. Harder rivals (added after the review of `fbd6cf0`; plan written before running)

The review found two faults in the controls above, and both are right:

1. **The wrong program was too easy to beat in layer 1.** Both of its branches were the whole output, so its condition had no effect at all.
2. **In layer 2, new pairs are not a separate test.** The output is linear there and the directions are orthogonal, so the effect of two interchanges is exactly the sum of the two single effects. Only pairs in layer 1 count as evidence of generalisation.

**New rivals.** All give exactly the right output, and their two branches differ:
- *a > 0*, *b > 0* and *a + b > 0*: another condition; each branch is the task output at the input or at its mirror image across that condition.
- *unused* (layer 1 only): the right condition and the right active branch, but another content for the branch not in use (a − b and max). In layer 2 it would be identical to the right program.

**Reading, fixed now.** Same five networks, k = 4, *select* in layer 1 and *gated* in layer 2, medians. The result stays "specific" in a layer if the right program is ≥ 0.10 above the **best** rival there, on single interventions, and in layer 1 also on new pairs.

### Result (`rivals.py`, `results/rivals.json`)

| Median of 5 networks (range) | Layer 1, single | Layer 1, new pairs | Layer 2, single |
|---|---|---|---|
| **Right program** | **0.91** (0.86–0.99) | **0.86** (0.79–0.98) | **0.93** (0.91–0.97) |
| a > 0 | 0.60 | 0.48 | 0.76 |
| b > 0 | 0.60 | 0.49 | 0.76 |
| a + b > 0 | 0.59 | 0.48 | **0.82** (0.79–0.84) |
| Unused branch replaced | **0.68** (0.65–0.70) | **0.53** (0.52–0.58) | — |
| Margin over the best rival (required 0.10) | 0.24, met | 0.34, met | **0.12, met narrowly** |

- **Layer 1: the result holds.** The ranges do not overlap. The rival that differs only in the unused branch also fails, which suggests that this layer carries information on the branch not in use. It is not proof: programs that store nothing unused reach 0.89 there (section 2).
- **Layer 2: weak.** The condition is met, but by 0.02. There is little room there to tell programs apart.
- In layer 2, *a > 0* gives the same scores as the first wrong program because, in the *gated* form, they are the same program. The first control was only faulty in layer 1.
- These rivals are chosen by us. Others could do better.

**Note added after revision 4.** Its controls show that learned directions can produce an effect the network never has (`DESIGN_R4.md`, section 7). The results above show that the program is compatible with these layers and that the rivals tried are not. They do not show that the networks work that way.
