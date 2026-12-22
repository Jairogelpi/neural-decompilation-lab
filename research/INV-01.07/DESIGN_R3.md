# INV-01.07 · Revision 3: which program does the network run? (draft)

**Status:** 2026-12-22. **Stopped: the known-network controls failed (§8).** The pilot on trained networks was not run and the evaluation must not start with this design. It follows `DIAGNOSIS.md`. `DESIGN.md` (revision 2) stays as the record of the negative pilot. H001 v3 is not reformulated.

## 1. Question

Learned linear directions predict interventions in five trained networks (0.93), but in layer 1 six candidate programs do almost equally well (0.85–0.91). So:

> Can we tell which candidate program a trained network runs, or only that several of them describe it equally well?

Both answers are useful. The second would mean that "the program of the network" is not well defined with this method.

## 2. What changes

### 2.1 Fewer programs: some of the six are the same one

*Select* stores (f1, f0, g). The two *correction* forms store (f0, f1 − f0, g) and (f1, f0 − f1, g). Each is a linear change of coordinates of the others. Only our requirement that blocks be orthogonal separates them, and that is a convention of ours, not a fact about the network. They become one class.

| Class | What the layer stores | Is the unused branch stored? |
|---|---|---|
| **Both** | f1, f0, g (any linear combination) | Both branches, always |
| **Gated** | g·f1, (1−g)·f0 | No |
| **Correction on f0** | f0, g·(f1−f0) | Only f0 |
| **Correction on f1** | f1, (1−g)·(f0−f1) | Only f1 |

The last column is what an experiment can test: **does the network keep the result of the branch it is not using?**

### 2.2 One common battery

Until now each program was tested on the interventions of its own directions, which are not the same for all. That is the problem the audit of revision 1 already pointed out.

- **Every program predicts every intervention.** For each class, a linear reader is fitted from the activations of the layer to its variables, on inputs without interventions. After any intervention, the reader gives the variables and the program computes the output.
- **The battery is the union** of the interchanges learned for the four classes, the same number for each, plus interchanges of random subspaces of the same size.
- **Reported separately:** the interventions where the four predictions differ by more than the tolerance (0.15). Only these can decide between programs.

**Main risk:** a flexible reader could predict well whatever the program. The controls of §3 exist to detect this.

### 2.3 Stricter rivals

One wrong program is not enough, above all in layer 2, where the output is linear and easy to split. The rivals are those of `DIAGNOSIS.md`, section 5, all with exact outputs before intervening and with branches that really differ: the condition is replaced by a > 0, b > 0 or a + b > 0, or the right condition is kept and the content of the **unused branch** is replaced (only for classes that store it). The right program is compared with **the best rival**, and each layer is read separately, never averaged.

In layer 2 the output is linear, so the effect of a pair is the exact sum of two single effects. **Pairs are only counted in layer 1.** Layer 2 is reported, but the conclusions rest on layer 1: on the development networks the margin over the best rival was 0.24 in layer 1 and only 0.12 in layer 2.

## 3. Controls that must pass before touching a trained network

| Known network | Layer | Class that must win |
|---|---|---|
| K1 | 1 | Both |
| K1 | 2 | Gated |
| K3 (rotated) | 3 | Gated |
| **K4, new**: K1 with f0 always computed and a gated correction | 2 | Correction on f0 |

In each one the right class must score ≥ 0.95 and beat the rest by > 0.05 on the common battery. **If any fails, the work stops there:** the test would be unable to answer the question. K2 is reported without a requirement.

## 4. Predictions

Networks not used so far: 30 trained on T1, 30 on T2 (`a-b if c > 0 else max(a, b)`, never used in development) and 30 untrained. k = 4 directions per variable. The score is the one of revision 2 (0.50 = predicting no change). All predictions are about layer 1; the same figures for layer 2 are reported as descriptive.

| | Prediction | Refuted means |
|---|---|---|
| **Pr1** | In layer 1, the median score of the best class on T1 is ≥ 0.80 | Directions found this way do not predict a common battery well enough |
| **Pr2** | In layer 1, that score is ≥ 0.10 above the best rival **and** above the untrained networks | The result is not specific to the program |
| **Pr3** | In at least half of the T1 networks, one class beats every other by > 0.05 in layer 1 | We cannot identify a single program there |
| **Pr4** | On T2, the median is ≥ 0.80 and at most 0.10 below T1, in layer 1 | We have not shown that it generalises |

- 95 % percentile bootstrap over networks. Confirmed if the whole interval meets the threshold, refuted if none of it does, otherwise inconclusive. With several conditions, all must be confirmed; one refuted refutes the prediction.
- The best class is chosen with half of the interventions and scored on the other half, so that choosing among four does not inflate the score.
- Pr1 and Pr2 are likely to be confirmed, given the development results; they check that these hold in new networks.
- Thresholds are conventional, as in revision 2.
- **Pr3 is the one that matters, and the one I trust least.** In the diagnosis, the best form of layer 1 won by more than 0.05 in one network of five.

## 5. Cost and stop conditions

- About 16 fits per network, 1,440 in all. At the 85 CPU-seconds per fit of the diagnosis, about **34 CPU-hours**. The common battery is extra and has not been measured.
- Proposed on Modal, with a limit of 60 CPU-hours reserved before each batch. The pilot will measure the real cost, and dollars will be confirmed before launching.
- Order: known networks → pilot on the five development networks → one audit → evaluation. Each step needs the previous one to pass, and the evaluation needs explicit approval.
- After freezing, nothing changes except for a material error, which would be documented.

## 6. What this cannot show

- **It is not decompilation yet.** The operations and the four classes are ours; the method chooses among them.
- A winning class is the best *of the four*, not the true mechanism.
- The orthogonal directions come from DAS. If something here turns out to be new, it would be the test of the unused branch, and that needs a literature check before claiming it.
- One architecture, one size and two tasks of the same kind.

## 7. Decisions for the reviewer

- **D1.** Merge *select* and the two ungated corrections into one class? Recommended: they differ only by our convention.
- **D2.** Is the linear reader acceptable as the way for every program to predict every intervention? Recommended, only if the four controls pass.
- **D3.** Use Modal for the evaluation? Recommended. Known networks and pilot stay on the laptop.

## 8. Result of the controls: all four fail

`controls.py`, about one minute on a laptop, `results/controls_r3.json`. Score of each class on the common battery:

| Network, layer | Right class | Both | The three gated classes | Required |
|---|---|---|---|---|
| K1, 1 | Both | **0.66** | 0.36 | ≥ 0.95: **fails** |
| K1, 2 | Gated | 0.74 | 1.00, 1.00, 1.00 | A winner by > 0.05: **fails, tie** |
| K3, 3 | Gated | 0.72 | 1.00, 1.00, 1.00 | **fails, tie** |
| K4, 2 | Correction on f0 | 0.76 | 1.00, 1.00, 1.00 | **fails, tie** |

By the rule of §3 the work stopped here. The first run of K4 had a coding error (the network did not compute the task); it was corrected and all four controls were repeated. It does not change any verdict.

**Three faults of the design, all mine**

1. **The three gated classes are the same test.** In each of them the output is the sum of its variables. The sum of linear regressions is the regression of the sum, so their predictions are identical (the largest difference is 10⁻¹⁴). This could have been seen on paper, before writing any code.
2. **What can be read is not what is used.** In K1 several units carry the same information, but the network uses only some of them. The linear reader mixes them. On the interchanges of the right class it scores 0.77; reading the variables with the network's own weights gives 1.00.
3. **The common battery leaves the domain of the programs.** Directions learned for a wrong class put the condition at values that are neither 0 nor 1: in 85 % of the cases for *correction on f1*. No program says what should happen there. On those interventions even the true mechanism of K1 scores 0.49.

Points 2 and 3 come from `why_k1_fails.py`, which is exploratory.

**What survives.** The diagnosis does not depend on this battery: its directions are tested on their own interchanges, and its rivals are harder now. One distinction also works here: in the second and third layers of the known networks, *both* scores at most 0.76 and the gated classes 1.00.

## 9. Proposal for the next attempt (not implemented)

Do not rank programs. Ask one question about each branch, with interventions that stay in the domain:

> While c > 0, is the result of the other branch stored in this layer?

1. Take an input with c > 0 and change only the directions of f0, using another input. **The output must not change.**
2. Then also change the condition, using an input with c < 0. **The output must become the f0 of the second input.**

If the branch is not stored, step 2 cannot work. The same is done for f1 with c < 0. The known answers are:

| | f0 stored while unused | f1 stored while unused |
|---|---|---|
| K1, layer 1 | Yes | Yes |
| K1, layer 2, and K3, layer 3 | No | No |
| K4, layer 2 | Yes | No |

These controls would be required again before any trained network. **On paper, one more check is needed first:** in the last hidden layer the output is linear, so a stored branch cannot be "switched on" there in the way of step 2. K4 may need a further layer, or the question may only make sense in layer 1.
