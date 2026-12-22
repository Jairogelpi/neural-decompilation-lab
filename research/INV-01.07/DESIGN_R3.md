# INV-01.07 · Revision 3: which program does the network run? (draft)

**Status:** 2026-12-22, approved for the known-network controls and, if they pass, the pilot on the five development networks. The evaluation is not approved. It follows `DIAGNOSIS.md` and replaces the evaluation planned in `DESIGN.md` (revision 2), which stays as the record of the negative pilot. H001 v3 is not reformulated.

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
