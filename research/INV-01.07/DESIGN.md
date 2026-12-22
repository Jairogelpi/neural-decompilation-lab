# INV-01.07 · From interactions to a program: one known `if/else` — revision 2

**Status:** 2026-12-22. Revised after the audit of the first draft, the reading of the prior work and a local pilot. **The pilot meets a stop condition (§8): the evaluation of whole units should not start as designed.** A decision is needed (§9). `DIAGNOSIS.md` contains the follow-up with linear directions. `hypotheses/NDL-H001.md` has not changed.

## 1. Question

> Can ablations of a small trained network give us a program that also predicts what the network does under interventions we did not use to build it?

```python
def task(a, b, c):          # generates the training data; the network only sees inputs and outputs
    return a + b if c > 0 else a * b
```

**Hypothesis tested (draft of H001 v3).** *Single and pair ablations are enough to assign the units of a small network to the variables of a conditional program, and that program predicts unseen interchange interventions.*

| Level | Claim | Evidence required |
|---|---|---|
| 1. Functional | The program gives the same answers | Error on new inputs |
| 2. Interventional | The program predicts the effect of interventions | Held-out interventions (Pr1) |
| 3. Structural | The network is organised like this program and not like another | Level 2, **and** the rival programs fail (Pr3). Only relative to the rivals we list |

## 2. Prior work

The main text of six papers was read, with part of the appendices. Proofs and code were not checked.

| Work | What matters here |
|---|---|
| [DAS](https://arxiv.org/abs/2303.02536) | On a small trained ReLU network, linear directions reach 0.93–1.00 interchange accuracy in layer 1. **Groups of whole units reach only 0.60 (search) and 0.73 (best aligned)**, with chance at 0.50. DAS on untrained networks stays at 0.50 and reaches 0.64 when they are very wide |
| [Méloux et al.](https://arxiv.org/abs/2502.20914) | Exhaustive search in tiny MLPs on Boolean gates: under 2 % have exactly one valid mapping. They suggest checking also the parts that an explanation leaves out |
| [Sutter et al.](https://arxiv.org/abs/2507.08802) | With unrestricted non-linear maps, any algorithm fits any network that solves the task (under their assumptions), and over 80 % accuracy is reached on untrained ones. The class of maps must be limited |
| [MIPS](https://arxiv.org/abs/2402.05110) | Extracts Python from RNNs, 32 of 62 tasks. It assumes discrete states and fails on continuous computation, which is our case |
| [Tracr](https://arxiv.org/abs/2301.05062) | Compiled networks are "a minimum bar rather than a full validation" |
| [InterpBench](https://arxiv.org/abs/2407.14494) | Also intervenes on the units declared irrelevant, which must have no effect. We adopt this |

**No novelty is claimed.**

## 3. Networks

ReLU MLP, 3 → 32 → 32 → 1, linear output. Inputs: a, b uniform in [−1, 1]; |c| uniform in [0.2, 1] with random sign.

| Set | Mechanism | Purpose |
|---|---|---|
| **K1** hand-built | Layer 1: both branches and the condition. Layer 2: each branch already switched on or off. One role per unit | Must be recovered |
| **K2** hand-built | As K1, but two units of layer 1 serve both branches | Those units must be labelled *shared* |
| **K3** hand-built (new) | K1 plus a third layer that rotates its second layer over 32 units | Known distributed representation. Failing is an acceptable result, if reported as such |
| **T1**, 30 trained | Unknown | Main test |
| **T2**, 30 trained on `a - b if c > 0 else max(a, b)` | Unknown | Not used in development |
| **R**, 30 untrained | None | Negative control |

A trained network counts as having learned the task if its RMSE is ≤ 0.05.

## 4. Programs

**Correction: the form is decided for each layer.** The first draft treated "select" and "gated branches" as rivals. They are not: K1 has the first in layer 1 and the second in layer 2.

g = [c > 0]; f₁ and f₀ are the operations for c > 0 and c < 0, chosen from {a+b, a−b, b−a, a·b, max, min, a, b}.

| Form of a layer | What the layer carries | Rest of the computation |
|---|---|---|
| select | f₁, f₀, g | f₁ if g, else f₀ |
| gated | g·f₁, (1−g)·f₀ | sum |
| correction (two versions, base f₀ or f₁) | base, difference, g | base + difference, if it applies |
| gated correction (two versions) | base, difference already switched | sum |
| opaque | nothing | no change under any intervention |

| Label of a unit | Variable it carries |
|---|---|
| *pos*, *neg*: matters only for c > 0, only for c < 0 | the branch, or the difference |
| *gate* | g |
| *shared*: matters for both | the base |
| *none* | nothing: the program claims it is irrelevant |

**Limit:** we choose the forms and the operations. This is selecting a program, not writing one.

## 5. Method

1. **Zero ablation** of each unit, for each sign of c. Zero replaces mean ablation: a+b and a·b have mean zero, so their mean says nothing, and replacing by the mean disturbs the inactive branch. In a ReLU unit, zero is "off".
2. **Pairs:** I(i,j) = v − vᵢ − vⱼ + vᵢⱼ, with zero and with mean ablation. A *gate* unit is one whose ablation wakes up units that matter only for the other sign of c.
3. **Form:** among the forms whose variables all have units, the one that covers most of the effect. Opaque if it covers less than half.

- Units of the last hidden layer never interact, because the output is linear in them. So **pairs can only help in layer 1.**
- These are interactions around the intact network, not the Walsh coefficients of INV-01.05.

**Baselines:** the same without pairs (for Pr2); and, as a description, finding gate units by **reading activations**, which needs no ablation.

## 6. Validation (changed after the audit)

- **One battery for all programs.** The groups come from the labels, not from the program. In each layer: interchange of each of the five groups, *none* included, and of the six pairs of the other four groups, each with its own source input. That is 11 interventions, 2,000 cases each.
- **Every program must predict every case.** For a group it has no variable for, its prediction is "no change". A variable without units is also penalised, because the program predicts a change that does not happen.
- **Categories by the network, not by the program.** Changed: the output moves by more than 0.15.
- **Score:** mean of the accuracy on changed and on unchanged cases, with tolerance 0.15. "Nothing changes" scores exactly 0.5.
- **Numerical error (new):** error of the predictions divided by that of "nothing changes" (1 = no better than that).
- Discovery uses ablations only. Validation uses interchange only, on new inputs.
- A network's score is the mean of its two layers.

## 7. Predictions

95 % percentile bootstrap over networks. The thresholds are **conventional**, approved provisionally, and frozen before any evaluation.

| | Prediction | Refuted means |
|---|---|---|
| **Pr1** | Median score on T1 ≥ 0.80 | Our assignment procedure does not predict interventions well enough |
| **Pr2** | In layer 1, pairs raise the score by ≥ 0.10 over single ablations at equal cost | Pairs do not give the minimum gain required *in this experiment*. It does not show that interactions are useless in general |
| **Pr3** | In at least half of T1, one form scores ≥ 0.80 and beats every rival by > 0.05, in both layers | We did not identify a single mechanism among the candidates |
| **Pr4** | Median score on T2 ≥ 0.80 **and** at most 0.10 below T1 | We have not shown that the method generalises |

Confirmed if the whole interval meets the threshold, refuted if none of it does, otherwise inconclusive.

**Conditions before the evaluation:** in K1, every unit whose effect is above the cut-off has the right label, the forms are *select* and *gated*, and the score is ≥ 0.95; in K2, the shared units are labelled *shared*. If random groups or untrained networks reach a median ≥ 0.70, Pr1 is inconclusive.

## 8. Pilot (5 development networks, T1 only)

`pilot.py`, about 6 minutes on a laptop, 0 $. No T2 network and no evaluation seed was used. The labelling rules went through three versions while looking at the controls and at two development networks.

**Controls**

| | Layer 1 | Layer 2 | Layer 3 |
|---|---|---|---|
| K1, true labels | 1.00 | 1.00 | — |
| K1, our method | **0.66** | 1.00 | — |
| K1, gate units found by reading activations | 1.00 | 1.00 | — |
| K2, our method | 0.43; both shared units found | 1.00 | — |
| K3, our method | 0.66 | 1.00 | 0.50, "opaque" |
| K3, known directions | — | — | 1.00 |

- **K1 fails its condition.** One of the two gate units is missed: ablating it alone, or with one other unit, never wakes the other branch. **Corrected after the diagnosis:** the first version of this text blamed ablating only one or two units. The cause was the replacement value: with the maximum added to zero and the mean, both gate units are found and the score is 1.00 (`DIAGNOSIS.md`, part A).
- **K3 behaves as hoped:** the method says "opaque", while the known directions predict everything. The score and the programs work; whole units are what fails.

**Trained networks** (all with RMSE ≤ 0.006)

| Median of 5 networks | Score | Numerical error |
|---|---|---|
| Our method (pairs) | **0.46** | 1.22 |
| Single ablations | 0.46 | 1.22 |
| Reading activations | 0.44 | 1.30 |
| Random groups | 0.39 | 1.50 |
| "Nothing changes" | 0.50 | 1.00 |
| Best partition of whole units found by search, with the best form | **0.69** | — |

- **Our method does worse than predicting no change.** It is about as good on trained as on untrained networks (0.50).
- **Pairs add nothing here.** Only 3 units in 5 networks were labelled *gate*. Between 11 and 20 of the 32 units of each layer are *shared*.
- **The last row is the key one.** The search optimises interchange interventions directly, so it is not a method but a diagnosis: how far can whole units go with any labelling rule? No layer of any network reaches 0.75. The search can miss the best partition, but it finds the perfect one in K1.
- This agrees with the 0.60–0.73 of the DAS paper on another task.
- **Warning about searching:** in K3, the search reaches 0.87 with whole units, although no unit has a single role there. A high score after optimising is not proof that units are the pieces.

**Conclusion of the pilot.** Whole units do not look like the right pieces in these networks. Running 90 networks would very probably refute Pr1 and tell us little more. This is evidence from 5 networks of one size and one task, not a verdict.

## 9. Decisions for the reviewer

- **D1 (reopened). Whole units or linear directions?** Recommended: **close the whole-unit version as a negative pilot result and do not run its evaluation.** Write revision 3, where each variable is a low-dimensional linear subspace found on training interventions and tested on new ones, as DAS does.
  - It needs stricter controls: untrained networks, wrong programs with the same number of dimensions, and the known directions of K3 as a positive control.
  - The unit search (0.69) becomes the baseline to beat.
- **D2. What happens to interactions?** In revision 3 they would no longer be the centre. The question becomes *which variables are represented, and where*. H001 v3 must say so openly, or keep interactions only where they add something measurable.
- **D3. Alternative.** Train networks that favour one role per unit (for example with an L1 penalty) and keep whole units. It is simpler, but it would study networks made easy on purpose.

## 10. Files

- `nets.py`: tasks, K1–K3 and training. `method.py`: labels, forms, battery and score. `pilot.py` and `results/pilot.json`. Diagnosis: `DIAGNOSIS.md`, `directions.py`, `diagnosis.py` and `results/diagnosis.json`.
- `tests/test_inv0107.py`: K1–K3 compute the task; true labels predict every interchange only with the true form; score and rotation checks.
