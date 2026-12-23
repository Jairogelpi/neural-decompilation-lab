# INV-01.07 · K5 against the published detector

**Status:** 2026-12-23. Sections 1 to 3 were written before running. Hand-built networks only.

## 1. Question

In K5 a learned intervention gives the right answer through content the network does not hold. Does the detector of [Right answer, wrong mechanism](https://arxiv.org/abs/2609.39243) (HPC) tell those successes from the genuine ones of K6?

## 2. What is run

HPC clamps the units after the intervention to what they do in natural runs with the same output, and measures how much of the output is lost. We saw no link to its code in the text, so it is **reimplemented from the main text (sections 3 to 5)**, with its four variants: S, L, PCA and Loc.

**Adaptation.** The original has a binary decision and two classes. Our output is a number, so the score is the absolute change of the output divided by the median natural output, and "natural runs with the same output" has three readings, all reported: the side of c that the intervention asks for (*side*), the same twentieth of the output range (*output*), and both (*both*).

| Comparison, k = 4, successful interventions only | Fabricated | Genuine |
|---|---|---|
| **Sanity**: a silent unit planted in K6 supplies the answer | planted | K6, a·b |
| **Main** | K5, a·b | K6, a·b |
| **Mirror** | K6, a + b | K5, a + b |

Distances in the layer of the intervention (nearest neighbour, local PCA) are reported as in the paper. Its Algorithm 1 is not run.

## 3. Reading, fixed now (AUROC, fabricated against genuine)

- **Sanity first:** HPC-L must reach 0.95 with some reading of the class. If not, our implementation is wrong and nothing else is read.
- **It separates them:** the same variant and reading reaches 0.80 in Main and in Mirror. Then this direction is dropped.
- **It does not:** no variant and reading reaches 0.70 in both.
- **Otherwise:** undetermined.

The limits are conventional. Fabricated and genuine cases come from different networks, so a high AUROC could also come from that difference.

## 4. Result: it does not separate them

`results/k5_detector.json`. AUROC, fabricated against genuine; 0.50 is chance. 992 to 1,500 successful interventions per case.

| Detector (best reading for Main) | Sanity | Main | Mirror |
|---|---|---|---|
| HPC-S | 1.00 | 0.52 | 0.50 |
| HPC-L | 1.00 | 0.51 | 0.50 |
| HPC-PCA | 1.00 | 0.51 | 0.94 |
| HPC-Loc | 1.00 | 0.53 | 1.00 |
| Distance to the nearest natural state, in the layer of the intervention | 0.99 | 0.24 | 0.85 |

- **The implementation passes the sanity check, and no variant exceeds 0.53 in Main.** By the rule of section 3: it does not separate them.
- The 0.94 and 1.00 of Mirror come from losses of about 0.0001 of the output. They have no practical size.
- The distance in the layer of the intervention points one way in Main and the other in Mirror, so it is not evidence of anything.

**Why.** After the intervention, the third layer of K5 holds only the output of the active branch. Any intervention with the right output leaves it in a state that some natural input also gives. Clamping to natural behaviour then changes nothing. This argument covers every detector that looks only at what comes after the intervention and compares it with natural runs. What is false in K5 happened before: a guess read from the units of the sum was written into those of the product.

## 5. Have we found an undocumented limit?

**Not a new phenomenon.** [Parasite features](https://arxiv.org/abs/2611.26711) (section 9) already says that the state "may land somewhere the model visits naturally, just not from these inputs".

**Nor a fault of the detector on its own terms.** Its authors define the harm as computation that does not occur in natural runs with the same output. In K5 it does occur. They also leave their "in-range" case open, but there the combination of units is still unnatural; in K5 not even that.

**What may remain:** a minimal network, with a known answer, where these detectors are blind for a reason that can be written down. The papers read here describe the problem and give no detector for it. One search looked for one and found none, which proves nothing.

The check without learning (`why_k5_hides.py`) does get K5 and K6 right, but only because their layers lose information. It cannot refute anything in the five trained networks.

**Status of K5: open, and small.** Before any more code: search the works that cite both papers, and write the argument of section 4 as a proposition with its conditions. If someone has it already, the matter ends there.

**Limits.** Reimplemented from the main text, with a class adapted to a numerical output. Hand-built networks of one size. The five trained networks were not used, because the true answer is not known there.
