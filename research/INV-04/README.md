# INV-04: glass networks, an architecture where the proof is cheap

## 1. The idea

INV-03 trains a free network and then looks for the program inside. That second step is what fails: its cost is exponential in how long the network remembers, and networks of real series never gave anything. Here the question is turned round: **what form must a network have so that its program, and the proof, come with it?**

**A glass network** is a cascade of small units. Each unit keeps **one** number `z` in [−1, 1] and reads **two** wires. A wire is the input, or a unit before it (its new number or its old one).

`z' = a z + (1 − |a|) b`, with `a = ρ clip(quadratic of the two wires)`, `b = clip(quadratic of the two wires)`, `ρ = .97`.

The answer is a sum of the units. So:

- it **forgets by construction**: each unit loses part of what it had at every step;
- each unit is a formula that can be written in one line: **the network is a program already**;
- an error in one unit reaches the others through its wires only, so the bound of the whole is made with **one look at each unit**;
- that bound is a formula with a derivative, so **it is trained together with the error** (`price` in [glass.py](glass.py)).

## 2. Theorems (Lean, no `sorry`, usual axioms)

| | What it says |
|---|---|
| `sound`, [Glass.lean](../../theory/Theory/Glass.lean) | Two glass networks with the same number of units, the trained one and its program. If one inequality with fractions holds in each unit, then for **every stream of every length, and every list of changes in the memory of any units at any moments**, unit `i` of one is within `E i` of unit `i` of the other, and the answers within `eps` |
| `every_glass`, [GlassAlways.lean](../../theory/Theory/GlassAlways.lean) | The check never fails for ever: for every such network of any size and every `eps > 0`, all programs with numbers near enough pass it. It is about **rounding**, not about shorter programs. The digits that are needed can grow in proportion to the number of units |
| `loses_nothing`, [GlassAll.lean](../../theory/Theory/GlassAll.lean) | Every continuous machine with a closed bounded memory and one input number at each step, whose past inputs decide its answers, has a glass network within any `ε`, for every stream, after `k` inputs. It does not say how large, nor that training finds it |

| `Qrnn.sound`, [Qrnn.lean](../../theory/Theory/Qrnn.lean) | A quasi-recurrent network of letters with two layers (sigmoid gates, `tanh` drives). If the compiled checker `qrnncheck` says yes, every logit of the copy is within `eps` for every text of every length, and after changes of the memory |
| `cascade`, `cascade_always`, [Cascade.lean](../../theory/Theory/Cascade.lean) | The same two facts for **any** cascade `z' = a z + b`, where the gate `a` and the drive `b` of each unit are any functions of the input (of any type) and of the units before it, and `abs a ≤ ρ < 1`. So the proof does not belong to glass networks: section 5 |

The mathematics is simple: an induction, and Stone-Weierstrass. The principle (what contracts forgives errors) is old in control theory.

## 3. Evaluation. Written before the networks are trained

**Tasks.** 18: 12 new laws (`sealed.law`, seed 2026122804) and 6 real series: interest, unemployment, inflation, Nile, sunspots and CO₂. The sea temperature was used to make the method, with four other laws, and does not count. All 18 count. When this is written nothing has been trained on them.

**Networks.** Three seeds each. Glass: 3 layers of 16 units, cut during the training to 3 units and 14 terms, and to 6 units and 24 terms; the small one is taken if its error on the validation part is at most 1.15 times that of the other. Rivals: a GRU with 24 numbers of memory and the ordinary ReLU network of INV-03 (16 numbers, 48 units). The same data, steps (3,000) and optimizer. In the series: 65 % to train, 15 % to validate, the last 20 % to test, one step ahead.

**Programs.** `simplify` rounds to .001 and takes terms out while the bound is within a tenth of the size (standard deviation) of the answers. Lean (`glasscheck`, compiled) says yes or no. For each network, 8 programs that are really wrong (seen to go beyond `eps`): none can be accepted.

**Criterion.** Useful if the three are true: (a) in at least 4 of the 6 series the mean error of glass is at most 1.1 times that of the better rival; (b) in at least 9 of the 12 laws it is under 5 % of the size of the answers; (c) Lean says yes in at least 43 of the 54 networks, and to no wrong program. Refuted if (a) is 2 or less, or (c) under 27, or a wrong program is accepted.

**Prediction.** (a) 5 of 6. (b) 8 of 12, so (b) would fail by little. (c) 50 of 54. Laws where glass is as good as the better rival: 3 of 12, because it has 3 to 6 units against 24 and 48.

[eval.sh](eval.sh) runs it with nothing to choose, [judge.py](judge.py) judges. sha256 of `glass.py train.py cert.py judge.py eval.sh` together: `d60a115e1a632eeaf527c605f3b3729532f8aaf3a57267a3ca6b7a3d4e0af4ce`.

## 4. Results

Run on 2026-12-28 with the files of the hash above, nothing changed. [eval_judge.txt](results/eval_judge.txt); networks and programs: `results/eval_*.json`.

| | Asked | Predicted | **Result** |
|---|---|---|---|
| (a) Series where glass is at most 1.1 times the better rival | 4 of 6 | 5 | **6 of 6** |
| (b) Laws under 5 % of the size | 9 of 12 | 8 | **7 of 12** |
| (c) Networks with a program accepted by Lean, of 54 | 43 | 50 | **41**, and 0 of 432 wrong programs accepted |
| Laws where glass is as good as the better rival | | 3 | 5 of 12 |

**By its own criterion it is not useful, and it is not refuted.** (b) and (c) fail; nothing reaches the line of refutation.

**What must be said with (a).** The rivals were weak on the series. A line fitted on the three last values (`line` in judge.py) is better than glass in 4 of the 6 (jobless .064 against .088, Nile .271 against .304, sunspots .238 against .275, CO₂ .017 against .108), and "the same as the last value" in interest and CO₂. So "as good as a GRU" here is not "good".

**Where Lean said no.** 12 of the 13 are series, and the 13th is law 4. In none of them was there a program: with numbers rounded to .001 the bound was already over a tenth of the size. *After the evaluation*, [fine.py](fine.py): all 24 networks with no program (13 chosen, 11 not) have one that Lean accepts with 4 to 6 digits after the point. In every case one gate is at its limit ρ = .97: the network remembers as long as it can, and each error is made 33 times larger. It is what `every_glass` says: always possible, with more digits when the memory is longer. It does not change (c).

**How the programs read.** [tie.py](tie.py) prints them with the weights of the wires inside the numbers. Law 1:2 of the development (answer `−x(t−1)·x(t)`): `u6 ≈ .79 x`, which keeps the last input; `u18 ≈ −1.23 u6°·x`; answer `.99 u18`. That is the law, with small terms besides. Law 1:3 (`b' = .49 b + .51 x`): three units with gates .44 to .51 and drives near `±x`, added. That is the law three times, not once.

### The smallest networks, after the evaluation

Exploratory: the 4 laws and the sea of the development, 3 seeds, the same training cut to 1 unit (6 terms) and to 2 units (10 terms). [small_st1.txt](results/small_st1.txt), [small_st2.txt](results/small_st2.txt).

- **Law 1:3** (`b' = .49 b + .51 x`, answer `−1.01 b`). With one unit, the three seeds: `z' = a z + (1 − |a|) b` with `a = .97 · .505 = .49` and `b = ±x`; answer `∓1.01 z`. **It is the law**, written as it was written, up to the sign of `z`. Test error .0002 to .0004; Lean accepts all three, and no wrong program.
- **Law 1:0** (`b' = .2 b x + .8 x²`, answer `b`; the other variable is never read). One unit: gate `.97 · .23 x ≈ .22 x`, drive `−.15 + 1.15 x²`, answer `.88 z + .11`. The law up to a change of scale. Error .012 to .017, against .009 with 3 units.
- Laws 1:1 and 1:2 need two numbers, and with one unit they fail (errors .05 and .31). With two units 1:2 gives `1.99 u5 + 1.95 u15`, two units that hold `±x` with gates of opposite sign: not yet the product of the law.
- Lean accepted 10 of 15 with one unit, 12 of 15 with two.

So: **when the law fits in the units, the smallest network that is still accurate is the law.** The trouble seen above is redundancy, and it goes when the size is the smallest one that works. *Hypothesis:* to look for that size from small to large, and to stop when the validation error stops falling, finds the law. Not tried as an evaluation.

## 5. The same in an architecture that other people made

Exploratory: the tasks of the development, no criterion written before.

The unit of a glass network is that of a [quasi-recurrent network](https://arxiv.org/abs/1611.01576) (Bradbury and others, 2016): a gate that does not look at its own memory. With inputs in a range, its gates always stay under a number less than one. So `cascade` applies to each of them, as they are. [qrnn.py](qrnn.py), [qrnn.json](results/qrnn.json): two dense layers of 24, 2,521 numbers, 4 laws and the sea, 3 seeds each. The copy has rounded numbers, and the smallest ones out.

| Weight of the bound in what is trained | Copy within a tenth of the size, for every stream | Digits after the point | Numbers that stay | Mean test error: laws 0, 1, 2, 3; sea |
|---|---:|---:|---:|---|
| 0 (trained as usual) | **7 of 15** | 6 to 11, or more | 2,518 | .035, .020, .020, .009; .099 |
| 10⁻⁵ | **15 of 15** | 4 to 10 | 2,352 | .035, .020, .020, .007; .099 |
| 10⁻⁴ | **15 of 15** | 4 or 5 | 1,666 | .032, .021, .019, .006; .098 |

- **In these tasks the bound could be trained with no loss of accuracy.** It is the bound, and not only the form, that makes the proof useful.
- One look at each number: 67 million numbers in 0.3 seconds (random weights, not a trained network).
- The copies are **not** short programs: 1,666 numbers cannot be read. For that the form of glass is needed.
- These bounds are made with floats in Python. Lean proves the theorem, and has **not** checked these numbers. For the letter model below it has: `qrnncheck`, [TEXT.md](TEXT.md).
- **At a larger scale**: a language model of letters with 410,720 numbers. Trained with its bound, a copy with 6 digits is within .026 in every logit for every text, at 5.6 % more loss. Trained as usual, no copy has a bound under 96 (*corrected the same day: with the bound of [INV-05](../INV-05/README.md), .09 with 6 digits*). Prediction and results: [TEXT.md](TEXT.md).
- *Hypothesis, not tried:* the recurrent part of selective state space models (Mamba) has this form too. What is between the layers would go into `a` and `b`, and the bound could be far too large.

## 6. What is not new

A short search on 2026-12-28; one of the services was at its limit. "Not found" is not "new".

| Ours | Already known |
|---|---|
| The unit: `z' = a z + (1 − a) b`, with a gate that does not look at `z` | [Strongly typed networks](https://arxiv.org/abs/1602.02218) (Balduzzi and Ghifary, 2016), [quasi-recurrent networks](https://arxiv.org/abs/1611.01576) (2016). Ours has one number, two wires, quadratics and a gate with a sign |
| It forgets by construction | [Recurrent equilibrium networks](https://arxiv.org/abs/2506.01226) and others, that contract as a whole and not unit by unit |
| Units that are formulas | Networks of Kolmogorov-Arnold with a state: [SS-KAN](https://arxiv.org/abs/2506.16392) |
| The bound goes from unit to unit | The idea of a cascade of stable systems, old in control theory |
| The bound is trained too | Certified training, for properties of networks without memory |
| A contraction that is trained, so that a bound holds for every length | [Thapliyal 2026](https://arxiv.org/abs/2610.02853): a penalty keeps a linear state space layer contracting, and the bound of the output for perturbed **inputs** stays finite for every length. There a sharp change is seen at the limit 1. Linear, with no gates that depend on the input; not a program against the network; no changes of the memory; no proof assistant |
| How far a copy with fewer digits can go | Quantization error bounds, for networks without memory: [QEBVerif](https://arxiv.org/abs/2212.02781) (2022), [zonotopes](https://arxiv.org/abs/2611.24648) (2026) |

Not found together: a bound for every stream and every change of the memory, that is trained, costs one look at each unit, and gives a short program that a checker proved in Lean accepts.

## 7. Limits

- It does **not** open a network that already exists, unless it is a cascade. A GRU or a transformer is not.
- One number of input, one of output. Small tasks.
- The proof says that the program is the network. It does not say that the network is right about the world.
- Exact arithmetic. What a chip rounds is not in the proof.
- In large glass networks made by chance the bound is loose: .03 to .58, and what is seen is near 0. No large one has been trained.
- A unit can be read. That does not make a cascade of 6 the same formula as the law: section 4.

## 8. Cost

`cert.py scale glasscheck`, random networks, all accepted by the program compiled from Lean: 100 units .04 s, 1,000 .10 s, 10,000 .71 s, 100,000 6.8 s.

## 9. To run it

```
export INV03=$PWD/research/INV-03
python -m pytest tests/test_inv04.py
cd theory && lake build && lake build glasscheck
bash research/INV-04/eval.sh $PWD/theory/.lake/build/bin/glasscheck out
```
