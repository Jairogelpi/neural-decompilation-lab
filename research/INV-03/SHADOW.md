# INV-03 · The program as the coordinates of the memory

**Status:** 2026-12-24. Development on 8 trained networks, **not an evaluation**: the method was adjusted four times while looking at them. The proof of the method (claim 6 of [README.md](README.md)) has not been reviewed by anyone else.

**In short**
- Before: 0 of 6 trained networks with spare memory could be proved to follow their program for every length. **Now 2 of 6**, and also the 2 without spare memory. No wrong program was accepted (0 of 16).
- The two are the narrow networks with 32 state values and 32 hidden units. **The wide ones (16 and 64) are still not proved: 0 of 2.**
- What stops it now is mostly the verifier, not the description of the states.

## 1. What the failures of the project have in common

| Work | How it failed |
|---|---|
| [K5](../INV-01.07/K5_DETECTOR.md) | A false mechanism, in states that no input produces |
| [EXTRACT](../INV-01.07/EXTRACT.md) | It added things that are stored and not used, for the same reason |
| [H4](../INV-01.07/H4_CURVED.md) | What is stored hides what is used |
| [TRAINED](TRAINED.md), section 9 | The boxes of states are full of impossible states |

We described the memory of the network **by itself** (units, layers, boxes) and then asked about states that never happen. This reading was made after seeing the results: it is a guide, not evidence.

**The change.** The program is not something to compare with at the end. It is the **ruler** used to measure the memory:

> state of the network = what the program explains + a small rest

Only the rest has to be bounded.

## 2. A test before building it: throw the memory away

A network starts from a value s with the state u·s. So at any moment its whole memory can be thrown away and replaced by u·s, with s given by the program. The original and the restarted copy then read the same inputs. ([shadow_look.py](shadow_look.py), largest difference on 4,000 sequences and all the restart times.)

| | Largest change of the output | State still different after 16 steps |
|---|---|---|
| Average, 4 networks | 0.002 | 0 |
| Product, 4 networks | **0.037** | 0, except in Product C: **16 % of its size** |

- **The memory beyond s hardly matters for the output**, whenever it is thrown away.
- **Product C keeps something for ever and does not use it**: it changes the output by about 0.002. This test separates what is stored from what is used without choosing layers or units.
- These are samples. They prove nothing.

## 3. The proof

[shadow.py](shadow.py). The program is found from the answers, as in [prove.py](prove.py). Then:

1. The anchor (what the program explains) is an affine function of the state of the program and the last input, fitted on sequences.
2. A box for the rest is grown until it seems to come back after k steps. It is made **as large as possible** while the output stays inside 0.15. A small box asks the verifier for more precision than needed.
3. The verifier proves that it comes back. The way may be cut into parts of 2 or 3 steps. When the verifier cannot say yes, it gives a bound that is already proved, and that bound is the size of the next box.
4. The verifier proves the first k steps from the real start.

Searches and samples only choose the boxes. Every step of the proof is an answer of the verifier.

## 4. Results

| Version | Proved | Wrong ones accepted |
|---|---|---|
| Boxes of states, [TRAINED.md](TRAINED.md) | 2 of 8 | 0 of 16 |
| 1. Program as ruler, smallest box | 1 of 8 | 0 of 16 |
| 2. Largest box | 3 of 8 | 0 of 16 |
| 3. The way cut into parts | 3 of 8 | 0 of 16 |
| 4. The verifier makes the boxes, better search | **4 of 8** | 0 of 16 |

Only version 4 is kept in a file ([shadow_dev.json](results/shadow_dev.json)). For each network 10 descriptions were tried, with 25 minutes for each; one proof is enough.

| Network | State, hidden units | Proved for every length | |
|---|---|---|---|
| Average A | 1, 64 | **yes** | in 1 second |
| Product A | 1, 64 | **yes** | in 1 second |
| Average B | 32, 32 | **yes** (new) | 153 questions, 12 minutes |
| Product B | 32, 32 | **yes** (new) | in 3 different ways, 5 minutes |
| Average B16 | 16, 16 | no | closest: the box was proved to come back, and time ran out in the first steps |
| Product B16 | 16, 16 | no | verifier. This network was not good enough from the beginning |
| Average C | 16, 64 | no | verifier: no answer, or no time |
| Product C | 16, 64 | no | no box could be used: the rest does not come back with the parts tried |

**What is proved in those 4:** the output of the network and the program never differ by more than **0.15**, for sequences of any length with inputs in the range. In sequences of 1,000 steps the largest difference seen was 0.0104.

**About the wrong programs.** All 16 were refused by the search, before asking the verifier. So they say nothing about the verifier itself. Its own controls are in INV-02 and in step 0.

## 5. What is ours and what is not

- **Known:** an ideal path plus an error that stays in a set (tubes, in control); invariants that relate two programs, in software; [invariants for recurrent networks](https://arxiv.org/abs/2004.02462); [comparing two recurrent networks step by step](https://arxiv.org/abs/2007.10135) (first part read).
- **Not found by us:** using the program **extracted** from a trained network as the coordinates of its memory, to prove that the network follows it for every length. A few searches are not evidence that it is new. An expert has to say.

## 6. Limits

- **Development.** The four versions were made looking at these networks. The result on new ones may be worse.
- **The answer shows the state** in both tasks. This proves; it does not discover anything hidden.
- **It says less than claim 3** about the inside: the memory is the program plus a rest that stays small. How a step is computed stays unknown.
- **Rounding** when several steps are composed (about 1e-15) is not covered. It is not a complete formal proof yet.
- The network must correct its own errors. If it does not, no box exists, whatever the verifier.

## 7. What could refute it, and what comes next

**Refuted if**, with the method frozen, new networks like B are not proved in most cases.

**The obstacle is now the verifier in wide networks.** It treats the network and the program apart and subtracts the bounds at the end, so it loses what they have in common. The natural step is to bound the **difference** directly along the steps, which is what differential verification does for two networks. Here it would be between a network and its program.

**Two ways to go on. Neither was started:**
1. Freeze this and evaluate it on new networks of arms A and B, with C as a declared limit.
2. Improve the verifier for the difference first, on these same 8, and evaluate later.
