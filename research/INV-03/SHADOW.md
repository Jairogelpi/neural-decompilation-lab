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

**The obstacle seemed to be the verifier in wide networks.** We thought that it lost precision by bounding the network and the program apart and subtracting at the end. Section 8 tests this.

## 8. Bounding the difference directly: worse, and why

[difference.py](difference.py). The state is split into what the network does if it starts exactly where the program says, and the effect of the rest. In each unit, what is bounded is how much the rest changes it. One pass bounds all the coordinates, and regions are halved by the input that causes most of the error.

**Result, same 8 networks** ([difference_dev.json](results/difference_dev.json), 500 seconds for each description, a third of the time in section 4): **2 of 8**, only the two without spare memory. 0 of 16 wrong programs. Nearest: Product B, with a bound of 1.17 where 1 is needed. In the others the best bound is from 2.7 to thousands. More time would not close that.

**So our explanation was wrong, or at least incomplete.**

**Cause** ([difference_why.py](difference_why.py), [numbers](results/difference_why.json)). We fixed the inputs of the program at 1,000 points and left only the rest as a box. The bound of the new rest has to be below 1.

| Best number of steps for each network | Box used: largest | Box 10 times smaller: largest | How far the anchor alone is, in units of the box used |
|---|---|---|---|
| Average B16 | 24 or more | 2.1 | 0.4 to 0.5 |
| Average B | 600 or more | 3.2 | 0.7 |
| **Average C** (wide) | 1,700 or more | **0.6** | 0.7 |
| Product B16 | 2.1 or more | **0.6** | 0.4 |
| Product B | 3.0 or more | **0.5** | 0.1 |
| Product C (wide) | 182 or more | 3.7 | 0.3 |

- With the box used, the bound fails even at single points. **Halving the inputs of the program could never prove it.**
- With a small rest it works in 3 of the 6, and **one of them is a wide network**.
- But the box cannot be made small: the anchor is a straight line, and it is already wrong by 10 % to 70 % of the box.

**What it teaches.** The two parts need each other: this way of bounding needs a small rest, and a small rest needs a better anchor. We have one: **the network itself, restarted from the state of the program some steps before** (section 2). In Average C, 4 steps after the restart the state differs by 0.1 % of its size, and with the straight line by 16 % (measured with a first version of that script, not kept).

**Hypothesis (tested in section 9, and it failed):** with the restarted network as anchor, the bound of the difference proves Average C.
**Against it:** each step of the restart adds an input that may have to be halved, and the number of regions can grow too much. In Product C part of the state is never forgotten, so its rest will not be small. We expect no proof there.
**Refuted if** Average C is not proved with 25 minutes for each description.

**Rounding:** this check adds a margin of 1e-9 but, unlike the verifier of INV-02, has no proof about rounding.

**Other way to go on:** freeze section 3 and evaluate it on new networks of arms A and B, with C as a declared limit.

## 9. The restarted network as anchor: negative, and the wide networks are left as a limit

[restart.py](restart.py), claim 7 of [README.md](README.md). Same 8 networks, 18 choices of j (inputs since the restart) and k (steps at once), 25 minutes in all for each; at most 70 % of what is left goes to the main question.

**Result** ([restart_dev.json](results/restart_dev.json)): **2 of 8**, only the two without spare memory. 0 of 16 wrong programs. Section 4 had 4 of 8.

**Average C is not proved, so the hypothesis is refuted under the condition written before.**

| Average C | What happens |
|---|---|
| 4 steps after the restart | The rest is 0.1 % of the size of the state, as expected |
| At most 4 steps at once, any restart | The box does not come back, even with the inputs fixed at single points (7 times too large or more) |
| 6 steps at once, restart 2 or 3 steps before | At single points it comes back (0.63 and 0.51). With all the inputs open the bound is in the millions, and time ends with about 200,000 regions open |
| 6 steps at once, restart 4 steps before | It does not come back at points (7.9) |

**Cause.** A small rest was not enough. The bound of how it changes only gets small after several steps, and each step adds an input that has to be halved. It is the risk that section 8 wrote down.

**Two notes about the run.** (1) The first round ([kept](results/restart_dev_before_fix.json)) had an error in the bound of the output: a value could be used as an upper bound when it was not. It was found by reading the code, fixed, and given a test; everything was run again. All that had been proved was proved again. (2) Three long choices had been taken out before the first round to save time. They were put back, because only the long ones come near in Average C. They change nothing.

**Decision.** The proof stays as in section 3, for arms A and B. **Wide networks with spare memory are a declared limit.** This is a limit of our methods with this time, not a proof that they cannot be verified. *Note of 2026-12-26: another wide network (16 numbers of memory, a law that forgets in one step) has been proved with other coordinates, [WIDE_NIGHT.md](../../theory/WIDE_NIGHT.md). Those of this section have not been tried again.*

## 10. After closing it, one more idea: measure the rest by the future. Mostly negative

The user asked for something of our own after section 9. The idea joins this document with [HIDDEN.md](HIDDEN.md): **do not ask how large the rest of the memory is; ask what it can still do to later answers.** In that measure what is stored and not used weighs nothing, and only the state of the program and one or two inputs have to be cut into cells.

**A fact, measured first** ([forget_look.py](forget_look.py), [numbers](results/forget_look.json), sequences, not a proof). We followed a small change of the memory in 18 networks (these 8 and the 10 of HIDDEN.md):

- **In 17 of 18 it dies:** after 20 steps it is at most 0.00016 of what it was.
- **In Product C it does not:** after 39 steps the size of the largest one is still 1. A box that comes back by forgetting cannot be proved there. This separates it from Average C, which does forget.
- Average C is wide, but it used only 16 patterns of active units in those sequences.

So in 7 of the 8 networks nothing that we measured forbids a proof.

**The method** ([futures.py](futures.py), claim 8 of [README.md](README.md)): five versions, all made looking at these 8 networks.

| Version | Proved |
|---|---|
| 1. The same loss for all faces | Product A |
| 2. Each face with its own room | Product A |
| 3. Sides that grow where room is missing | none; Average B16, Product A and Product B missed by 0.5 or less |
| 4. Smaller cells while closing, stricter limits | Product A |
| 5. As 4, with the limits of 3 | none in what finished ([log](results/futures_dev_log.txt); the run stopped before the end) |

**1 of 8 in what we saw, worse than section 3 (4 of 8).** No wrong program was accepted. Only version 2 finished all its jobs ([numbers](results/futures_dev_version_2.json)). For versions 1, 3 and 4 we saw the jobs that had finished when we looked, and there is no file; so their counts may be low. When it works it takes from 1 to 10 seconds, where other methods needed minutes, but only in the easiest network.

**Why, as far as we can see.** Each face asks for others one step earlier, divided by the room that is left. Where some units may be on or off, that room is small, so the faces ask for more than the network gives before it starts to forget. We have not tested this explanation.

**We stop here.** Five versions on the same networks is already too much adjusting. The decision of section 9 stays.
