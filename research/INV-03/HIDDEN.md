# INV-03 · Finding what a network remembers and does not show

**Status:** 2026-12-24. Sections 1 to 6 were written before training any network and have not been changed. Section 7 is the rehearsal on 10 development networks. **It is not an evaluation.** The number of variables was right in all of them; one of the criteria was missed by one run of 16.

## 1. The question

So far the output of our networks was the thing they remembered. We proved more than we discovered. Here the network remembers something that **its answers never show**. Can we find how many variables it uses, which ones, and how they change, without being told?

## 2. The idea

- **To know is to distinguish.** Two pasts are the same for the network if it answers the same to every future. (Known: Myhill–Nerode, causal states, observability in control.)
- **So we do not describe the memory. We describe its answers to a fixed set of futures.** Something stored and not used gives no difference there.
- **The number of variables is the smallest number that closes:** from those numbers and the next input one can compute the next output and the same numbers one step later.
- The numbers are only fixed up to a change of coordinates. We choose the coordinates in which the law has fewest terms.

**A trap that we expect.** To count straight directions in the answers is not enough. For the variance they are 3 (the average, the average of the squares, and the average squared), but the variables are 2.

## 3. The networks

A network receives one number x in [−1, 1] at each step, always starts from the same state, and is trained to give y. 16 state values, 64 hidden units, sequences of 10 steps, training recipe of [TRAINED.md](TRAINED.md). Two networks for each task.

| Task | Law | Output y | Variables | Hidden? |
|---|---|---|---|---|
| average | m ← m/2 + x/2 | m | 1 | no |
| lag | l ← x | x · (previous l) | 1 | yes |
| pair | c ← c/2 + x·l/2, l ← x | c | 2 | l is |
| **variance** | m ← m/2 + x/2, q ← q/2 + x²/2 | q − m² | 2 | both |
| absolute | m ← m/2 + x/2 | \|m\| | 1 | the sign is |

*Absolute* is a control: its output is not in the language of section 4, so the right answer is **"no program found"**.

**Second control, stored and not used:** to each network we join another one that remembers the average, with no path to the output, and we rotate the whole state. The answer must not change.

A network enters if its largest error in 10,000 new sequences is at most 0.05. If not, it is reported and left out.

## 4. The method

1. 1,500 random pasts. From each memory, the same 20 random futures of 3 inputs. The outputs are the answers of that past.
2. For d = 1, 2, 3: look for d straight readings of the answers such that the next output and the next readings are polynomials of degree 2 of the readings and the input.
3. Change coordinates to have few terms. Remove terms. Round to two decimals.
4. **The program runs alone**, from zero, on new sequences. The answer is the smallest d whose program differs from the network by at most 0.1 in 50 steps. If none does: "no program found".

The method receives the network and the range of the inputs. It does not receive the task, the number of variables or their names. **What we do give it:** the language (degree 2, at most 3 variables), and we chose the tasks knowing it.

## 5. Criteria, fixed before training

| | Success of the rehearsal |
|---|---|
| Number of variables | Right in at least 7 of 8 networks (average, lag, pair, variance), and in 7 of 8 with the unused memory added |
| They are the right ones | The true variables are computed from the ones found (degree 2) with R² ≥ 0.99 |
| The program is enough | Alone, it differs from the network by at most 0.1 in 1,000 steps |
| It can say no | "No program found" in the 2 *absolute* networks |

**The idea is refuted in this test** if, in the two variance networks, it says 1 or 3, or finds no program.

**Causal check, reported.** We change the memory of the network for that of another past: (a) with the same variables found, the later answers should stay; (b) with only the same output, they should change if there is something hidden.

**Rivals, reported:** straight directions of the memory (99 % of its variation), straight directions of the answers, and local directions of the answers (how they move with small changes of the past).

## 6. What it would not show

- That it works outside this language, or in large networks.
- That the inside of the network is needed: the method uses only answers. The inside would be used later, for the proof.
- Novelty. Finding states from answers is known, for automata and for control. What may be ours is to join it to a proof for every length. We have not checked it.
- A proof. If this works, the next step is to use the program found as the coordinates of [SHADOW.md](SHADOW.md), with two variables.

## 7. Rehearsal: results

[hidden.py](hidden.py), [training](results/hidden_train.json), [answers of the method](results/hidden_dev.json). The 10 networks were good enough (largest error 0.032). The method was run once on them and not changed afterwards. Before, it had been checked only on exact machines, not trained.

| Criterion | Result |
|---|---|
| Number of variables | **8 of 8**, and 8 of 8 with the unused memory added. Met |
| They are the right ones | R² from 0.9996 to 1. Met |
| Alone, at most 0.1 in 1,000 steps | 15 of 16. **Not met in one:** variance, first network, with unused memory: 0.109. The largest of the others is 0.078 |
| It can say no | 2 of 2, and 2 of 2 with unused memory. Met |

**The idea is not refuted.** In the variance, one variable is not enough (difference of 0.32 or more) and two are (0.09 or less, in 50 steps).

**Causal check.** Later answers change, relative to their variation: with the memory of a past with the same variables, 0.035 or less. With a past that has only the same output, from 1.13 to 1.40 when something is hidden. In *average*, where nothing is hidden, 0.003 both ways.

**Rivals**

| Way of counting | Average | Lag | Pair | Variance | Absolute |
|---|---|---|---|---|---|
| Right number | 1 | 1 | 2 | 2 | 1 |
| Straight directions of the memory | 1 to 2 | 3 to 4 | 5 to 6 | 2 to 4 | 2 |
| Straight directions of the answers | 1 | 1 | 2 | **3** (the trap of section 2) | 6 |
| Local directions: size of the second, over the first | 0.00 | 0.00 | 0.31 or more | 0.39 or more | 0.03 or less |

- The memory of the network counts badly: it holds more than it uses.
- **Local directions count right in all, also in *absolute*, and need no language.** It is a simple, known idea. We did not fix a threshold before, so this is only an observation. It suggests to count first and look for the law afterwards.

**What went wrong or is weaker than it looks**

- **The law of the variance was not the shortest one.** With m and q there are 8 terms; the method gave 9 in the four runs. It found a mix of q and m². Every q − c·m² is a valid second variable, so the network does not decide between "average of the squares" and "variance". The number of variables and what they distinguish is found. **Their name is our choice.**
- The language contains the four laws by design. The success says that hidden variables can be found inside a language that is right, not that the language can be found.
- The method uses only answers. It does not show how the weights compute the step.
- Only two networks for each task, one size, and all of them trained well.

**Next, not done:** fix the method as it is and evaluate it on new networks and on laws that were not used here; then use the program found as the coordinates of [SHADOW.md](SHADOW.md), to prove it for every length with two variables. That proof does not exist yet.
