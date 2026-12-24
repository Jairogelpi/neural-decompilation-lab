# INV-03 · Hidden variables: design of the evaluation

**Status:** 2026-12-24. **Design approved; the code of the laws and of the count ([hidden_eval.py](hidden_eval.py)) was written and uploaded before training any network.** It evaluates the method of [HIDDEN.md](HIDDEN.md) on new networks and on laws that were not used to build it.

## 1. The question

The method found the hidden variables of 8 of 8 development networks. Those laws were chosen by us and were few. **Does it work, without any change, on laws that it has never seen? And does it say no when it should?**

## 2. What is frozen

The functions `discover`, `closed`, `simple`, `prune`, `answers`, `swap` and `local` of [hidden.py](hidden.py), with all their numbers, as they are in commit `dd90dcd`. Only the list of tasks, the first numbers of the random generators and the count of results may be added. If an error is found in the code during the evaluation, it is stopped, reported, and repeated with **new** networks.

## 3. Networks

As in HIDDEN.md: 16 state values, 64 hidden units, the same training, inputs in [−1, 1], start at 0. **Five new networks for each law, 45 in all.**

**The law is in the language. A program should be found.**

| Law | Step | Output | Variables | Why it is here |
|---|---|---|---|---|
| slow variance | m ← 0.7m + 0.3x, q ← 0.7q + 0.3x² | q − m² | 2 | Other coefficients; it remembers for longer |
| two back | a ← x, b ← previous a | x · (previous b) | 2 | One hidden variable passes to another |
| gate | z ← 0.4z + 0.4x + 0.2xz | x · (previous z) | 1 | The input changes how much is remembered |
| curved | z ← x/2 − z²/2 | x · (previous z) | 1 | The law is curved in the variable itself |
| **three in a row** | a ← x, w ← x · previous a | x · (previous w) | 2 | The output is x·x₋₁·x₋₂. The state is **not** "the last two inputs": if the last one is 0, the one before does not matter |
| centred lag | m ← m/2 + x/2, c ← c/2 + x·l/2, l ← x | c − m² | 3 | The most variables that the method allows |

**The law is outside. The right answer is "no program found".**

| Law | Step | Output | Why it is outside |
|---|---|---|---|
| fold | l ← x | \|x + previous l\| | With l = 0, no polynomial of degree 2 in x is closer than 0.125 to \|x\| |
| fading maximum | z ← max(x, z/2) | 2z | The same with z = 0: the best error is 0.125 |
| four back | the last 4 inputs | x · x₋₄ | It needs 4 variables, and the method tries 3 |

The limit to accept a program is 0.1, so in the first two a perfect network cannot be followed. A network with errors of up to 0.05 could leave some room; it would count against us all the same.

Each network is also run with the memory of another one added and not used (the two *average* networks of the rehearsal, in turn).

## 4. What counts as found

**All** of these, for the network without added memory:

1. the right number of variables;
2. the true variables are computed from the ones found (degree 2) with R² ≥ 0.99;
3. the program alone differs from the network by at most 0.1 in 1,000 steps. One run of the rehearsal missed this limit (0.109). **We do not relax it.**

A network enters if its largest error is at most 0.05 in 10,000 new sequences. Those that do not are listed and left out; none is trained again. A law with fewer than 3 good networks is "not evaluated".

## 5. Criteria

| Verdict | Condition |
|---|---|
| **Works in its language** | At least 5 of the 6 laws evaluated; found in at least 80 % of the good networks; in at least 5 laws, found in most of their networks; and a program is given in at most 1 of the networks outside |
| **Refuted** | Found in most networks in fewer than 3 of the 6 laws, **or** a program given in more than 3 of the networks outside |
| **Partial** | Anything else. We say in which laws it works and in which it does not |

The networks of one law are not independent evidence about other laws. So the count by laws is the important one, and there are only six.

**Unused memory:** the number of variables must be the same with it and without it in at least 80 % of the networks. If not, the verdict cannot be better than "partial".

## 6. Reported, without deciding the verdict

- **Counting without a language.** Local directions of the answers whose size is at least 0.1 of the largest. The threshold is fixed here; in development the sizes were 0.03 or less, or 0.31 or more. If it counts right also in *fold* and *fading maximum*, it can say how much a network remembers even when we cannot write the law.
- **Is it the futures that matter?** The same search with the straight directions of the memory in place of the answers. **If it does as well, our idea adds nothing to the search**, and we will say so.
- **Causal check**, as in HIDDEN.md.
- The laws found, with their number of terms next to that of the shortest one that we know.

## 7. What we expect

Written before, so that it can be wrong. *Two back*, *gate* and *three in a row* will be found. The most doubtful are *centred lag* (three variables, and small errors add up) and *curved* (the answers do not fit in a few straight directions). The limit of 0.1 in 1,000 steps will cost some *slow variance*. In *three in a row*, the local count can fail near inputs of 0.

## 8. Order and cost

1. Write the laws, the rival and the count of section 5, with tests of the count. The method is not touched.
2. Run the method on exact machines with the nine laws. **This is part of the result:** if a law fails there, it stays in the evaluation and the method is not changed.
3. Train the 45 networks, once. Then run the method, once.

About 3 hours of one core for the training (some 4 minutes each), and less than 2 for the rest. All on Modal.

## 9. What a success would not show

- That the language can be found. It is given: degree 2, at most 3 variables.
- That it works in large networks, with several inputs, or in networks trained by others on tasks without a known law.
- How the weights compute the step. The method uses only answers.
- A proof for every length. That is the step after this one, and only if this one works.
- Novelty. It is not checked.
