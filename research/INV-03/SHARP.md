# INV-03 · One program, two ways of writing it: to read it and to prove it

**Status:** 2026-12-24. Development, with networks already used in [EXTREMES.md](EXTREMES.md). Not an evaluation. Sections 1 to 5 were written after looking at how near the new programs are (section 3) and before any proof with them.

## 1. The problem

In 23 of the 76 networks that were not proved, the true law was. Our search gave a worse program than the network deserved. The search had one rule, "the shortest program within 0.1", for three different things:

- **which terms** the program has;
- **how exact** its numbers are;
- **in which coordinates** it is written. Hidden variables have no coordinates of their own: if a and b do the job, so do a and b + 3a, or b + a², with other coefficients and exactly the same outputs.

## 2. The idea

**Use that freedom twice, and pay nothing for it.**

1. **First exact, then short.** All the terms, fitted to follow the network in whole sequences. Then a term is removed **only if the others, fitted again, follow the network as well as before**. A term that is there because of the coordinates disappears, because the fit moves to other coordinates by itself. A term that calculates something cannot disappear.
2. **Other coordinates for the proof.** The same program is written in the coordinates in which its own steps shrink most. A person reads the first form and the verifier uses the second.
3. **A box that learns from its failures.** Until now it was chosen with points of ordinary runs, and it failed in corners where no run had been. Now it is attacked before the proof, each point that breaks it is kept, and the box is chosen again.

The verifier (the bounds and the search that decides) is not touched.

**What is not ours.** That hidden variables can be changed without changing the output, and that this can make a model shorter: [Stepaniants et al., 2024](https://arxiv.org/abs/2304.04818), who call it model symmetries. To learn from counterexamples: [Abate et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a922b7121007768f78f770c404415375-Abstract-Conference.html) and many before. [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (2026) proves small recurrent networks for every length, with a finite set of inputs and a law given before. **What we have not found:** to use the freedom of the coordinates for two aims in the same network, one form to read and another to prove, with real numbers and a law that nobody gives. It was a short search, not a review. Novelty is **not established**.

## 3. Does the first part work? Looked at before building the rest

63 networks (seeds 200 to 207 and 1200 to 1207), without any proof ([numbers](results/sharp_look.json)). Typical largest distance to the network in 1,000 steps:

| Law | Program before | New program | The true law | Terms: before, new, true |
|---|---|---|---|---|
| variance 0.6 | 0.045 | **0.023** | 0.023 | 9, 9, 8 |
| running product | 0.041 | **0.030** | 0.044 | 6, 6, 6 |
| twice smoothed | 0.072 | **0.0016** | 0.0016 | 6, 6, 6 |
| damped swing | 0.036 | **0.0028** | 0.0028 | 8, **7**, 8 |

**In the 63 the new program is as near to the network as the true law**, that the method never sees. In *damped swing* it is an equal program with one term less than the one that we wrote.

What it does not solve: in *damped swing* the region does not close in any of the 16. That is what the second part is for.

## 4. Criteria

Developed with the 63 networks of above. Then, once, on **the other 56** of EXTREMES.md (seeds 208 to 214 and 1208 to 1214), without changes. They were trained, and proved or not, before; nobody has looked at them with this method.

| | |
|---|---|
| **It works** | On the 56: at least 9 more networks proved than with the old chain (15 points), exact sign test p < 0.05, 0 wrong programs accepted and no proof broken by the attack |
| **It does not** | 3 more or fewer, or one false proof |
| **Not decided** | Anything else |

Each network has one attempt of 6 minutes with 16 cores. The old chain had two.

Also, to know which part does the work: new program with the old proof, and old program with the new proof.

## 5. What it cannot solve

- Networks that leave their law by more than 0.06: 0 of 19 proved, also with the true law. No program of this language will be near them.
- That the number of variables is wrong (*modulated*), wide networks, or rounding.

## 6. Development: promising and NOT finished

**The run stopped halfway: the Modal account reached its spend limit.** 177 of 252 jobs had ended ([log](results/sharp_dev_log.txt)); there is no results file and the attack was not run on them. The 56 held networks have not been touched.

First, a pilot with 8 networks, complete ([results](results/sharp_pilot.json), [attack](results/sharp_pilot_audit.json)): **7 of 8 proved**, 4 with the old chain, and the attack broke none of the 7.

Then the 63. In the 42 that finished with both parts new:

| Law | Finished | Old chain | New |
|---|---|---|---|
| variance 0.6 | 13 of 15 | 3 | **8** |
| running product | 16 of 16 | 15 | **16** |
| twice smoothed | 12 of 16 | 4 | **11** |
| damped swing | 1 of 16 | 0 | 0 |
| **All** | **42 of 63** | **22** | **35** |

13 gains and no loss. A proof takes 17 seconds typically, 114 at most. **0 of 48 wrong programs accepted**: in 45 no box was found and in 3 the region did not close.

**These numbers can change.** What was not finished is not a random part: almost all of *damped swing* is missing, which was the worst law. And the method was built looking at these networks.

**Which part does the work?** In the 35 networks where the three versions finished:

| Old chain | Only the program new | Only the proof new | Both |
|---|---|---|---|
| 19 | 21 | 28 | **30** |

So **the box that learns from its failures gives most of it**, and the more exact program, by itself, little. Section 2 put the program first, and in this it was wrong. What the exact program does give is a better thing to read: networks trained apart give the same formula. For *running product*, in two of the pilot, exactly a′ = 0.5a + x, b′ = 0.5b + a·x, output 0.125b + 0.25a·x.

**What is still not proved** (7 networks): no box is found. Three of them leave their law by more than 0.06, as expected. The other four are *variance*, and we do not know why yet.

**Two things that these numbers do not show** (added after a review, looking again at the code and the log):

- **The second way of writing the program is not tested at all, as far as our records show** (corrected on 2026-12-24; before, this said "almost", and counted two proofs of the pilot for it). The code changes the coordinates only when the region does not close in those to read. In the pilot that never happened: in the 8 networks the program proved is, number by number, the one to read. The two of *damped swing* have regions of 8,696 cells, and the usual grid has 6,400: **what closed them was the finer grid with more room**, that was added at the same time. In the run of the 63 the log does not say which of the two it was. So the 28 of 35 of "only the proof new" come from the box, not from the coordinates. The idea of section 2 that seemed most our own has no evidence.
- **"0 of 48 wrong programs accepted" is weak evidence about the verifier.** None of them reached it: in all, the search of the box gave up before. It shows that the whole chain rejects them. The verifier has to receive them directly, with a box that is not good, as in [WHOLE.md](WHOLE.md).

And about the four of *variance*: their programs are already as near to the network as the true law (0.01 to 0.05), and the old chain did not prove the true law there either. **So a more exact program would not solve them.** What fails is E, the box, or the region.

**Left to do:** the 75 jobs of development, the 4 of *variance*, freeze, and the 56 held networks, once.
