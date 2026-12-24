# INV-03 · A checker that covers the rounding

**Status:** 2026-12-24. **Code and document written, NOTHING RUN**, not even the tests: Modal is stopped by its spend limit. No result of this page exists yet. It is about proofs that we already have, not about finding more.

Files: [checker.py](checker.py) (375 lines, not the 300 we aimed at), [ROUNDING.md](ROUNDING.md) (its inequalities), [checker_runs.py](checker_runs.py) (what is given to it; not trusted).

**Changed while writing it, before any run:** no saved proof is in other coordinates. We had said that two were, and it was false ([SHARP.md](SHARP.md), section 6). The checker can do it, but only a small test made by hand uses it. And in the test of the bars half of the regions are a single point, where the bar has only rounding.

## 1. The problem

Every "proved for every length" of INV-03 has the same note: *rounding is a margin of 1e-9, not a proof*. The search in [whole.py](whole.py) calculates its bounds with ordinary computer numbers and adds a margin that nobody has shown to be enough. The bounds of INV-02 do have an argument ([ROUNDING.md](../INV-02/ROUNDING.md)), but INV-03 uses only its part for expressions. The part for the network is new and has none.

**This is not a detail.** In other verifiers rounding has been used to build networks with a false guarantee: [Zombori et al., 2021](https://publicatio.bibl.u-szeged.hu/21526/1/iclr21.pdf), [Jia and Rinard, 2021](https://arxiv.org/abs/2003.03021). And ROUNDING.md tells of a false certificate of our own that 1,000 controls had not shown.

There are **two** questions, and until now we mixed them:

| | Question |
|---|---|
| **A. The checker** | Are the bounds true, although a computer calculates them? |
| **B. The network** | Does the proof speak of the network **as a computer runs it**, or only of an ideal one with exact arithmetic? |

ROUNDING.md answers A and says that it does not answer B. For sequences of any length B matters more: a small error at each step could add up for ever.

## 2. The idea: the box already forgets the errors

The proof shows that after k steps the rest is back in its box **with room to spare**. So it can also absorb a small push at every step. We do not have to follow the rounding along the sequence. It is enough that one step has room for it.

**Claim 10.** F is the exact step of the network, f and g those of the program, C, E and D as in claim 9 ([README.md](README.md)). Suppose that a real run makes an error of at most η in each number of the memory, of the variables and of the outputs, at every step. Suppose that:

1. for every z in C and every allowed x, all the points at a distance of at most η from f(z, x) are in C;
2. from E(z) + d, with z in C and d in D, after k steps **each with any error of at most η**, the new rest is in D and the outputs, also with their errors, differ by at most ε;
3. from the real start, the same after 1, …, k steps.

Then the outputs **as calculated** differ by at most ε at every time.
*Proof.* That of claim 9, with the calculated numbers in place of the exact ones. By 1 the calculated z never leaves C. The rest is measured from the calculated z, so 2 and 3 give the induction. Nothing is added from one block of k steps to the next, because each one starts from "the rest is in D". ∎

With η = 0 it is claim 9. That small errors die in a system that contracts is well known. What we use is that **the condition is checked, not supposed**.

**η is not trusted either.** The checker bounds the error of one step, for sums in any order, with the standard inequality (n products cost at most γₙ times the sum of absolute values) and the largest memory that C, E and D allow. If it is over the η declared, it refuses. We start with η = 1e-12.

## 3. The checker

One file, `checker.py`, only with numpy and the standard library. **It imports nothing of ours.** It gets the network, the program, C, E, D, k, ε and η, and answers *accepted*, *refuted* or *don't know*.

| Piece | How |
|---|---|
| **Numbers with an error bar** | Each quantity is a centre and a radius. Each operation adds to the radius a bound of its own rounding, with every inequality written in the document. No change of the rounding mode of the machine |
| **The program** | Its coefficients are the decimals that a person reads. 0.6 is not a computer number, so it enters with its bar |
| **Other coordinates** | In [SHARP.md](SHARP.md) the program proved is a copy, rewritten with ordinary numbers: equal only up to about 1e-13. The checker takes **the one to read** and the change of coordinates, and makes the calculation itself. Then what is read is what is proved |
| **The inverse of the box** | Also with its bar. Today it is a calculated inverse taken as exact |
| **The region C** | Whole numbers of a grid. The neighbours share the same edge, number by number, so that there are no gaps |
| **The search** | Its own. How it cuts the regions needs no trust: it is enough that the parts cover the whole |
| **Refuted** | Only with a point in fractions, calculated without any rounding. It is the only way of saying no. All the rest is "don't know" |

**What must be trusted:** this file (we aim at less than 300 lines), the document with its inequalities, Python, numpy and the machine.

**Not chosen, and why.** *All in fractions:* the proofs have millions of regions, too slow in Python; we use it for the counterexamples and for a sample. *A proof assistant* such as Imandra, as was done for [another verifier](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ITP.2025.1): it would be the strongest, and it is a project of its own. A small checker is the step before.

## 4. What it is tried on

| Set | How many | Right answer |
|---|---|---|
| Finished proofs of the evaluation ([WHOLE_EVAL.md](WHOLE_EVAL.md)) | 19, of 16 networks | accepted |
| Finished proofs of the pilot of SHARP | 7 | accepted |
| Wrong programs with their box (31 of WHOLE_EVAL.md, 38 of [EXTREMES.md](EXTREMES.md)) | 69 | never accepted |
| **Certificates broken by us**: a cell taken from the region, a smaller box, a weight or a coefficient changed | 5 kinds × 7 | never accepted when a point in fractions shows that they are false |

The third row also mends a hole of SHARP.md: its 48 wrong programs never reached the verifier.

**Test of the bars themselves:** 2,000 regions at random. In each, 20 points calculated in fractions (one, if the region is a point) must be inside what the checker says. It is a test, not a proof.

## 5. Criteria

| Verdict | Condition |
|---|---|
| **The note of rounding goes away** | The 26 proofs accepted with η = 1e-12, 0 false certificates accepted, 0 points outside their bars |
| **There was a hole** | A finished proof is *refuted* with a point in fractions. **Then the results published in the repository are corrected**, before anything else |
| **Partial** | Some end in "don't know". We say which, and only the accepted ones lose the note |
| **The checker is wrong** | One false certificate accepted or one point outside its bar. It is repaired, said here, and all is repeated |

If fewer than the 16 networks of WHOLE_EVAL.md are accepted, its count with rounding covered is given next to the old one. The verdict "partial" does not change.

**Reported, without deciding:** the largest η that each proof accepts. If it reaches some 1e-6, the same proof would speak of a run with numbers of 32 bits, which is how networks are usually run. We have not calculated it.

## 6. What we expect

Written before, so that it can be wrong. **All accepted.** The bounds left a margin of 1e-9, and one step of these networks should lose some 1e-14. The place where we fear a surprise is not the size of the errors but the things taken as exact without saying so: the inverse of the box, the decimals of the program, and the copy in other coordinates.

## 7. Order and cost

1. The document with the inequalities, before the code. It extends ROUNDING.md.
2. `checker.py` and its tests: the bars against fractions, the broken certificates, and claim 10 in a small case made by hand.
3. The sets of section 4, once.

Steps 1 and 2 can be written without Modal; **to run even the tests needs it**, and today it is stopped by the spend limit. The 26 proofs cost about 6 hours of one core with the present search. With error bars we suppose two or three times more, and the wrong ones end soon: **some 20 hours of one core**, with 4 cores for each proof. We do not start without telling the cost.

## 8. What it would not show

- That anybody else has checked it. It would have the same author as the rest. But one file and one document can be given to another person, and today that is not possible.
- That the method finds more proofs, or works in wide networks. It changes nothing there.
- Anything about a run with an error over η at some step: other formats of numbers, or a machine that fails.
- Novelty. Proofs with error bars, and small checkers for large searches, are known things. **Also in recurrent networks and for every length:** [Barkhuizen](https://doi.org/10.5281/zenodo.23972276) (November 2026, not reviewed) has an independent checker and bounds of the rounding, for networks with a finite set of states. What we have not found is one for states and inputs that are real numbers. More in [SHARP.md](SHARP.md), section 7.
