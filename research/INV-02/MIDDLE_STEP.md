# INV-02 · Which knowledge of a middle step would help to find a program? Design

**Status:** 2026-12-23. **Stopped in the first step of development: there is no room for a hint in these functions** (section 8). Levels 1 to 4 were not written, no network was trained and the evaluation was not run. Sections 1 to 7 are the design as it was before running, except the note on SRNet. It is not the evaluation of [DESIGN](DESIGN.md), which is still not approved.

**Question.** We have tried to read the middle steps of a network, always with functions that a search finds in less than a second from the answers alone. **If somebody gave us the middle step, would the search find programs that it does not find now? And how clean would that knowledge have to be?**

If only a perfect hint helps, a network cannot give it and there is no reason to look for it inside.

## 1. What is known before starting

**The first version of this question had an easy answer.** To give the search the formula of the middle step always helps, and we can say how much.

**Deduction.** Take a program in two parts: u = e(x), and y = g(x, u). A search without help can try every e of that size, and for each one look for g. A search that is given e does this once. **So the hint saves at most a factor K, the number of different e of that size.** With few operations K is hundreds or thousands: from seconds to hours. That is where a hint can matter.

So the perfect hint is only the upper limit. **What we do not know is whether an imperfect one is enough.**

**A middle step may also be found without looking inside.** If the inputs of u do not appear anywhere else, u can be found from the answers alone (AI Feynman 2.0, [2006.10782](https://arxiv.org/abs/2006.10782), does it with slopes). This is the claim 2 of [RECOVERABLE](../INV-01.07/RECOVERABLE.md). So the functions here must **use the inputs of u again**, as in y = u·(u − b) with u = a·b + c.

## 2. Levels of help

| Level | What is given | Could a network give it? |
|---|---|---|
| **0** | Nothing | – |
| **1** | The formula of u | No. Upper limit |
| **2** | The value of u for each input, not its formula | Only if a unit or a direction holds it clean |
| **3** | A layer: u changed by an unknown one-to-one curve, mixed with other stored numbers and with an error | **This is what a layer looks like** |
| **4** | Only pairs of inputs that have the same u, and pairs that do not | What "forgetting" gives |
| **Wrong** | As level 2, with another formula of the same size | Control: what does a bad hint cost? |

**Level 0 has to be strong.** It has three ways and uses the three: all the expressions by size; "let u = e, then g", with every e; and separating variables with questions. It may ask as many questions as it wants.

## 3. Functions

Made by a program at random and not chosen by us: 3 inputs, operations + − ·, u of 2 or 3 operations, g of 2 or 3, and u used together with some of its own inputs. Those that are equal to a shorter one are removed. **Those that level 0 solves are not removed**, and their number is reported.

The answers and the hints carry an error of 0.5 % of their range, similar to that of our networks.

**A function is solved** if a program is found with a largest error of at most 5 % of the range on 100,000 new inputs, in 5 minutes on one core. It may be another formula: what matters is the program.

## 4. Development, in two steps

1. **Only formulas.** 10 functions. Adjust the sizes until level 0 fails in some and level 1 solves almost all. If there is no such size, **stop: there is no room for a hint**.
2. **Can they be learned and checked?** One ordinary network for each of the 10, trained from zero. The largest error against the true formula must be at most 5 %, certified by the verifier in 10 minutes. If fewer than 5 pass, **stop: what is hard for the search is also hard for the network or for the verifier**.

The second step comes before the evaluation because it is cheap, and without it a good result would be useless.

## 5. Evaluation

40 new functions, the same for all the levels. No networks. Everything fixed and published after development. At most 20 core-hours.

| | Condition | If not met |
|---|---|---|
| **M1** There is something to gain | Level 0 solves at most 20 of 40, and level 1 at least 32 | No conclusion: the functions do not serve |
| **M2** A level helps | It solves more than level 0 (paired sign test, one-sided, p < 0.01 divided by 3, for levels 2, 3 and 4) | That kind of hint is not worth extracting, for this search |

**What we would do**

| Result | Decision |
|---|---|
| Level 3 or 4 helps | There is a reason to look inside. New design: take that hint from trained networks |
| Only level 2 helps | It would need a layer with the step clean in one direction. We have seen it only in networks that we joined. Not to be started without a new idea |
| None helps | **Looking for middle steps is closed**, and the work goes to the search and to the verifier |

## 6. What can go wrong

- **The hint of level 3 is an invention of ours.** A real layer may be worse, so a good result here is only permission to try. A bad one says more: if a tidy layer does not help, an untidy one should not either.
- **Level 3 needs a test for each candidate e** ("is e known by this layer?"), and it is slow. It may lose by its price and not by lack of information. The number of candidates tried is reported, to tell the two apart.
- **With 5 % of margin a shorter formula may be enough,** and level 0 solves more than expected. That is right: it is what the project asks for.
- The result depends on this search. A better one could need no hints.

## 7. What it would not show

- That trained networks have the middle step, or that we can read it.
- Anything about the true mechanism. Here a middle step is a tool to find a program, and not a claim about how the network works.
- Anything new: to divide a formula in parts to make the search shorter is known, and so is to fit formulas to hidden layers (SRNet, [2204.10529](https://arxiv.org/abs/2204.10529)). SRNet was read after this design and before the code. It fits one formula to each hidden layer of very small networks and compares with LIME and MAPLE. It does not measure whether the layers help against a search from the answers alone, so it did not change the question.

## 8. Result of the first step

**The design had a gap.** With + − · every function is a polynomial. A polynomial can be fitted to the answers by least squares, with no search for a formula and no middle step. This rival was not among the three ways of level 0, and it is the first one that should have been there.

We tried it alone, before writing anything else: 90 functions at random, 10 for each case, with the errors and the margin of section 3. The cases with 6 and 10 inputs are not in the design; they were added before running. Functions equal to a shorter one were not removed. Code: [middle_step.py](middle_step.py); numbers: [middle_step_dev.json](results/middle_step_dev.json).

| Operations of u and g | 3 inputs | 6 inputs | 10 inputs |
|---|---|---|---|
| 3 and 3 | **10 of 10** | 10 of 10 | 7 of 10 |
| 5 and 5 | 9 of 10 | 8 of 10 | 8 of 10 |
| 8 and 8 | 8 of 10 | 8 of 10 | 4 of 10 |

No fit took more than 5 seconds.

**Why it holds for all the functions of the design (deduction).** With at most 3 operations, u has degree at most 4, and g(x, u) has degree at most 16. With 3 inputs that is at most 969 terms, and the fit admits 3,000. So the true function is always within its reach.

**The 18 that fail, by cause:**

- **5 are a defect of our fit** (the 3 with 3 inputs, and 2 with 6). It stopped too early: 5,000 test points said that the error was small, and 100,000 found 5.05 % to 10.1 %. With 3 inputs the true degree was 8, which is 165 terms, so it was within reach. We did not correct it and run again.
- **13 reached our limit of 3,000 terms** (2 with 6 inputs, 11 with 10). There a direct fit is too big. But the true functions have only 3 to 187 terms, and there are known methods to fit polynomials with few terms. **We did not try them**, so these cases do not show that a hint is needed.

**Decision.** The rule of section 4 applies: with 3 inputs, up to 8 and 8 operations, we found no size where a hint has room. The design is closed.

**What it does not say**

- That middle steps are useless. No hint was tried.
- Anything about functions that are not polynomials, such as those with "if".
- That the fit is a good program. It is independent of the network and can be run, but it may have hundreds of terms. **Our rule for "solved" asked only for a small error, and not for a short program.** Whether a middle step helps to find a *short* program is another question, and this test could not answer it.
- The errors are the largest found in 100,000 points, and not certified.

**What we learn.** Before asking what is inside a network, compare with the simplest direct fit for that class of functions, and not only with a search of formulas.
