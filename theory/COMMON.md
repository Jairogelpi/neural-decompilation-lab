# What do all neural networks have in common? (INV-03)

Asked by the owner on 2026-12-26: find what absolutely all kinds of network share, in their mathematics and their physics, and use it to extract and prove programs in a general way and not by brute force. Development, one evaluation of the certificate (**not passed**, section 7) and one of the measure (**passed**, section 9). Branch `inv-03-wide-night`.

## 1. The answer in one page

| | What they share | State |
|---|---|---|
| **How they are made** | Every network is code of three operations: weighted sums, products, and curves of one number (tanh, sigmoid, SiLU, and softmax with a division) | Fact, by looking at them. It says how to write *one* proof for all, and nothing about what the network learned |
| **What they are** | Machines with a memory: (memory, input) → memory, and an answer. Attention over a window is one too: its memory is the window | Fact |
| **What they have to remember** | The part of the past that changes later answers. Measured in 27 of 27 networks of a test written before (section 9). Its size depends on the *task* and not on the network | Known theorem: two smooth machines with the same answers, both without superfluous memory, have the same number of variables and differ only by a change of coordinates (Sussmann 1977; Hermann and Krener 1977, Theorem 4.1 and section IV) |
| **What is only theirs** | Weights, number of units, coordinates, and memory that never reaches an answer | This is what makes them look different, and what no method can recover from the answers |

The physics of it: a system with many particles is described by few numbers, because all but a few directions are forgotten before anybody can see them. A network has many units, and here one or two directions of its memory matter.

So we do not look for the program in the weights. We look for **the few numbers that matter**, write the program with them, and use the weights only to prove it.

## 2. It can be measured, and it is the same number in six kinds

`matters` in [lens.py](../research/INV-03/lens.py): how much the memories really vary, multiplied by how much each direction moves the next ten answers. It is the balancing of control theory (Moore 1981) at real memories, and does not change if the memory is written in other linear coordinates. The same was measured **on the law itself, without any network**. First three values, development networks:

| Law | The law itself | tanh | GRU | LSTM | relu | attention | state space | differential equation |
|---|---|---|---|---|---|---|---|---|
| 2 (two variables) | .692 .032 0 | .689 .032 .000 | .707 .034 .005 | .685 .038 .006 | .688 .034 .002 | .692 .032 .002 | .689 .011 .001 (learned worse: error .10) | .693 .033 .002 |
| 5 (three variables, one used) | .098 0 0 | .096 .004 .001 | .098 .001 .000 | .098 .002 .001 | .098 .000 .000 | .098 .001 .000 | .098 .001 .001 | .097 .001 .000 |
| 6 (three variables) | .349 .243 .016 | .344 .248 .020 | .350 .242 .027 | .347 .241 .032 | .345 .238 .024 | | | |
| 9 (three variables, two count) | .281 .045 0 | .279 .046 .003 | .281 .047 .003 | .277 .046 .004 | .278 .048 .009 | | | |

It fails to agree where the network did not learn the law well (law 1: LSTM .33 .14 where the law has .36 .08).

*Honest reading.* If a network learned the law, theory already says that this has to be so, up to the curvature of the change of coordinates. What the measure adds is that it holds in networks with ordinary errors (.002 to .08), that it is easy to compute, and that it says **before extracting** how many variables the program needs.

Near work: the same geometry of belief states in transformers and recurrent networks (Shai and others, [2405.15943](https://arxiv.org/abs/2405.15943); "Universality across architectures", [2507.07432](https://arxiv.org/abs/2507.07432)), and the same fixed points in different recurrent networks (Maheswaranathan and others 2019, [1907.08549](https://arxiv.org/abs/1907.08549)). Read by abstracts.

## 3. The method

1. **Choose** the d directions that matter most. d = 1 first.
2. **Fit** a program: next z = law(z, x), answer = out(z, x), both polynomials, z in [-1, 1]. It is fitted also where the network never goes, so that it is defined everywhere.
3. **Lens**, only for the proof: a polynomial that says which memory the network has b inputs after the program was at z. It is made by running the network itself. This is what lets one or two numbers stand for a memory of 4 to 8: what is not in z is in the last b inputs, or is forgotten.
4. **Prove**, for every z and all inputs in [-1, 1], and every rest e with |e| ≤ r in one fixed norm:
   network(lens + e) = lens one step later + e', with |e'| ≤ miss + stretch · r + bend/2 · r² + what is left ≤ r.
   Then the network never leaves the program, for every length (Lean, `nest_holds`, in [Nest.lean](Theory/Nest.lean)). Also proved: the real first memory enters the set, and the answer of the program is near everywhere in it.
5. **Attack**: 20,000 real sequences of 60 inputs, and three changed programs given to the same certificate. What it claims about a changed program has to be true of it too.

### Why it is not brute force

All these networks are analytic functions, and an analytic function of few variables cannot hide anything between enough points. So its values at a **finite number of points** prove a bound for **all** the inputs. Nothing is cut into pieces. The arithmetic is in [enough.py](../research/INV-03/enough.py): every quantity inside the network is its values at 5 to 14 nodes for each variable, plus a proved distance; sums, products and curves have one rule each. The rest e goes through as constant + linear + quadratic (+ cubic) + a remainder.

The certificates close with 2,000 to about 600,000 runs of the network. The nests of [UNIVERSAL.md](UNIVERSAL.md) needed up to 300,351 pieces.

There is nothing in the certificate about any kind of network: it receives the step as ordinary code. The state-space, attention and differential-equation networks ([kinds.py](../research/INV-03/kinds.py)) were written after the method, and needed one new rule, softmax.

## 4. What others did, and what is different

| Part | Who | What is missing there, as far as we read |
|---|---|---|
| The minimal memory does not depend on the machine | Sussmann 1977; Hermann and Krener 1977; Fliess 1980, 1983; Gray and Scherpen 1998 | They are the theory. Not about extraction from trained networks |
| Reduce a network to the directions that matter | Moore 1981; balanced truncation of networks ([2607.05457](https://arxiv.org/abs/2607.05457)), of Mamba-2 ([2610.36617](https://arxiv.org/abs/2610.36617)); slow manifolds of recurrent networks ([2510.13519](https://arxiv.org/abs/2510.13519)) | A smaller model, with no proved distance for every input and length |
| Polynomials with a proved distance | Brisebarre and Joldes 2010; Rajyaguru and others 2017. For networks: POLAR ([2106.13867](https://arxiv.org/abs/2106.13867)); Xie and Alanwar 2026 ([2611.23246](https://arxiv.org/abs/2611.23246)), who already treat softmax | **The arithmetic is theirs in substance.** They bound where a network can go in a bounded time. They do not extract a program, nor prove one for every length |
| Finite runs as a proof | Bernstein 1912; Ehlich and Zeller 1964 | Mathematics that we use |

*What we did not find anywhere:* the union of the four, a program of the fewest variables found without knowing the law, and proved near the trained network for every input and every length, by the same certificate for recurrent, gated, attention, state-space and differential-equation networks. Four searches, mostly by abstracts. "Not found" is not "new".

## 5. What failed on the way

| Idea | What happened |
|---|---|
| Write the whole memory as a polynomial of the last 16 inputs and prove that | The doubt was 5 to 100 times too large: thousands of tiny terms, added without their signs. 3 to 5 of 48 closed |
| Bound the whole network at once in the complex plane | It asked for up to 1,000 nodes in a variable where 14 are enough. Operation by operation it closes |
| Bound the third or fourth slope over the rest | Grows with the number of directions to that power. A remainder carried row by row does not |
| Choose the norm without looking at the curvature | Curvature up to 588. It is now part of the choice |
| Two numbers with a free fit | The program grew wildly in the corners where the network never goes. A fit that prefers smooth corners repairs most of it |

## 6. Limits

- **Not every network.** No method can decide every pair (UNIVERSAL.md, section 1). Here "not known" is an answer.
- **relu is not analytic**: this proof does not cover it. The measure of section 2 does. For relu the nests of UNIVERSAL.md remain.
- The network has to forget what is not in z. If it does not, nothing closes.
- The cost grows exponentially with the number of variables of the *program* plus the inputs in the lens, and with the cube of the memory of the network. Many variables that matter at once are out of reach.
- These networks are small (memory of 4 to 6, one number as input) and the laws are ours. **Nothing here says that a language model can be written as a program of two variables.** If many directions matter, the measure will say so, and the method will not help.
- Real attention over a window forgets after the window. Attention over all the past is not of a fixed memory and was not tried.
- Numbers of 64 bits with a small margin, not exact arithmetic, and the certificate is not itself checked in Lean.
- A program with one number and ten small terms is readable; with fifty it is a table.

## 7. Evaluation. Design, written before any of its networks exists

**Questions.** (A) Is what matters the same number in all the kinds, and that of the law? (B) Does the frozen method extract and prove programs of new networks of six smooth kinds, without changing for any of them?

**Frozen:** `lens.py`, `enough.py`, `kinds.py`, `sealed.py`, `gates.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number.

10 new random laws from `sealed.py` (seed, no odd outputs). Seven kinds: relu, tanh, GRU, LSTM (`sealed.py`), state space, attention, differential equation (`kinds.py`, 4,000 steps, the same laws). 70 networks: 70 for A, and the 60 smooth ones for B. One thread and at most 10 minutes for each. The law is never given to the extraction. A network that stops with an error or without time counts as not proved.

A. For networks that learned their law with an error of at most 0.05, and laws whose first value is at least 0.02: the network **agrees** if its first value is within 15 % of that of the law, and its second is within 10 % of the first value of the law.

B. "Verified program": the certificate closes at 0.15 at most, for all inputs in [-1, 1] and every length, from the real start.

| | Asked | Prediction |
|---|---|---|
| Sound | On real sequences no proved distance is passed, and what the certificate claims of the three changed programs is true of them too. **One failure and the method is rejected** | none |
| A, agreement | at least 80 % of those networks | 93 % |
| B, verified programs | at least 12 of 60, and at least 1 in each of the six kinds | 18 (attention 4, tanh 3, state space 3, differential equation 3, LSTM 3, GRU 2) |

Said now: in development the certificate closes about one network of four in tanh, GRU and LSTM, less than the nests with their tables do in the same networks. What this asks is if **one** certificate works in kinds it was not made for, and gives short programs.

### Result: not passed

Seed 1585834711, commit 5e85ead. The method was not touched. Networks: `results/common_eval.json`, `results/common_eval_kinds.json`; what was found: `results/common_eval_proofs.jsonl`.

| | Asked | Predicted | Found |
|---|---|---|---|
| Sound | no failure | none | **None.** 18 proofs: no real sequence out of the proved distance, and everything claimed about the 54 changed programs is true |
| A, agreement | 80 % | 93 % | **Failed by little:** 43 of 55, 78 % |
| B, verified programs | 12 of 60 | 18 | **18** (tanh 5, LSTM 4, attention 4, state space 3, GRU 2) |
| B, one in each kind | 6 of 6 | yes | **Failed:** 0 of 10 differential equations |

All the 18 use one number of memory. Distances from .0105 to .147; from 3,543 to 1,425,170 runs; from 21 to 177 seconds in one thread. The shortest is attention on law 6 (a next = 0.14 a + 0.86 x; output = -0.39 a² + 0.61 a):

`start a = -0.02; answer = -0.0002249 + 0.5242*x - 0.08595*a - 0.288*x^2 + 0.09516*a*x - 0.008045*a^2; next a = -0.8524*x + 0.1349*a`, at 0.0105 of the network for every input and every length. It is the law, with another sign and size of a.

But most are not so short: 13 of the 18 have more than 30 terms.

11 of the 60 stopped without a result (memory of the computer, or time) and count as not proved. As their measure is printed at the end, it was calculated afterwards with the same frozen function; without them A is 38 of 49, also 78 %.

*Why the differential equations fail.* The samples promise distances of .02 to .07, but the bound of the first step needs more nodes than fit in the computer: each input goes through four nested curves. In development 2 of 5 closed. The prediction of 3 was wrong.

*Why A fails.* Almost all the disagreements are in laws with squares. There the networks keep x and x² in a curved memory, and the measure of section 2 only stands straight changes of coordinates. Section 2 said "up to the curvature", and the curvature matters.

## 8. Which of the limits are walls

Asked by the owner after section 6. Only the first is a wall.

| Limit | State | Who has moved it |
|---|---|---|
| To decide every network | Theorem. Three answers, or networks trained so that a proof exists | |
| Many variables at once | Open here. In control, big systems are proved in pieces and the pieces are joined | [1507.05014](https://arxiv.org/abs/1507.05014), [1608.01590](https://arxiv.org/abs/1608.01590) (abstracts) |
| Attention over all the past; networks that do not forget | Section 10 | [2009.14794](https://arxiv.org/abs/2009.14794), [2006.16236](https://arxiv.org/abs/2006.16236), [2302.13214](https://arxiv.org/abs/2302.13214) (abstracts) |
| relu | Not tried: a smooth curve near it, and the difference added to the miss | |
| Whole language models | Nobody. Small transformers have been turned into programs without a proved distance, and proofs of accuracy exist for one-layer models | [RASP](https://proceedings.mlr.press/v306/huang26b.html), [compact proofs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/90e73f3cf1a6c84c723a2e8b7fb2b2c1-Abstract-Conference.html), [sparse circuits](https://proceedings.mlr.press/v306/gao26w.html) (abstracts and parts) |

## 9. The measure without the memory. Design, written before measuring

After the result, a measure that does not look at the memory at all was tried on the same 70 networks ([past_future.py](../research/INV-03/past_future.py)): how each of the last 8 inputs moves each of the next 8 answers; the singular values of that table, averaged over real sequences. It depends only on the answers, so two machines with the same answers give exactly the same. It is the Hankel map of system theory (Fliess; Gray and Scherpen 1998). With the same criterion as A it agrees in **53 of 55**, relu included. It was chosen after seeing those networks, so it proves nothing.

**Test.** The 48 networks of `nest_eval` (12 other laws, four kinds), never looked at with it. Same criterion as A: error at most 0.05, no odd output, first value of the law at least 0.02; the first value within 15 %, the second within 10 % of the first. **Asked:** at least 85 %. **Prediction:** 95 %.

### Result: passed

Commit eb1860b. **27 of 27** networks agree (asked 85 %, predicted 95 %); 21 of the 48 do not count by the rule: 9 learned worse than 0.05, 4 have a law without memory that matters, and 8 an odd output. Values: `results/nest_eval_past_future.jsonl`. First two values, law first, then relu, tanh, GRU, LSTM:

| Law | The law | relu | tanh | GRU | LSTM |
|---|---|---|---|---|---|
| 0 | .293 .162 | .310 .165 | .280 .153 | .284 .158 | .291 .156 |
| 4 | .618 .000 | .617 .003 | .612 .003 | .614 .003 | .610 .003 |
| 8 | .283 .032 | .283 .033 | .279 .034 | .278 .034 | .276 .034 |

*What it is worth.* That equal answers give equal values is a deduction, true of any machine. What was measured is that networks with ordinary errors, up to 0.05, are already near enough for the number of variables to be read. It does not say how to extract them, and for networks whose law nobody knows it only tells how many numbers have to be remembered. The kinds of `kinds.py` are not in this test: for them there is only the exploratory 53 of 55.

## 10. Attention over all the past is a few averages. Exploratory

Softmax attention sees the past only through averages of e^(key · query). If keys and queries are bounded, that is nearly a polynomial of the key, so the whole past, of any length, comes to the answer through a few averages of powers of the key, with and without the value. The program keeps those averages and the number of inputs. An average of small errors is small, so here nothing has to be forgotten. With |value| ≤ 1, if d bounds the distance of the polynomial and m is the smallest weight, the distance of the answer is at most 2d / (m - d), **for every length**.

One head, key and query of one number, random and not trained, 4,000 inputs ([moments.py](../research/INV-03/moments.py)): query up to 1, 6 averages: seen 1e-6, proved 3e-4. Up to 3, 9 averages: seen 2e-6, proved .013. Up to 8, 14 averages: seen 1e-5, **no bound**.

The approximation is known (Performers; Alman and Song, who also show that with large entries it cannot be fast, under a usual hypothesis). To use it as a proof of an extracted program was not found, after one search. What would refute its use: that trained networks have queries too large, or keys of many numbers, because the averages needed grow with both.
