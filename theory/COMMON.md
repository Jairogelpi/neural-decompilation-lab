# What do all neural networks have in common? (INV-03)

Asked by the owner on 2026-12-26: find what absolutely all kinds of network share, in their mathematics and their physics, and use it to extract and prove programs in a general way and not by brute force. Development, one evaluation of the certificate (**not passed**, section 7), one of the measure (**passed**, section 9) one of the search (section 13: **not passed** as a whole; its part on networks that never forget, passed) and one of the programs found only by asking (section 15: 96 of 112 new networks of eleven kinds, **not passed as written**, because of the transformers: none finished in time, and with more time 2 of 8). Branch `inv-03-wide-night`.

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
| relu; networks that never forget | Proved by the search of section 12, in development. It needs no smooth curve and no forgetting | |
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

## 11. Proofs with two numbers of memory. Development

The proof of section 3 closed only with programs of one number. Here is what stopped it with two, found by measuring each part, and what was done. All of this was tried on the networks of section 7, that had already been seen, so **it is development and not a result**.

| What stopped it | What was done | What it changed |
|---|---|---|
| The program was asked to be right in a box where the network never goes | A region: each number lies between two polynomials of the numbers before it. That the program never leaves it is proved too | Two numbers can be fitted |
| Which numbers to use: two numbers of the memory are often bad ones | Numbers of the answers that the memory foretells for a few test sequences, so they do not depend on how the memory is written | In some networks better, in others worse than two directions of the memory. Both are tried |
| The fit made the *mean* miss small, and the proof pays for the *largest* | Program and lens fitted together with more weight where the miss is largest (Lawson's method), tied to the first program | The largest miss is 2 to 4 times smaller |
| One norm for the rest: a miss was counted as if it were never forgotten in some directions | **A chain of norms**: each one is at most the next one a step later. What a miss does to the answer 0, 1, 2 steps later is counted apart | About half the distance |
| The two halves of the miss need nodes in different variables, and shared one grid | Each half has its own grid, and their polynomials are subtracted | 6 variables fit where they did not |
| The answer used the program several times inside one polynomial | One use at a time, each with its proved distance | From no bound to .040, seen .030 (state space, law 0) |

**The chain, in Lean** ([Chain.lean](Theory/Chain.lean), `chain_holds`). If norm j of the next distance is at most m_j + β_j · (norm j + 1 of this one), the last one shrinks, and there are sizes S_j with m_j + β_j S_{j+1} ≤ S_j, then no norm ever passes its size, after any number of inputs. With one norm it is the old proof (`one_norm`). The idea of several norms joined by inequalities of one step is not ours: it is that of path-complete Lyapunov functions ([Ahmadi and others 2014](https://arxiv.org/abs/1111.3427), abstract read). To use it to bound the answer of an extracted program was not found, in one search.

**What failed.**

| Idea | What happened |
|---|---|
| To prove a deep network layer by layer, each layer hearing one number of the one before | What is ignored between two layers already costs .06 to .18 before the next layer adds anything |
| To take the numbers of the law itself, given by us, to see if the choice of numbers was the obstacle | Not better than the numbers found. The choice was not the main obstacle |
| To teach the program what the network does in the parts of the region where it seldom goes | In 6 of 7 networks the region did not close. To fit it more smoothly did it in the 7 |
| To make the largest miss small without tying the program | The miss was up to 10 times smaller, but the program left its region and its answer was up to 6.7 away: the numbers had lost their meaning |
| A lens of four inputs with two numbers | 7 variables: 513 GB asked for |

**Later the same day.** The rest is bounded in zones of its size and not with one number (about 9 times tighter), and the largest value is searched by cutting the box in halves when more nodes do not help. In the networks of section 7, already seen, this proved 8 more (GRU 3, tanh 1, state space 2, differential equation 1, attention 1). The search of section 12 is simpler and faster, and covers relu, so this line stops here.

**Literature.** That recurrent networks can be written exactly as polynomial or rational systems is known ([Defourneau and Petreczky 2019](https://arxiv.org/abs/1903.05609); for ODE-LSTM, [2205.11989](https://arxiv.org/abs/2205.11989); abstracts and parts). Those systems are not shorter than the network. Here they are, and they are only near it, by a proved distance.

## 12. Two answers for every network, and no "not known"

Asked by the owner: an answer that is universal, also for networks that never forget. [UNIVERSAL.md](UNIVERSAL.md) had three answers (proved, refuted, not known) and said that the border cannot be removed. **That is still true if the question is about the exact network.** It is not if the question is asked with a noise as small as wanted, and every computer already has one.

A network is here only a memory, a step and an answer. *Noise δ*: each step may leave the memory up to δ away from where it should be. A network *stands* noise δ if that never moves its answer by more than ε, after any number of inputs.

| Statement | Lean |
|---|---|
| **Exactly when.** In a closed box, a network with continuous step and answer has a finite program with a proof with room for every length if and only if it stands some noise (the distances differ by a factor of 2). It does **not** have to forget: what has to die is the error, not the memory | [Noise.lean](Theory/Noise.lean), `finite_proof_iff` |
| **Two answers.** For every such network and every δ > 0 there is a finite list of boxes for which one of these holds: a finite program with a proof for every length, or a list of inputs, not longer than the number of pairs of boxes, and a noise of at most δ, that moves the answer | [TwoAnswers.lean](Theory/TwoAnswers.lean), `two_answers`, `two_answers_everywhere` |
| **Nothing can be left out.** A right method that sees the network only through its boxes has to look at every box that can be reached, with every cell of inputs. The search looks at those, at no others, and at each one once | [Fastest.lean](Theory/Fastest.lean), `least_looks`, `each_box_once` |

No `sorry`, and only the usual three axioms.

**What it means for the question of the project.** *Can the mechanism always be extracted, independent and verified?* For a network that stands the noise of the machine where it runs: yes, always, by one procedure for every kind. For one that does not: there is a list of inputs that shows it, and what it answers there depends on the rounding and not on what it learned.

**What it does not say.**

- That the program is **short**. The finite program is a table. That a short one exists cannot be promised (counting, UNIVERSAL.md, section 1).
- That the search is **cheap**. The number of boxes grows very fast with the numbers of memory that matter. `least_looks` is about methods that see only boxes. The certificates of sections 3 and 11 use the formulas of the network, and need far fewer runs when they close.
- Anything about a memory that **grows without end**, as that of attention over all the past, or that is not in a closed box.
- That two answers exclude each other. Near the border both can be true, and any of them is a right answer.
- That the real numbers inside the search are exact. In the theorem they are; in the code there is a margin for rounding, that is not proved.

**What is not ours.** That to stand noise and to be decidable are the same for systems is known ([Asarin and Bouajjani 2001](https://doi.org/10.1109/lics.2001.932503); [Bournez, Graça and Hainry 2013](https://doi.org/10.1016/j.jcss.2013.01.025)); that noise makes a network a finite automaton, for languages, is [Maass and Orponen 1998](https://direct.mit.edu/neco/article-abstract/10/5/1071/6191/On-the-Effect-of-Analog-Noise-in-Discrete-Time). To answer "yes, or no with a little noise" is the idea of [Gao, Avigad and Clarke 2012](https://arxiv.org/abs/1204.3513). The nearest of all is [Liu 2017](https://www.math.uwaterloo.ca/~j49liu/papers/2017/liu2017robust.pdf), corollary 2: it decides between a controller and that none exists for the system with a little more noise. Highlights read, not the whole papers. *What we did not find, in three searches:* the same said of extracting a program from a trained network with real inputs, with the length of the failing list bounded, and checked by a machine. "Not found" is not "new", and the proofs are short once the question is well put.

### The search in practice. Development

[two.py](../research/INV-03/two.py). The network and a program run together, and the search covers all the places where the two can be. It finds the modes by itself (two memories are in the same mode if the same inputs make them equal), writes one number and short formulas for each mode, and proves or gives a list of inputs. Nothing in it knows what kind of network it has: it only follows its operations with intervals of values and slopes.

Boxes in all the numbers of the memory work with two and not with more. Four ideas, each one measured, made it smaller:

| Idea | What it changed |
|---|---|
| The box keeps **how far the program is from the network**, and not the number of the program. What moves both together costs nothing | 5 to 12 times faster |
| Cells only in the 2 or 3 directions where the real memories move. For all the rest, and for that distance, **each cell keeps one interval**, measured from the surface of the real memories. It ends when no interval grows | A GRU that remembers for ever: from more than 1,000,000 boxes to 7,500. One-mode networks with two numbers: from 23,651 to 938 and from 2,269 to 38 |
| How a push out of the surface counts is taken from what is needed: the push to the network and the push to the program must have the same effect one step later | Without it some intervals grow without end |
| The first inputs, and in some networks each change of mode, have **their own surface** | One GRU that remembers for ever was proved only after this. In the networks with 4 and 6 numbers it is **not** clearly better: 19 of 32 before, 18 of 34 after |

That each cell with its interval is enough is the old theorem of the invariant (`exists_invariant_iff`, [Certificates.lean](Theory/Certificates.lean)). `least_looks` is about plain boxes. Here a cell is looked at again when its interval grows, 5 to 20 times in all, and it still needs fewer runs because there are far fewer cells.

**What it proved in development** (limit .15, every input in [-1, 1], every length; no real sequence passed a proved distance and every changed program that was really wrong was refused):

| Networks | Proved |
|---|---|
| Two numbers of memory (GRU, LSTM, tanh, relu), laws that fade | 12 of 12, in .3 to 3.7 seconds, 4 to 20 terms |
| **Never forgetting**: words that change a mode for ever, two numbers of memory, tanh and relu, laws of one seed | 10 of 16: tanh 7 of 8, relu 3 of 8, in 4 to 60 seconds |
| Never forgetting, GRU with 4 numbers | 1 of 8. It had not learned its law well (error .22), and the program says what **the network** does and not what it was taught |
| Never forgetting, LSTM with 4 numbers | 0 of 8. One more, with 4 numbers and another law, was proved, but it had learned to forget |
| The networks of section 7, already seen: relu, tanh, GRU, LSTM | 18 of 34 finished: relu 7, tanh 4, GRU 4, LSTM 3 |
| The same: state space, attention, differential equation | 2, 4 and 0 when it was stopped |

One of the programs, for a tanh network that never forgets, as it was found:

```text
mode 0, word 0: answer = 0.274 a - 0.658 x;                       next a = -0.281 a + 0.672 x - 0.008 a^2;  mode 0
mode 0, word 1: answer = 0.154 a^2 + 0.328 a x + 0.187 x^2;       next a = -0.466 a - 0.504 x;              mode 1
mode 0, word 2: answer = 0.272 a - 0.657 x;                       next a = -0.277 a + 0.674 x;              mode 0
mode 1, word 0: answer = 0.151 a^2 - 0.336 a x + 0.184 x^2;       next a = 0.469 a - 0.499 x;               mode 1
mode 1, word 1: answer = 0.159 a^2 - 0.331 a x + 0.184 x^2;       next a = 0.464 a - 0.506 x;               mode 1
mode 1, word 2: answer = -0.285 a - 0.665 x;                      next a = 0.304 a + 0.670 x;               mode 0
```

**What failed.**

| Idea | What happened |
|---|---|
| To train with noise, so that the network stands more | The errors were *larger* in 7 of 8 comparable networks. Not a recipe |
| Norms for each mode and word, as in section 11 | Never closed in a network that remembers for ever |
| Surfaces of degree 3 | They bend too much out of the real memories. Degrees 1 and 2 are used |
| GRU and LSTM that never forget, with 5 and 8 numbers | 0 of 6. The failures stopped at .151, and that looked near. With a looser limit the intervals grow without end: it was **not** near |

## 13. Evaluation of the search. Design, written before any of its networks exists

**Question.** Does the frozen search extract and prove programs of new networks of seven kinds, and of new networks that never forget, without changing for any of them?

**Frozen:** `two.py`, `kinds.py`, `sealed.py`, `gates.py`, `enough.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number.

- **A.** 10 new random laws of `sealed.py`, and the seven kinds of section 7 with the same training: 70 networks, with 3 to 6 numbers of memory (LSTM counts both halves). The certificate of section 7 proved 18 of 60 there, and could not try the 10 relu.
- **B.** 8 new laws of `two.py` with two modes: tanh and relu with 2 numbers of memory (32 and 48 units), 20,000 steps. 16 networks.
- **C.** The same 8 laws, GRU with 4 numbers. 8 networks. No criterion, only a prediction.

One thread and at most 20 minutes for each network. The laws are never given to the extraction. A network without a result counts as not proved. One attempt, and nothing is trained again.

"Verified program": the search closes at .15 at most, for all inputs in [-1, 1] and every word, for every length, from the real start.

| | Asked | Prediction |
|---|---|---|
| Sound | On real sequences (short, and of 3,000 inputs) no proved distance is passed, and no changed program that is seen further than .15 is accepted. **One failure and the method is rejected** | none |
| A | at least 22 of 70, and at least one in each of six kinds | 26 (relu 7, attention 5, tanh 4, GRU 4, LSTM 4, state space 2, differential equation 0) |
| B | at least 8 of 16, with two modes in the program | 10 (tanh 7, relu 3) |
| C | nothing | 1 of 8 |

Said now: the programs have one number in each mode, and some laws of A need two. Those cannot be proved, whatever the search does.

### Result: not passed. The part of the networks that never forget, passed

Seed 1361277527, commit 5123725. The method was not touched. Networks: `results/search_eval.json`, `results/search_eval_kinds.json`, `results/search_eval_modes.json`; what was found: `results/search_eval_proofs.json`.

| | Asked | Predicted | Found |
|---|---|---|---|
| Sound | no failure | none | **None.** 21 proofs. No real sequence, also of 3,000 inputs, out of the proved distance, and the 51 changed programs were refused (all of them really wrong) |
| A, seven kinds | 22 of 70 | 26 | **Failed: 12** (GRU 4, relu 3, state space 3, attention 2, tanh 0, LSTM 0, differential equation 0) |
| A, one in each of six kinds | 6 | yes | **Failed: 4** |
| B, never forgetting | 8 of 16 | 10 | **9, passed** (tanh 7 of 8, relu 2 of 8), all with their two modes |
| C, GRU that never forgets | nothing | 1 of 8 | 0. Seven of the eight had not learned their law (error over .3) |

What was proved is short: in A, 2 to 13 terms; in B, 26 to 44 for two modes and three words. From 2 to 241 seconds in one thread.

*Why A fails.* Looked at afterwards, so it explains and proves nothing:

- In 27 of the 58 failures no program of **one** number was near the network (more than .12 away on real sequences). 6 of these 10 random laws need two or three numbers. We had said it, and predicted too much all the same.
- In the other 31 a near program was found, 16 of them within .06, and the proof did not close: 6 tanh and 6 LSTM, with 6 numbers, are here. The network does shrink the rest, but not each of its coordinates: the intervals grow in coordinates that are turned.

*What cannot be said:* that this is worse or better than the certificate of section 7, that proved 18 of 60. The laws are others.

## 14. After the evaluation: what was tried, and why no method can always be cheap

### A second look at the networks that failed. Development, negative

42 of the 58 networks of part A that had failed were looked at again, with three changes: programs with **two** numbers in each mode; coordinates of the rest turned until each step makes them shrink; and cells that go on being halved while it helps, and not only down to .0025.

**Extraction got better, proof did not.** With one number, 30 of the 42 had a program near on real sequences (less than .12 away). With one or two, 39: nine more, seven of them from two random laws, at .03 to .07. And **0 of 42 were proved**, with 23 minutes or less for each in one thread.

The steps do shrink in the new coordinates (in one LSTM the largest row goes from .96 to .68, in one tanh from 1.36 to .72), and the interval of each cell still grows, also with cells 16 times smaller. So neither the coordinates nor the size of the cells were what was missing in these networks. *Hypothesis:* they remember more numbers than the two or three that the search can cut, and what is not cut has to fit in one interval. The estimate that said "this one should close" (.06 to .15 in seven networks) was wrong: it uses the slopes at the real memories and not those in the whole interval.

What each network gave: `research/INV-03/results/second_look.json`. The code is not in this branch. It is kept in the local branch `inv-03-two-numbers`, with no tests run on it.

### The wall

| Statement | State |
|---|---|
| **No table is always small.** The network that keeps its last n inputs, numbers from 0 to 1, and answers with the oldest, is continuous, lives in a closed box, forgets, and stands noise: an error of δ in each step moves its answer nδ at most. Every finite machine that is less than 1/2 from it, whoever finds it and however, has at least 2^n states | Lean, [Wall.lean](Theory/Wall.lean), `stands`, `table_is_big` |
| So the finite program of section 12, that always exists there, cannot always be small, and a proof that is a list of boxes cannot either | Deduction: such a proof gives a finite machine |
| Also with formulas: to decide what a ReLU network with one layer can reach is NP-complete ([Sälzer and Lange 2021](https://arxiv.org/abs/2108.13179), abstract read). A network may have that as its answer. So a method that is always right, always decides and is always fast would give P = NP | Deduction from a known theorem, not in Lean |

The argument of the first row is that of Myhill and Nerode, and is not ours.

**The wall is not for programs with numbers.** "Keep the last n inputs, answer with the oldest" is one line. That is why a program with few numbers, and not a table, is what has to be looked for, and why the price is set by how many numbers have to be remembered at once and not by the size of the network.

### So, the question of the project

*Can the mechanisms learned by a network be extracted automatically into programs that are independent, readable and verified?*

| | Answer | Rests on |
|---|---|---|
| Is there **one procedure for every kind** of network, with its memory in a closed box, that always ends with a program and a proof for every length, or with inputs that show that it does not stand a little noise? | **Yes**, given the time | That the finite list of boxes exists and decides: Lean, section 12. That it can be computed: deduction, because the slopes of a network can be bounded from its formulas |
| Independent and verified? | Yes, when it gives a program | Lean, section 12 |
| Always **readable**? | **No.** It may be a table, and some networks have no small one | Lean, this section; counting, UNIVERSAL.md |
| Always **cheap**? | **No** | This section |
| With short formulas, in minutes, today | In part: 21 of the 94 new networks of section 13, among them 9 of the 16 that never forget. No false proof | Section 13, that was not passed as a whole |
| For **almost every** stream, with a stated doubt, at a price that does not depend on the network | **Yes, for every kind**: the bound always comes out. If it is small depends on whether a short program exists near that network: it was within .15 in 96 of 112 | Lean, `worst_seen`; section 15 |
| Language models | Not known | Nothing here covers them |

## 15. Any network at all, only by asking it

The wall of section 14 is for one question: right for **every** stream of inputs, proved by cells. Here the question changes, and with it the price. Nothing in this section looks inside the network. It is a function that gives answers to streams of inputs.

| Step | What replaces what |
|---|---|
| **The memory is the answers to the future.** Two pasts that give the same answers to all the futures are the same memory, by definition. So the answers to 14 fixed short futures stand for the memory. It exists in every network, also when its real memory grows with the past, as in attention over all of it | The numbers inside the network, that each kind has in its own way |
| **The fewest numbers** from which all those answers follow by smooth formulas, in each mode. Modes: two pasts are in the same one if a long future makes them the same | Directions of the memory |
| Short formulas for the next numbers and the answer, fitted to the run of the program alone, and then without the terms that say least. The numbers of the program are kept in [-1.5, 1.5] | |
| **New streams say how near it is.** After n streams, never used before, the largest distance seen is a bound for all the streams but a part p, and that is false with probability (1 - p)^n. It does not depend on the kind of network, nor on its size, nor on its memory | A set of cells that holds every stream |

Lean, [Sampled.lean](Theory/Sampled.lean), no `sorry`, usual axioms:

| Theorem | Says |
|---|---|
| `worst_seen` | The row above. The bound does not have to be chosen before seeing the sample |
| `every_stream` | **From some streams to every stream.** If the distances of neighbours differ by η at most, and each stream has at least a part q of neighbours, then no stream at all is further than the largest seen plus η, and that is false with probability (1 - q)^n. A stream that fails does not come alone |
| `box_of_neighbours` | With independent inputs, q is a product with one factor for each input, and the inputs that are forgotten give the factor 1. So the price follows what is remembered, not the length and not the size of the network |

**What is claimed for each network, and what is not.** With p = 1/10,000 and a doubt of 1/1,000,000,000 (207,223 streams): *less than one stream in 10,000, of 200 inputs drawn by the law of `streams` in [ask.py](../research/INV-03/ask.py), takes the program further from the network than the number given, at any of its 200 inputs.*
- It is **weaker** than sections 11 to 13: almost every stream, and not every one. A network with a rare trick, asked for once in a million streams, keeps it hidden.
- It is about those streams. Another law of inputs needs another sample.
- `every_stream` needs η, and η is not proved for any trained network here. So for now it is only a theorem.
- It says that the program answers as the network does, also when any inputs are changed. It does not say that the inside of the network does the same steps.

**Not ours:** memory as the answers to the futures (Nerode; predictive states; the Hankel matrix, used to extract weighted automata from recurrent networks by [Ayache, Eyraud and Goudian 2018](https://arxiv.org/abs/1810.05741)); and extraction from a closed box with this kind of guarantee, for finite automata (Mayr and Yovine; [2611.10147](https://arxiv.org/abs/2611.10147)) and for automata with registers over real data ([Hong and others 2025](https://arxiv.org/abs/2511.19100)), the nearest. That the largest of a sample bounds the rest is Wilks 1941. *What we did not find, in four searches by abstracts and highlights:* short formulas with real numbers as the program, a bound for the largest distance along the stream, and one procedure tried on this many kinds. "Not found" is not "new".

### Development

On the 94 networks of section 13, already seen, and 12 new ones of four larger kinds: a transformer with two layers and attention over **all** the past, GRU and LSTM of two layers of 64, and convolutions. 89 were finished when it was stopped to make room for the evaluation (`results/ask_dev.json`): **79 had a program within .15** (64 of the 65 with one mode, one differential equation at .30; and with two modes tanh 8 of 8, relu 7 of 8, GRU 0 of 8), and the second sample never denied the bound of the first. One of the three transformers was not finished: its best program was at .146. The GRU of 4 numbers that should never forget had learned badly (errors of .3 to 10): no short program is near them, and that is what the procedure says.

*Changed on the way:* without clear modes it now goes on with numbers alone, and does not give up; the numbers of the program are bounded, because some programs ran away after more inputs than they were fitted to.

### Evaluation. Design, written before any of its networks exists

**Question.** Does the frozen procedure give a short program within .15, for all the streams but one in 10,000, in new networks of eleven kinds, and in new networks that never forget?

**Frozen:** `ask.py`, `two.py`, `kinds.py`, `sealed.py`, `gates.py`, `enough.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number.

- **A.** 8 new random laws for each of eleven kinds: relu, tanh, GRU, LSTM, state space, attention over three inputs, differential equation (small, as in section 13), and transformer, large GRU, large LSTM, convolution (`ask.py`, 10,000 to 50,000 weights, 6,000 steps). 88 networks.
- **B.** 6 new laws with two modes and words that change them for ever: tanh and relu (as in section 13), large GRU and large LSTM. 24 networks.

One thread and at most 40 minutes for each network. The laws are never given to the extraction. A network counts if its bound is at most .15 **and** to answer always the same is further than .15 in the middle stream. One attempt, and nothing is trained again.

| | Asked | Prediction |
|---|---|---|
| Sound | In a second sample of the same size, less than one stream in 10,000 passes the bound of the first, in every network. For the changed programs too, with their own bound (one in 1,000). **One failure and the method is rejected** | none |
| A | at least 62 of 88, and at least 4 of 8 in each of the eleven kinds | 78 |
| A, short | half of the programs with 30 terms or less | half with 10 or less |
| B | at least 12 of 24 | 16 (tanh 6, relu 5, large LSTM 3, large GRU 2) |
| Streams five times longer | nothing | the bound is passed in less than 1 % of them in A |

### Result: 96 of 112, and not passed as it was written, because of the transformers

Seed 2096043481, commit 7cef15d. The method was not touched. What was found, with every program: `results/ask_eval_found.json`. Small networks: `results/ask_eval.json`, `ask_eval_kinds.json`, `ask_eval_modes.json`. The large ones are not kept (31 MB): the seed makes them again.

| | Asked | Predicted | Found |
|---|---|---|---|
| Sound | no failure | none | **None.** The largest part of the second sample beyond the bound of the first was .5 in 10,000. For the changed programs, .75 in 1,000 |
| A, eleven kinds | 62 of 88 | 78 | **80.** 8 of 8 in **ten kinds**: relu, tanh, GRU, LSTM, state space, attention over a window, differential equation, large GRU, large LSTM, convolution |
| A, at least 4 of 8 in each kind | yes | yes | **Failed: transformer 0 of 8.** None finished in the 40 minutes that we had set. Two had a program at .006 and .03 and no time left to test it. The other six had learned their law badly (errors of .18 to .71 on streams longer than those of their training), and their best programs were at .14 to .32 |
| A, short | half with 30 terms or less | half with 10 or less | Half with **6 or less**; 75 of the 80 finished with 30 or less |
| B, never forgetting | 12 of 24 | 16 | **16, passed**: tanh 5 of 6, large LSTM 5, relu 3, large GRU 3 |
| Streams five times longer | nothing | under 1 % in A | None in A. In B at most .2 % |

To find a program took 3 minutes in the middle network, in one thread, and to test it 5 more. The evaluation of section 13 proved 12 of 70 in the same seven small kinds, tanh, LSTM and differential equation none, **but for every stream**: this one says less about each network, so the two numbers do not measure the same thing.

**Different networks, the same program.** The three large kinds learned the same 8 laws, each one alone. What came out for the first law (the scale of a is free, and is the only thing that the procedure chooses):

| | answer | next a | bound |
|---|---|---|---|
| The law, never given, with its terms joined | .709 a x - .276 x² - .015 a² | -.19 a + .81 x | |
| Convolution, 10,497 weights | -.755 a x - .285 x² | -.189 a - .763 x | .021 |
| Large GRU, 37,889 weights | -.755 a x - .285 x² | -.190 a - .765 x | .019 |
| Large LSTM, 50,497 weights | -.758 a x - .284 x² | -.189 a - .762 x | .021 |

In 7 of the 8 laws the three programs give nearly the same formula for the answer. In the other one, with three variables, each network gives another long table of 72 to 140 terms: near, and not readable.

**The transformers again, with no limit of time.** Development, after the evaluation, and it does not change its result (`results/ask_late.json`): **2 of 8** within .15, so that row would have failed with any time. The two that had learned well are at .007 and .038, with 3 and 6 terms. The other six are at .15 to .37. The limit of 40 minutes was also our mistake: in development they had needed 48, it was in our results, and we did not look.

### From almost every stream to every stream. Exploratory, after the evaluation

[every.py](../research/INV-03/every.py), 40 of the small networks of the evaluation, `results/ask_every.json`. *Attack:* it changes the worst streams of a sample a few inputs at a time, 1,500 rounds with 512 streams, to take the program further. *Margin:* the η of `every_stream`, with the sensitivities **seen** and not proved.

| | Forgetting, 28 | Never forgetting, 12 |
|---|---|---|
| How far the attack went, against the bound of the sample | at most 1.08 times, half of them 1.005 or less | up to 3.2 times, half of them 1.1 |
| Still within .15 after the attack | 28 of 28 | 6 of the 8 that were |
| The attack passed bound + margin | never | never |
| Bound + margin within .15 | 9 | 0 |

So in the networks that forget, "almost every" was in practice "every", as `every_stream` says that it has to be. In 9 of them the claim is for every stream **if** the sensitivities are not larger than the largest seen. For networks that never forget, a rare stream can be worse, and the bound must be read as what it is.

### Limits, and a hypothesis that was wrong

- **Networks trained with real measures** (sunspots, inflation, the Nile. *Corrected on 2026-12-27: we had written "the sea", and the third series was inflation*; `results/series_eval.json`, `results/ask_series.json`): only 1 of 12 has a program within .15. We thought that it was because the streams were not like their data. With streams made of pieces of their own series (`results/ask_natural.json`) most are nearer, and still only 1 of 12 is within .15. *Hypothesis:* they saw few data and learned a wild function, and no short formula of three numbers is near it. The procedure says so and gives the distance.
- Programs of three numbers can be long tables. Near is not readable.
- Transformers are the weak kind: 2 of 8. **Nothing here says that a language model has a short program.**
- One number as input, and up to three words.
- It says what the network answers, also under any change of its inputs. It does not say how the inside does it.

## 16. Every stream, at the price of what is remembered

Section 15 proves almost every stream. Here is what was missing: a proof for **every** stream of **any** length, for a program that nobody gave, and at a price that does not grow with the length nor with the number of weights. [cover.py](../research/INV-03/cover.py), [loop.py](../research/INV-03/loop.py), [Cover.lean](Theory/Cover.lean).

**The idea.** The lists of inputs grow without end, but the states where they end do not: most lists end near a state already seen. So what is counted is states. The network and the printed program are one machine, with one state.

1. Take the start, with a small ball around it. Give it one more input, in pieces. For each piece, prove that the whole ball lands inside a ball that is already there. If there is none, make one where it landed.
2. In each ball, prove that the two answers are within the limit.
3. When no ball is left to look at, **every stream of every length is proved**. If a ball fails, go back through the balls it came from: that is a list of inputs, and it is given to the real network. If it really fails, the program is wrong, and the list goes back to the fit.

| What makes it cheap | Why |
|---|---|
| **A ruler that changes with the state.** Distances near s are measured with |P(s) d|, and P(s) is learned so that few balls are needed | A machine that forgets may stretch a distance now and shrink it two inputs later. With one ruler for all states that is seen only in many steps at once, and the pieces of the input multiply. With a ruler for each state it is seen in one step |
| **The first two orders are kept exact**, and the rest with its sign | What cancels between the network and the program does cancel. The rest falls with the cube of the radius |
| **Pieces of the input are cut without running the network again** | The two orders that are known say where each part goes |
| **The radius that leaves most room** is measured before | The number of balls is a power of that room |

Development, the same networks and programs of section 15:

| Network | One ruler for all states | A ruler for each state |
|---|---|---|
| LSTM, law 6 | 819,483 balls in 1,200 s, 761,754 left | **proved: 3,104 balls, 22 s** |
| tanh, law 3 | proved: 73,136 balls, 468 s | **3,768 balls, 21 s** |
| Differential equation, law 7 | 142,041 balls in 600 s, not finished | **382 balls, 2 s** |
| GRU, law 6 | 722,075 balls in 1,200 s, 687,834 left | 212,011 balls in 900 s, 139,498 left |

(The two columns differ also in how the rest is kept, and that is most of the difference for the differential equation.)

**It found a mistake of ours.** The program of tanh, law 0, had passed the test of section 15 with .050, and the search came to a list of three inputs where the real distance is .233. The reason was not a rare stream: we tested the program with all its figures and **printed it with three**, and this one, of 56 terms, does not stand that. Of the 85 programs of the small networks it is the only one that goes out of the limit as printed (60,000 streams each; the largest change of the others is .008). The programs of the larger networks of section 15 were not looked at again. Now a program is rounded first, to four figures, and what is tested and proved is what is printed.

Lean, no `sorry`, usual axioms:

| Theorem | Says |
|---|---|
| `every_stream`, `every_stream_with_rulers` | The three steps above are a proof for every stream of any length, with a radius and a ruler for each ball |
| `at_least` | **Nobody can do it with fewer balls** of radius t than reached states that are more than 2t from each other |
| `at_most` | Centres more than q from each other are at most as many as the balls of radius q/2 that cover the place where they are |

So the price is the size of the set of states *as seen by the ruler*. It is not the number of lists nor the number of weights. It is still a power of how many independent things are remembered: the wall of section 14 does not go away, and `at_least` says that it cannot for balls.

**Not ours.** Measuring distances with a ruler that changes with the state is contraction analysis (Lohmiller and Slotine 1998); learning it with a network and proving it is done for control ([2504.17102](https://arxiv.org/abs/2504.17102), [2611.21247](https://arxiv.org/abs/2611.21247)). A finite cover of the states of a machine that forgets is a symbolic abstraction (Girard, Pola and Tabuada). Sets that end by holding themselves, for networks in a loop and without end of time: [Bacci, Giacobbe and Parker 2021](https://doi.org/10.24963/ijcai.2021/297). *What we did not find, in a few searches by abstracts:* all this for a trained network **together with a program extracted from it**, with the ruler chosen to need fewest balls, and with the failure going back to the program. "Not found" is not "new".

**What is not proved.** The arithmetic is of 64 bits with a margin of one part in 10⁹ that Lean does not check. Inputs in [-1, 1], one number for each step.

## 17. How it computes inside

The program comes only from answers. [swap.py](../research/INV-03/swap.py) opens the memory and asks if the number of the program is there and if the network uses it. Two pasts, p and q. In the memory after p, **only** as many directions as numbers has the program are changed, to what they say after q. If the program is how it computes, the network answers from there what the *program* says from q. And if everything else is changed and those directions are not, it goes on as from p.

Development, 72 networks (60 small, 12 with 128 and 256 numbers of memory), 54 with memory in their program. 207,223 pairs of pasts never used before, 40,000 for the large ones, 8 future inputs:

| | |
|---|---|
| Usual error within .1 | 48 of 54 (nothing changed: .11 to .41; other directions, as many, at random: about the same as nothing) |
| Largest error of all the pairs within .15 | 28 of 54 |
| Large GRU and LSTM: **one direction** of 128 or 256 has the number, in the 5 laws of one number | largest .066 to .151 |
| It fails | Attention over a window, law 6: its memory is the inputs as they came, and it multiplies them when it answers. The number of the program is nowhere inside. **There the program is right in every answer and is not how it computes** |

So in most networks the program names a real part of the memory, a line in it, and the network uses it. In others it does not, and the test says which. It is about the memory between steps, not about the operations inside one step.

## 18. Real measures, and transformers

**Transformers.** The cause of the 0 of 8 was not where we looked (more training, or weights for each age: refuted, the error stayed at .65). With equal inputs an average is the same after one as after many, so **a network that only averages cannot know that it is at the beginning**. With one mark at the start, and a learned weight for each of the last 16 ages, 8 of 8 learn their law (largest error .004 to .034) and 7 of the 7 finished have a program within .15, with 3 to 23 terms. In the five laws that need memory the answer of the program uses it. For the law 4: `answer = -.143 a - .195 x - .716 a x; next a = -.41 a - .56 x`. The guarantee is that of section 15: its attention is over all the past, and section 16 is not tried on it.

**Real measures.** The limit of .15 asked for something that nobody can know. Four networks of different kinds trained with the same series are at .21 to 1.15 from each other: what the data did not decide is chance. [real.py](../research/INV-03/real.py) uses as limit the distance to the nearest of the others ("twins"), and measures what the program is worth on the last 20 % of the series, that nobody saw. Development, 12 networks: the error of the program is at most 1.05 times that of its network in 9, and it is nearer to its network than any twin in 8. In the Nile all the programs predict better than their networks, and a line of three values better than all: those networks had learned little. These programs have 20 to 136 terms: **useful, and not short**.

## 19. Evaluation of sections 16 to 18. Design, written before any of its networks exists

**Question.** Does the frozen procedure prove, for every stream, programs that nobody gave, in new networks of seven kinds; and do sections 17 and 18 hold in new networks?

**Frozen:** `ask.py`, `cover.py`, `loop.py`, `swap.py`, `real.py`, `every.py`, `kinds.py`, `sealed.py`, `two.py`, `enough.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number. One attempt, nothing trained again, no network left out.

- **A.** 6 new random laws, seven kinds each: relu, tanh, GRU, LSTM, state space, attention over three inputs, differential equation. 42 networks, trained as in section 13 (4,000 steps). One thread and at most 90 minutes for each one, from the network to its answer: *proved for every stream within .15*, or *not known*.
- **B.** 8 new laws, transformer with a start, 9,000 steps. The guarantee of section 15. No limit of time.
- **C.** Three series not used before to extract anything: the sea (temperature of each month), jobless and interest (United States). Four kinds, 12 networks, trained as `series_eval`.
- **D.** `swap.py` on the networks of A whose program has memory, with 207,223 pairs.

| | Asked | Prediction |
|---|---|---|
| Sound | Each proof refuses its wrong program (one coefficient changed until a real state passes the limit by 5 %). No stream, of 207,223 and of an attack that looks for the worst, passes the bound proved. **One failure and the method is rejected** | none |
| A | at least 21 of 42 proved, and at least 2 of 6 in each kind | 28 |
| A, short | half of the programs proved with 30 terms or less | yes |
| B | at least 6 of 8 within .15, and the answer uses the memory in every law where leaving it out is further than .15 | 7 |
| C | error in the part not seen at most 1.05 times that of its network in 9 of 12; nearer to its network than any twin in 8 of 12 | 9 and 8 |
| D | usual error within .1 in three quarters of the networks; largest within .15 in one third; and in three quarters the same number of directions at random is at least twice as bad | 85 %, 40 %, 80 % |

The evaluation of section 13 proved 12 of 70 in these seven kinds, tanh, LSTM and differential equation none.
