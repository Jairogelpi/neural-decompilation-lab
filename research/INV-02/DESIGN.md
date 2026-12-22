# INV-02 · Certified functional decompilation: do the weights help to *find* the program? — draft

**Status:** 2026-12-22, draft for review. The concept was approved in review; running experiments was not. Nothing is implemented. The number INV-02 is a proposal: the question is no longer the one of INV-01.

## 1. Question

> Does the inside of a network let us discover short, certified programs **more cheaply** than watching only its behaviour?

Given a network N, a declared domain D and a language of programs, find the shortest program P with

$$\sup_{x\in D}|N(x)-P(x)|\le\varepsilon$$

or answer **"no program found"**. This is about *what* the network computes. INV-01.07 showed that we cannot yet say *how*.

| Four different things | Here |
|---|---|
| Information present in the network | Not studied |
| Information we can rebuild from it | Not studied |
| Information the network really uses | Not studied (INV-01.07 failed at this) |
| A program equivalent to its behaviour | **This investigation** |

## 2. Domain and discontinuities

N is continuous. A program with an `if` may jump. For our example (`a+b if c>0 else a*b`):

1. **On the whole cube the error can never be below 1.5.** At c = 0 the two branches differ by up to 3 (a = b = −1) and N has only one value there. No network and no method can avoid it.
2. **On the training domain** (|c| ≥ 0.2) there is no such limit, because the jump falls in the part left out.
3. **The threshold is not identifiable there.** Every threshold between −0.2 and 0.2 gives the same program on D. Writing "c > 0" would be our choice, not a finding.

**Rules, so that nothing is left out silently**
- The program carries its domain: outside D it answers "undefined", not a number.
- The threshold is reported as an **interval**, not as a value.
- Two figures are always given together: the certified error on D, and the **width of the band** around the jump that must be left out to keep the error ≤ ε on the rest of the cube. If no band is enough, that is stated.

## 3. What the literature says

Searched on 2026-12-22 (14 searches). Depth: **only abstracts**, except the introduction of *Towards a theory of model distillation*, and MIPS, read earlier. **This is not yet the complete review that was asked for** (§9).

| Work | What it already does | Consequence here |
|---|---|---|
| [Towards a theory of model distillation](https://arxiv.org/abs/2403.09053) (2024) | Formalises our question: extracting with access to the model against learning from its answers. Gives a polynomial algorithm to obtain decision trees **from the weights**, under an assumption on the representation, and shows it can be cheaper | **Our central question is not new.** What it does not cover: continuous inputs, error over the *whole* domain, programs with arithmetic, and a rival with a verifier |
| [Counterexample-driven symbolic regression](https://gpbib.pmacs.upenn.edu/gp-html/Bladek_ieeeTEC.html) (2023) and [verifiable RL by synthesis](https://arxiv.org/abs/1907.07273) (2019) | Propose a formula or program, verify it, learn from the counterexample | **Competitor D already exists as an idea.** It must be implemented seriously, not as a straw man |
| [Compact Proofs](https://arxiv.org/abs/2406.11779) (2024) | Shorter proofs of what a model does seem to need, and give, more understanding of its mechanism | The closest link between structure and certification. The cost of certifying must be measured, not only that of finding |
| [Polynomial extraction of ReLU networks](https://arxiv.org/abs/2310.08708) (2023) | Recovers the weights with a polynomial number of questions, in exact arithmetic | A black box with enough questions **can obtain the weights**. The advantage can only be one of **cost**, never of possibility |
| [RENTT](https://arxiv.org/abs/2511.09299), [NN2Rules](https://arxiv.org/abs/2207.12271), [compact decision trees](https://arxiv.org/abs/2304.06049) | Exact trees or rules from ReLU networks | Competitor C is known work |
| [Counting linear regions](https://arxiv.org/abs/2505.16716) (2025) | It is intractable in general, even with one hidden layer | Exact regions only for very small networks |
| [Estimating outputs without sampling](https://arxiv.org/abs/2605.05179) (2026) | On random wide networks, beats sampling, above all for rare events | Suggests **where** weights may win: what happens rarely |
| [Undetectable backdoors](https://arxiv.org/abs/2204.06974) (2022) | Some hidden behaviours cannot be found efficiently, even seeing the weights | There is a limit in the worst case. We promise nothing against an adversary |
| [Neural certificate distillation](https://arxiv.org/abs/2612.21096) (2026) | Distils a network into a piecewise-linear function that is easy to verify | Closest on certified distillation; the result is a mesh, not a short program |
| [SymTorch](https://arxiv.org/abs/2602.21307), [Weights to Code](https://arxiv.org/abs/2601.05770) (2026) | Formulas or programs from networks | Neither abstract mentions a certified error over the whole domain |

We found no work that compares discovery **from the weights** with discovery **from answers plus a verifier** for continuous programs. That is an absence in 14 searches, not proof of novelty.

## 4. The competition

All share the language, the limit of size, ε, the budget and, if they use one, **the same verifier**.

| | Method | Weights | Role |
|---|---|---|---|
| **A** | Symbolic regression (an existing tool) | No | External reference |
| **B** | Search of programs in our language, by size | No | Same language as E |
| **C** | Exact regions | Yes | Certain but long: the reference for compression |
| **D** | B + verifier; each counterexample goes back to the search | Only to verify | **The rival to beat** |
| **E** | Conditions proposed from the network's own folds, then the search of B in each part, then the verifier of D | Yes | The one under test |

**E differs from D in one thing only: where the candidate conditions come from.** Any difference between them can then be attributed to reading the weights.

**Language:** up to two nested `if`s, each with one threshold on one input; `+ − ×`, constants; at most 12 operations.

**Verifier.** Branch and bound on boxes, with sound bounds of N and P. It returns a certified error or a counterexample. It must account for rounding, or the result will be called "numerical" and not "certified".

## 5. Where the weights could help

A behaviour that occupies a fraction v of the domain is missed by n random questions with probability (1 − v)ⁿ. To see it with 95 % probability:

| Fraction of the domain | Questions needed |
|---|---|
| 1 % | 299 |
| 0.1 % | 2,995 |
| 0.001 % | 299,572 |

This hurts A and B. **It does not necessarily hurt D**, whose verifier uses the weights and will return the rare case as a counterexample. So E can only beat D on cost.

| Family | Networks | What it tests |
|---|---|---|
| **F1** | K1–K6 | Controls with a known answer |
| **F2** | 3 inputs, random programs of the language | The easy case. **I expect a tie** |
| **F3** | 10 inputs, of which 3 matter | Many possible conditions |
| **F4** | One branch that occupies 0.1–1 % of the domain | Rare behaviour |
| **F5** | Trained on functions with no short program (sums of random waves), and untrained | **Must abstain** |

## 6. Abstention

A program is given only if its certified error is ≤ ε **and** it fits the size limit. Otherwise: "no program found", with the reason (language, size, time or verifier).

With a correct verifier, a false explanation is impossible *as a description of the behaviour*. Two dangers remain, and both have a control:
- **A faulty verifier.** It must reject programs with a planted error in a region of 10⁻⁶ of the domain, and never accept an error above ε, in 1,000 cases with a known answer.
- **Abstaining too much.** The share of abstentions is measured in F2, where a program exists.

## 7. Measures and predictions, fixed before running

**Measures:** certified error; size of the program against parameters and against C; time, memory and evaluations until the certified program (verification included); operations and latency of running P and N, both compiled in the same way; share of networks solved.

**Main setting:** ε = 5 % of the output range of the task on D. Results at 1 %, 2 % and 10 % are also reported. 30 networks per family F2–F5, never used in development. 95 % bootstrap over networks. Confirmed if the whole interval meets the threshold, refuted if none of it does, otherwise inconclusive.

| | Prediction | If refuted |
|---|---|---|
| **Q1** | In F2, at least 80 % of the networks receive a certified program from D or E | The language, the verifier or the networks themselves are not good enough: stop |
| **Q2 (central)** | In F3 and in F4, E needs at most **half the total time** of D (median of the paired ratio) and solves no fewer networks | **The weights serve to certify, not to discover.** That would be the main result, and it would be published as such |
| **Q3** | In F4, at least half of the programs given by B **without** a verifier fail certification | Rare branches are not a problem in practice for simple sampling |
| **Q4** | In F5, neither D nor E gives a program for more than 10 % of the networks | The family was not really negative, or the language is more flexible than thought |

I expect Q1 and Q3 to hold. **I do not know about Q2, and I would not bet on it.** The thresholds are conventional.

## 8. Order and stop conditions

1. Complete the reading (§9).
2. Verifier and its controls. **If it fails, stop.**
3. F1. B, D and E must recover the program in all six. **If not, stop.**
4. The five development networks of INV-01.07, only to see whether their error over the whole of D is small enough to certify. The trained networks have a mean error ≤ 0.006, but **the maximum has never been measured**. If it is above 5 %, ε or the training must be rethought before going on.
5. Pilot of F2–F5 with 3 networks each, one audit, and then the evaluation with explicit approval.

Laptop until step 4, 0 $. The cost of step 5 is unknown and will be measured in the pilot.

## 9. Pending before approving any run

- Read in full: *Towards a theory of model distillation*, counterexample-driven symbolic regression, *Compact Proofs*, RENTT and *Neural certificate distillation*.
- Search what these 14 searches did not cover well: programmatic policies in reinforcement learning, exact verification tools for polynomials against ReLU networks, and works that cite the five above.
- Decide on an existing verifier or our own.

## 10. Limits

Small networks, a language chosen by us that contains the answer in F2–F4, and no claim about mechanisms. Success here would not show that it scales: counting regions is intractable in general, and a large network may have no short program at all.
