# INV-02 · Certified functional decompilation: do the weights help to *find* the program? — draft

**Status:** 2026-12-22, draft for review. The concept was approved in review; running experiments was not. Revised twice the same day: after the reading (§3), and after the review of that version (three answers of the verifier, scale of Q2, unsolved networks, check that the rare branch is learned). The verifier (step 2) was approved, and its controls ran on 2026-12-23: failed on a saturated laptop, passed on dedicated cores (§6). **The evaluation is not approved.** **Open problem since 2026-12-23:** the pilot of F4 shows that Q2 cannot be confirmed as written, because D also reads the weights through its verifier ([F4_PILOT.md](F4_PILOT.md)). Q2 is left as it was; the change is proposed there and not adopted. A separate comparison, with and without weights, is registered in [ACCESS.md](ACCESS.md). The number INV-02 is a proposal: the question is no longer the one of INV-01.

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

Two rounds on 2026-12-22, 23 searches in all. **Depth of reading:** main text = M, abstract only = A. No proof was checked and no code was run. Appendices were not read.

| Work | What it really does | Consequence here |
|---|---|---|
| [Towards a theory of model distillation](https://arxiv.org/abs/2403.09053) (2024), M: sections 3, 4 and part of 5 | Compares extracting with access to a model against learning from data. (a) If the function depends on k of d **binary** inputs, **questions alone are enough** and cheap: about k·log d + 2ᵏ. (b) For decision trees it uses the network's **activations**, assuming every partial path of the tree can be read linearly, and beats the best known method with questions | Our central question is not new. (a) says that finding the relevant inputs is **not** where weights help. (b) says that long conjunctions are. Its error is an **average**; ours is a maximum |
| [Neural-network-guided synthesis](https://arxiv.org/abs/2103.09414) (2021; journal 2025), A | Reads candidate conditions **from weights and biases** and gives them to a classical synthesiser, for program verification | **The core of E already exists**, for networks designed for that purpose and integer formulas. E is not a new idea |
| [Counterexample-driven symbolic regression](https://doi.org/10.1109/TEVC.2022.3205286) (2023), M | Genetic search + Z3. It certifies **properties** of the formula (symmetry, monotony, bounds), not its distance to a network. The solver takes 10–90 % of the time, depending on the variant | D exists as a scheme, not for our problem. How often D verifies must be tuned, or D becomes a straw man |
| [PIRL / NDPS](https://arxiv.org/abs/1804.02477) (2018), [verifiable RL by synthesis](https://arxiv.org/abs/1907.07273) (2019), A | Search for a program close to a neural "oracle"; verify properties of the program | Same family as B and D |
| [Compact Proofs](https://arxiv.org/abs/2406.11779) (2024), M | Understanding a one-layer transformer cuts the cost of a proof from about 2⁴⁷ to 2²¹–2²⁵ operations, but the bound worsens (from 0.999 to 0.95 and to 0.70 or less). Small errors without structure add up in the worst case | The same may happen to us: a **loose** certificate for a good program. Measure the gap between the certified error and the largest error found |
| [RENTT](https://arxiv.org/abs/2511.09299) (2025), M: transformation, efficiency and limitations | An exact tree, but **it keeps only the activation patterns seen in the data**; for unseen ones the path is missing. The authors find the trees too complex to understand | It cannot be used for C as it is: C must cover every region that can be reached in D |
| [Neural certificate distillation](https://arxiv.org/abs/2612.21096) (2026), M | Distils a network into a mesh and verifies that **the mesh** meets a safety property. It does not certify that the mesh resembles the network | **Correction:** the previous version called it the closest work on certified distillation. It is not our problem |
| [CoNSAL](https://arxiv.org/abs/2406.15675) (2024), A | Turns a neural Lyapunov function into a formula; the formula is then verified | As above: a property is certified, not fidelity |
| [CARe](https://arxiv.org/abs/2503.23912) (2025), A (search summary only) | An SMT solver looks over the whole domain for points where a network exceeds its error; they go back to training | The loop of D, in the opposite direction: from a known problem to a network |
| [Polynomial extraction of ReLU networks](https://arxiv.org/abs/2310.08708) (2023), A | Recovers the weights with a polynomial number of questions, in exact arithmetic | The advantage of weights can only be one of **cost** |
| [Counting linear regions](https://arxiv.org/abs/2505.16716) (2025), [NN2Rules](https://arxiv.org/abs/2207.12271), [compact trees](https://arxiv.org/abs/2304.06049), A | Counting is intractable in general; exact rules exist | C only for very small networks |
| [Estimating outputs without sampling](https://arxiv.org/abs/2605.05179) (2026), A | On random wide networks, beats sampling for rare events | Points to rare behaviour, as F4 does |
| [Undetectable backdoors](https://arxiv.org/abs/2204.06974) (2022), A | Some hidden behaviours cannot be found efficiently even with the weights | We promise nothing against an adversary |
| [Features from weights with an LLM](https://arxiv.org/abs/2612.24624) (2026), [SymTorch](https://arxiv.org/abs/2602.21307), [Weights to Code](https://arxiv.org/abs/2601.05770) (2026), A | Formulas or programs from networks | Their abstracts mention no certified error over the whole domain |

**What we did not find:** a work that certifies the maximum distance between a network and a short program over a whole domain **and** compares finding it from the weights with finding it from answers plus a verifier. Each half exists. This is an absence in 23 searches, not proof of novelty; lists of citing works were only sampled through the search engine.

## 4. The competition

All share the language, the limit of size, ε, the budget and, if they use one, **the same verifier**.

| | Method | Weights | Role |
|---|---|---|---|
| **A** | Symbolic regression (an existing tool) | No | External reference |
| **B** | Search of programs in our language, by size | No | Same language as E |
| **C** | Exact regions | Yes | Certain but long: the reference for compression |
| **D** | B + verifier; each counterexample goes back to the search | Only to verify | **The rival to beat** |
| **E** | Conditions proposed from the network's own folds (idea of neural-network-guided synthesis), then the search of B in each part, then the verifier of D | Yes | The one under test |

**E differs from D in one thing only: where the candidate conditions come from.** Both search part by part once a condition is proposed. Any difference can then be attributed to reading the weights.

**D must be strong.** It may ask freely: detect irrelevant inputs, scan each input along lines, and scan around every counterexample. How often it verifies is tuned on development networks, with the same effort given to E.

**Language:** at most two `if`s; each condition is a conjunction of up to six thresholds on single inputs; `+ − ×`, constants; at most 12 arithmetic operations. Size counts operations, constants and thresholds.

**Verifier: our own, checked against an existing one.** Branch and bound on boxes, with sound linear bounds of N and P. It gives one of **three** answers, never mixed:

| Answer | Meaning |
|---|---|
| **Certified** | The error is ≤ ε at every point of D. The bound is reported |
| **Counterexample** | A point of D where the error is > ε, checked in exact arithmetic |
| **Undetermined** | The budget ran out. It says nothing about the program: it is neither a rejection nor a certificate, and it is counted apart |

It must account for rounding, or the result will be called "numerical" and not "certified".
- *Why our own:* the networks are small, the difference N − P mixes ReLU with products, and D and E must call it thousands of times.
- *Existing ones, for cross-checking:* [α,β-CROWN with GenBaB](https://arxiv.org/abs/2405.21063) handles products; [Mosaic](https://arxiv.org/abs/2402.10998) states completeness for polynomial properties on piecewise-linear networks. We have installed neither.
- *Main risk:* with 10 inputs the boxes may multiply too much. If so, step 2 stops the project before any comparison.

## 5. Where the weights could help

**The previous design was weak here.** Its F4 had a rare branch of 0.1–1 % of the domain. A random sample sees that with 95 % probability after 299–2,995 questions, and a small network answers a million questions in seconds. Conditions on one input are also found by scanning lines. That test would have ended in a tie by construction. F3 has the same problem: result (a) of §3 says that questions are enough to find the relevant inputs.

What is hard for questions is a **conjunction**: with k thresholds that each leave 10 % of the range, the branch occupies 10⁻ᵏ of the domain, and it is not seen by moving one input at a time.

| Thresholds k | Fraction | Random questions to see it (95 %) |
|---|---|---|
| 2 | 10⁻² | 299 |
| 4 | 10⁻⁴ | 29,956 |
| 6 | 10⁻⁶ | 2,995,731 |

**This does not settle it against D.** D needs only **one** point inside the branch; line scans from there give the whole condition. Its verifier must return that point. So the central question becomes concrete: **is it faster to read the conjunction in the weights, or to wait for the verifier's counterexample?**

| Family | Networks | What it tests |
|---|---|---|
| **F1** | K1–K6 | Controls with a known answer |
| **F2** | 3 inputs, random programs of the language | The easy case. **I expect a tie** |
| **F3** | 10 inputs, of which 3 matter | Irrelevant inputs. **I expect a tie** |
| **F4** | 10 inputs, one branch behind a conjunction of k = 2, 4 or 6 thresholds | Rare behaviour: the only place where I see room for E |
| **F5** | Trained on functions with no short program (sums of random waves), and untrained | **Must abstain** |

In F4 the training data must contain the rare branch more often than chance, or the network will not learn it. 

**Has the network learned the rare branch?** A low mean error does not show it: with k = 6 a network can ignore the branch and keep an almost perfect mean. So it is checked **inside the branch**, before D or E see the network:
1. The task is built so that ignoring the branch costs at least 4ε there.
2. The largest error against the true program, found by search over 100,000 points inside the branch and gradient ascent, must be ≤ ε. The same is required outside.
3. The verifier is run on the true program, and its three-way answer is reported. It is the ceiling of what any method can achieve.

Networks are trained, with a fixed recipe, until 30 pass for each k, with at most 60 attempts. The share that pass is reported. If fewer than 30 pass, that k is not evaluated and Q2 is **not tested** for it. The filter does not look at D or E.

## 6. Abstention

A program is given only if its certified error is ≤ ε **and** it fits the size limit. Otherwise: "no program found", with the reason: language, size, time, or **verifier undetermined**.

With a correct verifier, a false explanation is impossible *as a description of the behaviour*. Two dangers remain, and both have a control:
- **A faulty verifier.** 1,000 cases with a known answer, fixed before writing it. In each one ε is set 5 % above or 5 % below the true maximum error:

| Family | Cases | Known answer |
|---|---|---|
| V1: 3 inputs, a planted bump that occupies 10⁻⁶ of the domain | 300 | Height of the bump |
| V2: 10 inputs, the same with a bump on 6 of them | 200 | Height of the bump |
| V3: networks that approximate a product with a grid of step h | 200 | h²/16 times the scale |
| V4: K1–K6 against programs with an `if`, right, with a shifted branch or with a wrong threshold | 300 | From 1/64 and the shift |

  **It passes if** there is no wrong answer in the 1,000 cases and at most 5 % are undetermined in each family, with 60 s per case. On 40 small cases it must also agree with Z3, which works in exact arithmetic.

  **Result (2026-12-23): two runs, the first failed and the second passed.** Same cases, code, 60 s and criterion. The second was decided after seeing the first fail.

| | Laptop, 6 processes, CPU saturated by other programs | Modal, one dedicated core per case |
|---|---|---|
| Wrong answers | 0 of 1,000 | 0 of 1,000 |
| Counterexamples found | 500 of 500 | 500 of 500 |
| Undetermined V1 | 0 of 300 | 0 of 300 |
| Undetermined V2 | 6 of 200 (3 %) | 5 of 200 (2.5 %) |
| Undetermined V3 | **28 of 200 (14 %)** | 0 of 200 |
| Undetermined V4 | **56 of 300 (18.7 %)** | 1 of 300 (0.3 %) |
| Criterion | **fails** | **passes** |

  The 6 cases undetermined on Modal were also undetermined on the laptop. Z3 agrees on 40 of 40. Files: `results/verifier_controls.json`, `results/verifier_controls_modal.json`, `results/verifier_z3.json`.
  - "60 s" depends on the machine, so **times can only be compared on dedicated cores**. This affects Q2: D and E must be timed there, never on a busy laptop.
  - An earlier laptop run was stopped after a few minutes, without looking at its results, to fix the search for the largest error at the edge of an `if`. Another error, which gave incorrect bounds, was found and fixed during development, on cases outside the 1,000. A test covers each one.
  - What this does not show: these networks are small or built by hand, with a margin of 5 %. **Trained networks have not been tried.** They may be harder to certify.
  **Later the same day** the order of the verifier's phases changed, and the 1,000 controls were repeated on Modal: 0 wrong, the same 6 undetermined, 0.39 core-hours instead of 1.14 (`results/verifier_controls_modal_r2.json`).

  **The rounding argument is now written as a proof** ([ROUNDING.md](ROUNDING.md)). Writing it showed a gap: products that underflow could give a false certificate, in an artificial case with numbers near 10⁻²⁰⁰. It is corrected, and the 1,000 controls and Z3 were repeated with the same answers. A second gap was that the verifier did not check the program it received (`>=` was read as `<=`); it now refuses anything outside the language. **Certification is provisional** until someone else reviews the proof.
- **Abstaining too much.** The share of abstentions is measured in F2, where a program exists.

## 7. Measures and predictions, fixed before running

**Measures:** certified error, and its gap to the largest error found by search; size of the program against parameters and against C; time, memory and evaluations until the certified program (verification included); operations and latency of running P and N, both compiled in the same way; share of networks solved.

**Main setting:** ε = 5 % of the output range of the task on D. Results at 1 %, 2 % and 10 % are also reported. 30 networks per family F2, F3 and F5 and per value of k in F4, never used in development. B asks 100,000 questions. 95 % bootstrap over networks. Confirmed if the whole interval meets the threshold, refuted if none of it does, otherwise inconclusive.

| | Prediction | If refuted |
|---|---|---|
| **Q1** | In F2, at least 80 % of the networks receive a certified program from D or E | The language, the verifier or the networks themselves are not good enough: stop |
| **Q2 (central)** | In F4, for k = 4 **and** k = 6, E is at least **2 times faster** than D (median of the paired ratio, time of D / time of E) and solves no fewer networks | See the scale below. A refutation does **not** mean that the weights are useless |
| **Q3** | In F4 with k = 6, at least half of the programs given by B **without** a verifier fail certification | Sampling is enough even for very rare branches |
| **Q4** | In F5, neither D nor E gives a program for more than 10 % of the networks | The family was not really negative, or the language is more flexible than thought |

**How Q2 is read.** The speed-up and its 95 % interval are always the main figure, for each k:

| Interval of the speed-up | Conclusion |
|---|---|
| All ≥ 2 | Q2 confirmed |
| All > 1, but not all ≥ 2 | **The weights help to discover**, by less than registered or without enough precision to say 2. A positive result, even if Q2 is refuted or inconclusive |
| Contains 1 | No difference shown |
| All < 1 | Here the weights serve to certify, not to discover faster |

**Networks solved by only one method.** None is left out. Both have the same limit of time T per network, set in the pilot:

| Solved by | Speed-up of that network |
|---|---|
| Both | time of D / time of E |
| Only E | at least T / time of E |
| Only D | at most time of D / T |
| Neither | unknown, from 0 to infinity |

The median is computed twice, with all the lower ends and with all the upper ends. Q2 is confirmed only if it holds with the lower ends, and refuted only if it fails with the upper ones. The number of networks in each row is reported next to the speed-up. "Undetermined" counts as not solved, and its time counts.

I expect Q1 to hold. Q3 is almost arithmetic (100,000 questions see a 10⁻⁶ branch about 10 % of the time), so it checks the setting and is not a finding. **I would not bet on Q2.** F3 is reported without a prediction. The thresholds are conventional.

## 8. Order and stop conditions

1. Review of this design.
2. Verifier and its controls. **If it fails, stop.**
3. F1. B, D and E must recover the program in all six. **If not, stop.** **Passed on 2026-12-23**, but K1–K6 compute the same function, so it was one easy case ([STEP3.md](STEP3.md)).
4. The five development networks of INV-01.07, only to see whether their error over the whole of D is small enough to certify. The trained networks have a mean error ≤ 0.006, but **the maximum has never been measured**. If it is above 5 %, ε or the training must be rethought before going on.
   **Done on 2026-12-23, before step 3:** the largest error found is 2.6–3.9 %, and the true program is certified at 5 % in the five networks. At 1 % and 2 % it cannot be ([figures](../../papers/decision_2026-12-23.md)).
5. Pilot of F2–F5 with 3 networks each, one audit, and then the evaluation with explicit approval. **F4 tried on 2026-12-23: only 2 of 24 networks learned the rare branch, both with k = 2**, so no k has a valid recipe yet. **Later that day** ([F4_LEARNING.md](F4_LEARNING.md)): the main cause is that training did not visit the extreme points. With them, k = 2 has a valid recipe. k = 4 and 6 do not: the verifier refutes many networks that the search of §5 accepts, and it rarely certifies the rest in 60 s.

The laptop was meant to be enough until step 4; the controls of step 2 needed Modal (1.14 core-hours, about 0.06 $ at list prices). The cost of step 5 is unknown and will be measured in the pilot.

## 9. What the reading leaves open

- The five works listed in the previous version were read at the depth stated in §3, not in full: no appendices, no proofs.
- The journal version of neural-network-guided synthesis **should be read before implementing E**, because it is the closest to it.
- Works citing these were only sampled. A claim of novelty would need a systematic review.
- The figures of F4 (10 %, k = 2, 4, 6) are conventional. Whether networks of this size learn a branch with k = 6 is unknown; the pilot must tell.

## 10. Limits

Small networks, a language chosen by us that contains the answer in F2–F4, and no claim about mechanisms. Success here would not show that it scales: counting regions is intractable in general, and a large network may have no short program at all.
