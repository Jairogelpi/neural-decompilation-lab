# Wide networks: one bounded session (INV-03)

Protocol: [wide-night](../.claude/skills/wide-night/SKILL.md). Started on 2026-12-26, from fdc4863. Only question: point 1 of [HANDOFF](../HANDOFF.md).

**Changes to the protocol, asked by the owner when launching it:** the calculations run on a rented machine of Google Cloud and not on the laptop; *lag* seed 0 starts with k = 2 and goes to 3, 4 and 6 only if needed; *two back* starts with k = 4. To change k is not a new idea.

**Frozen before running**

| | |
|---|---|
| Networks | The saved ones, 16 numbers of memory and 64 units: *lag* seed 0 of `hidden_train.json`; if needed, *two back* seed 0 of `hidden_eval_train.json` |
| Program | The known law, given by us: *lag* y = x(t)·x(t-1), *two back* y = x(t)·x(t-2), with zeros before the start. **So a success is about the verification and not about finding the program** |
| Domain | Every input in [-1, 1], every length, from the real start of the network |
| Limit | Output of the network and of the program at most 0.15 apart |
| Failed families so far | **0 of 3** |

## Literature, read before writing code

| Work | Part read | What it gives | What is missing for us |
|---|---|---|---|
| Ko and others 2019, [POPQORN](https://arxiv.org/abs/1905.07387) | Sections 1 to 3.1 | Two straight lines for each ReLU, taken back through the steps to the inputs, so that the same input is counted once | A fixed length, a small ball around one sequence, a class and not a program |
| Tran and others 2023, [Star reachability](https://doi.org/10.1145/3575870.3587128) | Abstract, and parts of section 3 shown by a search | The set of memories keeps its linear relations from step to step | A fixed length. No set that comes back to itself |
| Lin and Hong 2026, [Abstraction refinement](https://arxiv.org/abs/2606.12490) | Sections I to III | The loss is in the units that may be on or off; dividing there removes it | A fixed length, near one sequence |
| Zhang and Xu 2026, [Hybrid zonotopes](https://arxiv.org/abs/2603.11547) | Sections I to III-A | Exact sets of pairs (first state, later state) for ReLU | The number of on/off choices grows with the steps |
| Jacoby and others 2020, [Invariant inference](https://arxiv.org/abs/2004.02462) | Section 3.2 | Any length up to a T, with an interval for each unit | Intervals lose every relation between units |
| Xie and Alanwar 2026, [Unbounded contexts](https://arxiv.org/abs/2611.39810) | **Abstract only** | Bounds for any length are useful **when the kind of set matches the recurrence** | State-space models and minGRU; no program |

We followed the works that cite Tran (2023), POPQORN and [its journal version](https://doi.org/10.1016/j.nahs.2025.101581) in OpenAlex. We did not find a proof, for every length, that a trained recurrent network follows a program with real numbers. "Not found" is not "new". Semantic Scholar did not answer (limit of requests).

## The obstruction, at three levels

1. **This network.** A box around the memory, made again at each step, grows 3 to 5 times (SHARP.md, section 18). At real pairs two steps are enough in *lag* (0.17 of the limit).
2. **The method.** A box forgets that its 16 sides move together because the *same input* moves them. The next step pays for combinations that never happen.
3. **The family.** A system that forgets is, up to a small rest, a function of its last inputs. The natural coordinates of its memory are then those inputs, and not its own axes.

It is a loose bound, and not an impossibility: nothing found says that these networks cannot be proved.

**Transfer.** In linear systems, a filter with fading memory is replaced by one with a finite window, and the tail is bounded apart. It breaks here in two places: the tail has to be bounded for *every* memory in the set, and the network is not linear, so a window has to be cut into cells.

## Four ideas, before criticising them

| | Idea | Origin |
|---|---|---|
| A | **Window.** The set of memories is described in each cell of the last j inputs: a straight function of those inputs, plus a small box of rests | First principles |
| B | **All the pasts at once.** Start from one box with all the memories and wait until they become one (coupling from the past) | Probability |
| C | **Backwards.** Do not follow sets; bring back the question "how far can the output be" step by step | Inversion |
| D | **Take the memory away.** Bound the effect of the memory k steps ago by one number for all states (a Lipschitz constant), and check a network without memory | Radical |

**Criticism.** C is claim 8 of INV-03 (SHADOW.md, section 10), 1 of 8 proved: not again without a new reason. D and B are cheap to refute and are measured in the same first run: D needs a constant below 1 for some small k; B is A with j = 0. A is left.

**Why A is not something already tried.** SHADOW.md section 9 also used the last inputs, but with *one* box of rests for all states and one straight function; `ledger.py` used cells of the program's variables and points only. Here each cell of the window has its own straight function and its own box, the inputs of the block keep the same symbol in the network and in the program, and the box is made again only at the end of the block.

## Test 1. Family A in *lag* seed 0

**Hypothesis.** With the last 2 inputs as coordinates (j = 2), the set above comes back to itself after k = 2 steps, for every input of the two steps, and the output stays within 0.15.

**How it is proved.** The window and the inputs of the block are cut into closed cells that cover [-1, 1] in each input. For each combination, a zonotope (centre plus directions, one symbol for each input) goes through the k steps. Each ReLU that may be on or off adds one symbol with its largest error. At the end, what does not fit the straight function of the cell of arrival has to be in its box of rests. The output minus the program is bounded at every step with the shared symbols; the product of two inputs inside a cell leaves a rest of (half width)². The start is one more case: from the real first memory, the first j steps must enter the set and be within the limit. Then every length follows by `rounds_safe` ([Certificates.lean](Theory/Certificates.lean)).

**Rounding.** Weights are the 64-bit numbers of the file, and the network is taken with exact arithmetic. Each product of a matrix and a vector of n ≤ 200 terms has an error of at most n·2⁻⁵³ times the sum of the absolute values. We add 10⁻¹² times that sum, some 40 times more, and carry it to the end. This is an argument on paper about the code, not a machine-checked proof.

| | Written before the run |
|---|---|
| Prediction | It closes with k = 2 and 16 cells for each input (65,536 combinations). The bound of the output is under 0.6 of the limit |
| Baseline | (i) The same without the straight function (boxes only). (ii) The same with network and program bounded apart. Prediction: (i) does not close with these cells, (ii) closes but its bound is larger |
| It passes | Rests inside and outputs ≤ 0.15 in every combination, start included, and every control below rejected |
| It is refuted | It does not close with k = 2, 3, 4 and 6 and with cells up to 32 for each input where that fits in the time |
| Controls, same verifier | y = -x(t)·x(t-1); y = 1.2·x(t)·x(t-1), near the limit. To be rejected it needs a sequence from the real start with an error above 0.15, calculated again with exact fractions. Not closing is "unknown" and not a rejection |
| Limit | 30 minutes of the machine for each choice of k; one machine of 16 cores that deletes itself |
| Seeds | 0 for the samples that choose the straight functions and the axes. They only propose; the verifier checks |
