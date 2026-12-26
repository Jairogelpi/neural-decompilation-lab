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
| Failed families | **0 of 3**. Finished on 2026-12-26 with a success in *lag* seed 0 |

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

### Result of test 1 (2026-12-26): it closes with k = 2

16 cells for each input, 65,536 combinations, 6 seconds of a machine of 16 cores.

| | Rests come back | Bound of the output, as a part of the limit | Answer |
|---|---|---|---|
| **y = x(t)·x(t-1), the program** | Yes, in turn 9 | **0.46** | **Proved**, provisional: 64-bit arithmetic with a margin |
| The same with 32 cells | Yes | 0.25 | Proved |
| Baseline (i), without the straight function, 16 cells | **No** | | Not known. With 32 cells it closes, at 0.98 |
| Baseline (ii), network and program bounded apart | Yes | 1.87 | Not known |
| Axes of the network and not of the data | No | | Not known |
| Only the last input as coordinate (j = 1) | No | | Not known |
| 4 or 8 cells for each input | No | | Not known |

| Wrong program | Answer | Sequence from the real start | Error (limit 0.15) |
|---|---|---|---|
| -x(t)·x(t-1) | Refuted | 0.5, 1, -1, -0.625 | 1.998 |
| 1.2·x(t)·x(t-1) | Refuted | 0.125, -1, 1, 1 | 0.213 |
| 1.15·x(t)·x(t-1) | Refuted | 0.125, -1, 1, 1 | 0.163 |
| 0.8·x(t)·x(t-1) | Refuted | 0.5, 1, -1, -0.375 | 0.198 |
| x(t)·x(t-2) | Refuted | -1, 1, -1, -1 | 1.994 |

The errors are calculated with exact fractions. 1.1·x(t)·x(t-1) gives "not known" (largest error found 0.113): it is in fact near enough, so that is the right answer for 16 cells.

200,000 real sequences stay in their sets, the nearest at 0.89 of a side. **Prediction:** right in the three (closes with k = 2 and 16 cells, under 0.6, and the baselines).

**Idea D** (one number for all states): the product of norms of one step is 13.7, so its bound grows with k and proves nothing. At real states a change is 0.65 of what it was after 3 steps, so D is refuted only in this form. **Idea B** was not run apart; j = 1 and 4 cells are the nearest cases, and they fail.

## Test 2. Other code, without rounding

Test 1 rests on one program with 64-bit numbers. Before calling it a proof, the certificate (a, A, B and r, in whole multiples of 2⁻³⁰) is read by other code, [window_check.py](../research/INV-03/window_check.py). It shares no code with the first one and uses **only whole numbers**: every weight of the network is a whole number times a power of 2, and so is every number of the proof. So there is no rounding to argue about.

| | Written before the run |
|---|---|
| Prediction | It accepts, with an output bound within 0.01 of that of test 1 |
| It passes | All the combinations and the start accepted, **and** the three checks of the checker are rejected: the program 1.2·x(t)·x(t-1), a certificate with one rest made 1 % of its size, and a network with one weight changed by 0.5 |
| It fails | Any combination not accepted. Then test 1 is thrown away until the cause is known |
| Limit | One hour of the machine |

### Result of test 2, first run (2026-12-26): the proof is accepted, and one of our three checks was badly chosen

| | Rests, as a part of the ones allowed | Output, as a part of the limit | Accepted |
|---|---|---|---|
| **The certificate as it is** | 0.99999 | **0.45966** | **Yes**: 65,536 combinations and 256 starts, in 57 s |
| Program 1.2·x(t)·x(t-1) | 0.99999 | 1.793 | No |
| One rest made 1 % of its size | 100 | 0.460 | No |
| Weight (0, 0) of the network + 0.5 | 0.99999 | 0.45966 | **Yes, and we had written that it had to be rejected** |

**As it was written, test 2 is not passed.** The cause: that weight goes into unit 0, and unit 0 is off in all the set of the proof (its value is -0.28 at most, and -0.32 with the weight changed). So the network with the change does exactly the same there, and to accept it is right. 24 of the 64 units were never on in 50,000 sequences. The mistake was to choose a weight without looking whether it does anything.

**Second run, written before it.** The same, with the change also in the unit most used (6, on 99.99 % of the time). *Prediction:* unit 0 accepted with the same numbers, unit 6 rejected. *If unit 6 is accepted, the checker does not read the network as it should, and both tests are thrown away.*

**Result of the second run (2026-12-26): as predicted.** Unit 0 changed: accepted, with the same numbers. Unit 6 changed: rejected, a rest goes to 12.5 times its place. The certificate as it is: accepted again, 0.45966. The other two checks: rejected again. Data: [window_lag_0.json](../research/INV-03/results/window_lag_0.json), [window_lag_0_check.json](../research/INV-03/results/window_lag_0_check.json).

## End of the session: the stopping rule applies

*Lag* seed 0 is proved and false programs are refuted by the same verifier. *Two back* is not started, as the protocol says.

### What is proved

For every sequence of inputs in [-1, 1], of any length, from the real start, the output of this network with 16 numbers of memory and 64 units is at less than 0.46 × 0.15 = 0.069 of x(t)·x(t-1).

| Part | What it rests on |
|---|---|
| All the inputs of the block, all the memories of each set, the start | 65,536 + 256 combinations, read by two programs without shared code. The second one uses whole numbers only |
| From one block to every length | Lean, `near_after_steps` in [Window.lean](Theory/Window.lean) |
| The bound of a ReLU and that of a product of two inputs | Lean, `relu_band` and `product_in_cell` |
| That the code of the checker does what this page says | **Reading and tests only.** It is not proved in Lean, and nobody else has reviewed it |
| That the network is this one | The 64-bit weights of the file, with exact arithmetic. A computer that runs the network rounds, and that is not covered |

### The four aims

| Aim | State |
|---|---|
| **Extracted automatically** | **Not shown by this session:** we gave the program. *Fact from before:* [hidden.py](../research/INV-03/hidden.py) found this same program in this same network from its answers (`a next = x, output = a·x`, in `hidden_dev.json`). *Deduction:* so for this network there is a chain from the search to the proof. But that was a rehearsal, and the language of the search (degree 2) contained the law by design |
| **Causal** | *Deduction from the proof:* at any moment the memory can be replaced by the function a + A e of the last two inputs, or by any other of its set, and the output stays within 0.15 for ever. Only between steps, not inside a step |
| **Independent** | The program is a product and one number kept. It runs without the network |
| **Verified** | Yes, in one network, with the table above |

### What was learned

- **Principle.** The size of the memory was not the obstacle. A set has to be written in the coordinates in which the system forgets. Here they are the last inputs. With the axes of the network it does not close, with the same cells.
- **What did the work** (fact, by taking parts away): the straight function in each cell (without it, 16 cells do not close and 32 leave 2 % of room), and the same symbol for the input in the network and in the program (without it, 1.87 of the limit instead of 0.46).
- **Not expected.** The set does not depend on the program. It says what the network keeps of its past, and only at the end is a program compared with it. *Hypothesis:* one certificate serves for every program of the same window, and a program could be read from the certificate itself.
- **Link.** It is the finite window of a filter with fading memory, with the tail bounded for all the memories of a set. It also agrees with what Xie and Alanwar say of intervals: the kind of set has to match the recurrence.

### What it does not say

- **How often it works.** One network, the easiest law, chosen because it closed at real pairs. Nothing here is an evaluation.
- **That it serves for laws that forget slowly.** The work is cells^(j + k): 16⁴ here. *Average* halves its past at each step, and would need a long window. There the coordinates should be the variables of the program. This is the first place where we expect it to break.
- **Novelty.** We looked for one session, some works only by their abstract. Reachable sets with zonotopes, windows and induction are known. What we did not find is the proof of a program with real numbers for a trained recurrent network and every length; "not found" is not "new".

### The next smallest test (not started, not approved)

*Two back* seed 0, with j = 2 and k = 4 as the owner asked (16⁶ = 16.8 million combinations with the same cells, 256 times more: some 5 to 10 minutes of the same machine for each turn, estimated from *lag* with 32 cells), or j = 3 and k = 2 or 3. **It would refute the idea as a method** if *two back*, which also forgets everything after a few inputs, does not close with any of them.

### Costs and commands

One machine of 16 cores for less than one hour, about one dollar by the list price (estimated, not read from the bill), and deleted.

```
cd research/INV-03
python window.py '{"keep": "window_lag_0.json"}' '{"q": 1.2}' '{"q": -1.0}' '{"straight": false}' '{"apart": true}'
python window_check.py results/window_lag_0.json        # Linux: it uses fork
cd ../../theory && lake build
```
