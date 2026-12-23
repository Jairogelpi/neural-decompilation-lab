# INV-03, step 1 · Can the step of a trained network be proved? Design

**Status:** 2026-12-23. Design only. **Nothing has been trained or run.** It replaces step 1 of [README.md](README.md), section 7.

**Question.** We take ordinary recurrent networks, trained from zero. Can we get a short program from each one and prove that the network follows it for sequences of any length?

**Why now.** With networks built by hand the check accepted 12 of 12 true programs and 0 of 40 false ones. But it used directions of the state that depend on one hidden unit only, and our way of building gives them. Trained networks may not have them.

## 1. Networks

One step is h′ = V·relu(W·(h, x) + b) + c. The output is an affine function of h. The first state is s₀·u, with s₀ between −1 and 1 and u learned.

| Arm | State values | Hidden units | What it tests |
|---|---|---|---|
| **A. No spare room** | 1 | 64 | Room equal to demand: the state can hold little more than the answer |
| **B. Spare room, narrow** | 16 | 16 | The special directions should exist (deduction) |
| **C. Spare room, wide** | 16 | 64 | They should not exist. **This is the case that matters** |

- **Tasks**, both with one real number to remember: average s/2 + x/2, with \|x\| ≤ 1, and product s·x, with \|x\| ≤ 0.5. Both fade with ρ = 0.5. Step 0 used 0.8 in the product; there the final bound would be too large to be useful.
- **Training:** sequences of 10 steps, squared error at every step, Adam. No weight decay, no noise and no help towards a simple state.
- **Numbers:** 2 tasks × 3 arms × 5 seeds = **30 networks**. Before them, 1 other seed for each case (6 networks) for development.

## 2. What is done with each network

1. **Is it good enough?** Largest output error at most 0.025 on 10,000 new sequences of 10 steps. If not, it is reported and does not go on.
2. **Find the program.** Only from the answers of the network: pairs (output, next input) → next output. Sums of at most 3 of the terms 1, s, x, s², s·x, x², coefficients rounded to 0.01. The one with fewest terms and largest error at most 0.05 is kept; between equals, the one with least error. The method is not told the task.
3. **Prove.** The check of [several_steps.py](several_steps.py) with η = η′ = 0.05, and at most 25 minutes. The value of ρ is computed from the program found, on the whole box, and must be below 1.
4. **Try to break it.** For each proof: a search for the worst state in the box, and 1,000 sequences of 1,000 steps. One value above the proved bound means an error in our tools, and everything stops.

**What a proof would say.** With ρ = 0.5, network and program never differ by more than 0.05 + 0.05/(1 − 0.5) = **0.15**, for every length. Outputs go from −1 to 1, so this is a rough bound.

## 3. Rivals and controls

| | Why |
|---|---|
| **Answers only:** the same program, tested on 10, 100 and 1,000 steps | It gives the same program, by design. The inside is used only to prove |
| **Unrolling:** the verifier on the whole network repeated 2, 4 and 8 times, against the program, with the same time | If it is enough for the lengths that matter, the proof by states adds little |
| **Wrong programs:** the one found with a coefficient changed by 0.3, and the one of the other task | Must never be certified |
| **Special directions removed** from the check, in arm B | Says whether B works only because of them |

An untrained network is **not** a control here. It may follow a simple program, and then a proof about it would be right.

## 4. How a refusal is read

| What happens | Meaning |
|---|---|
| The network leaves the program on sequences of 1,000 steps | The refusal is **right**: it only learned the short lengths |
| It follows it, and the verifier finds a counterexample inside the box | The box includes states that no sequence visits, or the reading is bad. **Not decided** |
| It follows it, and the time runs out | Limit of the verifier |
| No box is found | Limit of our search, or the spare memory does not fade |

These are counted apart. None of them turns a refusal into a success.

## 5. Criteria, fixed now

Percentages are over the networks good enough in point 1. An arm with fewer than 8 of 10 good networks **says nothing**.

| Result | Decision |
|---|---|
| Any wrong program certified, or any proof broken | Stop. Find the error before anything else |
| Arm C: at least half proved, and at least 2 of the product | The hypothesis holds here. Design step 2: new tasks made at random |
| C fails, B reaches at least half | It works only in narrow networks. Written as a limit. No step 2 |
| B and C fail, A reaches at least half | It works only without spare room. Written as a limit. No step 2 |
| A fails too | Stop this way of proving trained networks |

**Predictions.** A: at least 8 of 10. B: at least half, and fewer without the special directions. C: most of the average, and **fewer than 2 of the product, so we expect the main criterion to fail**. The reason is step 0: without those directions, the product with 16 values was proved in 0 of 5.

**Development** may change only the training (steps, learning rate, batch), looking only at the output error, and errors of code. If a case does not reach 0.025, the design is changed and written again before the 30 networks. The check, η, the terms and these criteria do not change after seeing a proof succeed or fail.

## 6. Limits, known before starting

- **The output shows the state.** In both tasks what has to be remembered is what is answered. Finding the program is easy, and this says nothing about hidden states that must be discovered. That needs a task whose output is not its state, and belongs to step 2.
- **The terms include both true programs.** It tests the proof, not the discovery of new operations.
- **Two tasks and one kind of cell.** Nothing about gated cells or transformers.
- **What happens inside a step stays unknown.** The proof is about the state between steps.
- Rounding in the composition of the network (about 1e-15) is not covered.

## 7. Cost

All on Modal, one core for each network, at most 25 minutes for each main proof. The checks of point 3 have the same limit each. New code: training, the search of the program, and a version of the check that takes a trained network and its program.
