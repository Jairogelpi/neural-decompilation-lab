# INV-03, step 1 · Can the step of a trained network be proved? Design

**Status:** 2026-12-23. Design, and training of the 6 development networks (section 8): 5 were good enough and 1 was not. **Arm B was changed** from 16 state values and 16 hidden units to 32 and 32, and its 2 new networks are good enough. The proof was rehearsed on the development networks (section 9): **it works without spare room and fails with it**, because of the shape of the region of states. **The 30 networks have not been trained, and should not be with the present check.** It replaces step 1 of [README.md](README.md), section 7.

**Question.** We take ordinary recurrent networks, trained from zero. Can we get a short program from each one and prove that the network follows it for sequences of any length?

**Why now.** With networks built by hand the check accepted 12 of 12 true programs and 0 of 40 false ones. But it used directions of the state that depend on one hidden unit only, and our way of building gives them. Trained networks may not have them.

## 1. Networks

One step is h′ = V·relu(W·(h, x) + b) + c. The output is an affine function of h. The first state is s₀·u, with s₀ between −1 and 1 and u learned.

| Arm | State values | Hidden units | What it tests |
|---|---|---|---|
| **A. No spare room** | 1 | 64 | Room equal to demand: the state can hold little more than the answer |
| **B. Spare room, narrow** | 32 | 32 | The special directions should exist (deduction) |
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

## 8. Development: training only

[trained.py](trained.py), numbers in [trained_dev.json](results/trained_dev.json). Only the output error was looked at. Largest error on 10,000 new sequences of 10 steps; it must be at most 0.025. Always 256 sequences per step of training and the same seed for each case.

| Training | Average A | Average B | Average C | Product A | Product B | Product C |
|---|---|---|---|---|---|---|
| 20,000 steps, rate 0.003 (first) | **1.022** | 0.005 | 0.006 | 0.017 | **0.046** | 0.015 |
| 20,000, rate 0.01 | 0.001 | 0.004 | 0.004 | 0.013 | **0.038** | 0.016 |
| 60,000, rate 0.01 | 0.000 | 0.000 | 0.000 | 0.009 | **0.036** | 0.007 |
| 60,000, rate 0.003, best of 5 starts | 0.001 | 0.000 | 0.002 | 0.009 | **0.027** | 0.012 |
| 60,000, rate 0.01, best of 5 starts | 0.000 | 0.000 | 0.000 | 0.005 | **0.035** | 0.008 |

- **Average A, first training:** it got stuck. With one number of state, the first weights of the entry and of the output had opposite signs, and to change one it must go through zero.
- **Product B** never reaches 0.025. With 64 hidden units the same task does, so 16 units are too few for this training. By our estimate 16 units could reach about 0.014 if placed by hand, so it is not proved impossible.

**Chosen training:** the last row. The 5 starts are trained for 2,000 steps, and the one with least output error goes on. The design did not list this among what development could change, so it is said here. It never looks at the state or at a proof.

**Change made before the 30 networks:** arm B has **32 state values and 32 hidden units**. In the table above, B is still 16 and 16. The change keeps what B is for: no more hidden units than state values. Arms A and C, the limit of 0.025 and all the criteria stay the same. B will then have more state values than C, which makes its proof harder and not easier. 

**The 2 new networks** ([trained_dev_b.json](results/trained_dev_b.json)), with the chosen training: average 0.000, product **0.016**. Both are good enough. So the three arms have a training that works, seen with one seed for each case. In the evaluation some network may still fail.

## 9. Rehearsal of the proof on the development networks

[prove.py](prove.py), numbers in [prove_dev.json](results/prove_dev.json). 8 networks: the six of the final design and the first arm B (16 and 16, here **B16**), kept as a control with the same number of state values as C. Its product is not good enough (0.035). One seed for each case. **This is development, not a result of the evaluation.**

| Network | Program found | Proved for every length | Largest distance to the program in 1,000 steps | Unrolling proves 2 / 4 / 8 steps |
|---|---|---|---|---|
| Average A | s/2 + x/2 | **yes** | 0.000 | yes / yes / no answer |
| Average B16 | s/2 + x/2 | no | 0.000 | yes / yes / no answer |
| Average B | s/2 + x/2 | no | 0.000 | yes / yes / no answer |
| Average C | s/2 + x/2 | no | 0.000 | yes / no answer / no answer |
| Product A | s·x | **yes** | 0.004 | yes / yes / yes |
| Product B16 | s·x | no | 0.024 | yes / yes / no answer |
| Product B | s·x | no | 0.014 | yes / yes / yes |
| Product C | s·x | no | 0.005 | yes / yes / no answer |

- **Finding the program works**: 8 of 8, only from answers. It was expected to be easy.
- **Wrong programs:** 0 of 16 certified. The two proofs were attacked and not broken.
- **The six refusals are failures of the check.** The networks do follow the program in all the long sequences tried. The refusals take seconds: no lack of time.
- **The prediction for B was wrong.** We expected at least half. The special directions exist there (all 16 and all 32), but they do not help.

### Where it fails

[geometry.py](geometry.py), numbers in [geometry.json](results/geometry.json). All these values come from a search, so the true ones may be larger. They prove nothing.

| | Error of one step |
|---|---|
| Worst found on real sequences | at most **0.003** in the 8 networks |
| Best of the boxes used until now, in the 6 networks with spare room | from 0.05 to 0.8 |
| Box with one coordinate for each hidden unit, same 6 | from 0.04 to 0.75 |

- **Reading:** good. On real sequences the output works as the state.
- **Region:** this is what fails. The boxes contain states that no sequence produces, and there the network does something else. After one step some of those states end up hundreds of times outside.
- **Verifier:** in these refusals it was never the limit. When unrolling 8 steps it was, in 5 of 8 networks.

**One coordinate for each hidden unit.** After the first step every state is c + z·V, with z ≥ 0 the values of the hidden units. A box for z is a region adapted to the network, taken from the weights, and it exists for any width. It lowers the error of one step in 5 of the 6 (not in Product B16), but it is not enough for the product.

**Comparing several steps at once** (claim 5 of [README.md](README.md)). From that same box, largest difference found between network and program:

| Steps at once | Average B16 | Average B | Average C | Product B16 | Product B | Product C |
|---|---|---|---|---|---|---|
| 1 | 0.040 | 0.040 | 0.075 | 0.749 | 0.325 | 0.410 |
| 4 | 0.006 | 0.012 | 0.011 | 0.147 | 0.051 | 0.076 |
| 8 | 0.001 | 0.002 | 0.001 | 0.013 | 0.004 | 0.007 |

The impossible states are forgotten after a few steps, and with them the difference. In 5 of the 6 the box also comes back after 8 steps, as far as was seen; in Average C it has to be made larger.

**What may still stop it:** the verifier. It would have to prove 4 or 8 steps from a box with 16 to 64 coordinates. Unrolling is an easier question, with one coordinate for the state, and with 8 steps it already gave no answer in 5 of 8.

**Proposed next step, not done:** a check with the box of hidden units and claim 5, developed on these 8 networks, with the same bound of 0.15 and the same wrong programs. Then it is frozen, and only then come the 30 networks. The predictions of section 5 were written for the present check. They stay as they are, and new ones have to be written before the evaluation.

**Still pending:** rounding when the network is composed is not covered by the certificate, so it is not yet a complete formal proof.
