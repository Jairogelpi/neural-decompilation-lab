# INV-03 · Programs with modes: design of a pilot

**Status:** 2026-12-25. Run; the results are in sections 8, 10, 12 and 14. **One network trained with the sequences that break it is proved, of 9 that pass the attack; a second one is proved with a change made after seeing the results (section 14).** Before that training: **Step 3 passes in 3 of the 4 good networks, not in all. No trained network is proved, and 2 of the 4 good ones do not follow the law: short sequences show it (section 10).** The criteria of section 5 were written before any network was trained and have not changed. An outside review of `0f4bc71` proposed this direction and the law of section 3. It is development: whatever comes out, it is not an evaluation.

## 1. Question

Can a recurrent network learn a law with modes without being told, and can we read from it, automatically, a program with **modes, their changes and the equations of each mode**?

Until now our programs are z′ = f(z, x), with f of degree 2. Here they are q′ = T(q, x) and z′ = f(q, z, x), with q one of a few separate values. In this pilot T does not depend on z. That is a limit of the pilot, and the method measures if it holds (`agree`).

## 2. Two things before starting

**Errors that depend on how much is forgotten.** The review proposes: if δₜ ≤ K(1 − λₜ), then the error never passes K. It is right, and it is the same as saying that λₜK + δₜ ≤ K at every step, that is, **that a step never leaves the ball of size K**.

- **Our verifier already asks for that and not for more.** It takes each point (state, input, rest) and looks at contraction and error together ([whole.py](whole.py), `Question.bound`). Only claim 13, which is on paper, bounds them apart. So this condition cannot by itself prove a network that the verifier rejects.
- With a fixed λ the two bounds are the same: with λ = 0.95, K = 0.1 needs δ = 0.005, and δ/(1 − λ) is then 0.1 too. The 0.2 of the review is for δ = 0.01.
- A step with λ = 1 needs δ = 0. A trained network that keeps a real number will not give it.

**What would be wider than the verifier: a size that changes with the state.**

**Claim 20.** The program has states s = (q, z) in a set S, with q in a finite set; s′ = f(s, x) and output g(s, x). E gives a memory for each s, and D(s) is a set of rests **for each s**. Suppose that S has the first state and is closed under f, that the first memory is in E(first) + D(first), and that for every s in S, every allowed x and every d in D(s):

1. F(E(s) + d, x) is in E(s′) + D(s′);
2. the output of the network from E(s) + d differs from g(s, x) by at most ε.

Then the outputs differ by at most ε at every time.
*Proof.* By induction the memory at each time is in E(s) + D(s), with s the state of the program. Then 2 gives the bound. ∎

- With balls of size K(s), condition 1 follows from **λ(s, x)·K(s) + δ(s, x) ≤ K(s′)**. The condition of the review is the case where K is the same everywhere. With K(s), a step may even enlarge the error, if it arrives at a state where there is room for more.
- It serves for modes without changes: one map E and one box for each mode. The regions of two modes do not have to be apart, against what we wrote in LIMITS.md, section 11.
- It is an ordinary simulation relation. **Not new.** Our verifier uses one D for all the states, so there is something to gain, and we do not know how much.

**Modes need inputs with a gap.** Suppose that at an input x₀ the program jumps: just before and just after, the same later inputs give outputs that differ by J. A ReLU network is continuous, so **its largest error is at least J/2**, whatever its size.
*Proof.* Its two outputs are as near as we want, and those of the program are J apart. ∎
In our law the network can be at z = 1.6 when x crosses 0.8, and the next outputs are 1.6 apart: the error is at least about 0.8. So a proof with ε = 0.15 is **impossible** if all the inputs are allowed, and the gap is not a convenience.

## 3. The law

z′ = z/2 + x in mode 0, z′ = −z/2 + x in mode 1. The output is z′. After the step, x > 0.8 leads to mode 1 and x < −0.8 to mode 0; any other x keeps the mode. It starts with z = 0 in mode 0. Allowed inputs: |x| ≤ 0.7 or |x| ≥ 0.9. Control: the same without a gap.

**A network can be this law exactly**, for every length: 6 units and 2 numbers of memory ([hybrid.py](hybrid.py), `by_hand`). Two of the units put the mode back at exactly 0 or 1, also if it had a small error. So if training fails, it is the training and not the limit of what can be represented.

## 4. How the program is read

Only with the first memory, one step and the output. It is not told the law, the number of modes or where they change. It knows the allowed inputs, and **the gaps are a hint** of where something may change.

1. **Modes = what is still separate after a long wait.** From 300 memories, repeat the same input 300 times. What fades is gone. The answers to later inputs that are left are put into groups. The input that leaves most groups is used to name the mode of any memory. If the groups are wide or near, the answer is "no separate values" and it stops.
2. **Changes.** For each mode and each input of a grid: in which mode does it end?
3. **Equations.** Inside each mode, with inputs that keep it, the network is one more system without modes, and the method of [HIDDEN.md](HIDDEN.md) is used as it is. For the other inputs, a law of degree 2 from the variables of one mode to those of the next.
4. The program then runs alone.

To look for the points where a recurrent network stays still is a known technique. What we would test is the whole path up to a program that runs alone.

**It cannot find** modes that change by themselves (a counter: it would take each phase for a mode), changes that depend on z, or modes that no constant input keeps apart.

## 5. Runs and criteria

| Step | What | Criterion | If it fails |
|---|---|---|---|
| 1 | Tests, and four networks by hand: two modes; the same mixed with unused memory; one mode; one that fades very slowly | Modes 2, 2, 1 and "no separate values". Table right. Program within 0.1 in 1,000 steps where there is one | Repair the method. Nothing is trained |
| 2 | Train 12 networks: with and without gap, 2 and 4 numbers of memory, seeds 0 to 2 | At least one with gap is good (largest error 0.05 in 10,000 sequences of 10 steps) | The network does not learn it like this: study the training, do not touch the method |
| 3 | Read the program of each one | In the good ones with gap: 2 modes, table right, one variable in each mode, within 0.1 in 1,000 steps | Look for the cause and write it |
| 4 | The method without modes, in the same networks | It must fail (more than 0.1). **If it works, this law does not need modes** and the pilot shows nothing | Choose another law |

**What we expect:** without a gap no network is good. With a gap, the doubt is step 2: 10 steps of training may not be enough for the network to hold the mode for 1,000, and we measure it apart (`error_1000`).

**Cost (estimate):** training took 2 to 4 minutes of one core for each network of this size, so under 1 core-hour for the 12. The rest, minutes.

**Then, and only if step 3 passes:** the verifier with claim 20, and wrong programs as controls (modes exchanged, a change missing, a wrong coefficient). There is no proof in this pilot.

## 6. Product C first

[kept.py](kept.py) does what LIMITS.md asks in sections 10 and 11, in one network that already exists:

- **From the weights:** units that switch, the largest K of claim 18, and for each number of directions left out, how much they push the rest (never less than the true push; and the largest push seen, never more).
- **In runs of 1,000 steps:** if what stays grows, how much it moves the output, and if it is one value, several separate ones or any value.
- **Controls:** the same network with one more number in its memory that fades, stays, grows, or touches the output a little. K has to gain one direction in the first three and none in the last.

**Read like this, decided before looking:** we call a set of directions *nearly free* if push × size / memory ≤ 0.05. If there is none and K is empty, "first remove, then extract" is discarded for this network. The directions are chosen by what the outputs see on average, so there may be better ones that we do not find. Units are "always on" only in the runs, which is not a proof.

## 7. Where it runs

On one machine of Google Cloud ([vm.sh](../INV-02/vm.sh)). It uses the same jobs as Modal, brings the results back and deletes the machine; the machine also deletes itself after a time limit.

## 8. Results

2026-12-24, on Google Cloud: 43 core-minutes of training and 20 of reading. [Training](results/hybrid_train.json), [reading](results/hybrid.json), [cause](results/hybrid_why.json), [Product C](results/kept.json).

| Step | Result | Criterion |
|---|---|---|
| 1. Four networks by hand | Modes 2, 2, 1 and "no separate values"; tables right; programs equal to the networks up to rounding | Passes |
| 2. Training | With gap, 4 of 6 good. Without gap, 0 of 6, with errors from 1.09 to 1.21 (section 2 says at least about 0.8) | Passes |
| 3. Reading the 4 good ones | All with 2 modes. **3 give the right program**, one variable in each mode, within 0.025, 0.043 and 0.077 of the network in 1,000 steps. The other (memory 4, seed 0) gives no equations for mode 1 | **3 of 4** |
| 4. The method without modes | Finds nothing in any of the 12 | Passes |

The three programs are the law of section 3, with the coefficients right to two decimals, for another scale of z.

**The network that failed does not keep its mode.** Its equation for mode 1 is right in one step (0.001) and 0.75 away in 50 steps. So we asked, after seeing this, if a network forgets its mode when no large input reminds it ([hybrid_why.py](hybrid_why.py): 1,000 sequences of 1,000 small inputs in a row, half of them started in each mode; the first 5 are not counted).

| Network with gap | Good | Program | Sequences that lose the mode, inputs often at ±0.7 | Largest distance from network to program |
|---|---|---|---|---|
| Memory 2, seed 1 | yes | yes | 0 | 0.034 |
| Memory 4, seed 1 | yes | yes | 0 | 0.0005 |
| Memory 4, seed 2 | yes | yes | 0 | 0.010 |
| **Memory 4, seed 0** | **yes** | no | **mode 1: 0.4 % in 200 steps, 5.8 % in 1,000** | |
| Memory 2, seed 0 | no | no | 0.6 % and 0.4 % in 1,000 | |
| Memory 2, seed 2 | no | no | all | |

- **Our measure of a good network was blind to this.** It has 3 large inputs of every 10, and they put the mode back. That network is good by the criterion (0.045, and 0.047 in 1,000 steps) and it is not the law.
- **The method did not give a program for a network that does not follow one.** This is one case, and we did not know it before.
- Not shown: that the 0.75 of the method is this same event. It starts from another memory, and there the loss came in fewer than 50 steps; here the first is after more than 130.
- With uniform small inputs that network never lost the mode. What moves it is many inputs at the limit.
- **Corrected by section 10:** memory 2, seed 1 also loses its mode, with a sequence of 13 inputs that these runs did not contain.
- "0 sequences" is not a proof. To keep the mode for every length is what claim 20 would have to prove, with one box for each mode.

**What follows.** Step 3 asks for all the good networks, so by section 5 the verifier does not start by itself: it is a decision. For it there are three networks that may be provable (two, after section 10) and one that must be rejected, which is a better control than the wrong programs that we had planned. For the next training, the measure of a good network needs long stretches without large inputs, fixed before.

**Product C** ([kept.py](kept.py)). What stays does not stay: from the state of the program, the difference in the memory is 15 % after 16 steps, 3 % after 50 and 0 after 200 and 1,000. The output moves at most 0.002. Five long futures leave one value each. No direction is free from the weights (K is empty), and no set is nearly free: the best has 0.097, over 0.05. So **"first remove, then extract" is discarded for this network**, with the directions that we tried and with a bound that is never less than the true push. The four controls came out as expected.

## 9. The proof, with one box for each mode (design)

**Status:** written after section 8 and **before giving any trained network to this verifier**. Only the network by hand was used to write it. Section 5 asked for all the good networks to be read before this step, and 3 of 4 were; to go on was decided by the person in charge of the project, knowing it.

**Claim 21** (claim 20 with k steps). S is a set of states s = (q, z) with the first state, closed under one step of the program. For each s, E(s) is a memory and D(s) a set of rests. Suppose that:

1. for s in S, d in D(s) and any k allowed inputs, after k steps from E(s) + d the memory is in E(s″) + D(s″), with s″ the state of the program after them, and the last outputs differ by at most ε;
2. from the real start, the same after 1, …, k steps, and the first memory is in E(first) + D(first).

Then the outputs differ by at most ε at every time.
*Proof.* By 2 the memory is in E(s) + D(s) at the times 0, …, k. By 1, if it is at time t, it is at t + k, and the outputs at t + k differ by at most ε. ∎

It is claim 9 with the state (q, z) in place of z. **Nothing new in the mathematics.**

**How** ([modes.py](modes.py)): D(q, z) is a box that depends on q and not on z, in coordinates that also depend on q. Each of the ways of k steps (mode, k intervals of inputs) is one question for the search of [whole.py](whole.py), whose bounds are used as they are. The boxes start from what is seen in sequences, half of them with long stretches without large inputs, and grow until what comes back fills 0.7 of them. S is a set of cells for each mode, closed for every allowed input. Limits: one variable in each mode, and rounding is a margin of 1e-9 and not a proof.

**What is tried:** degree of E 1 and 2, k = 1 and 2, 10 minutes each, ε = 0.15 as always.

| | Networks | What must happen |
|---|---|---|
| Right programs | The 3 that gave a program, and the one by hand | |
| **The network that loses its mode** (memory 4, seed 0) | With the program of memory 4, seed 1: the right law, that this network does not follow | **Not accepted**, in any of the 4 tries |
| Wrong programs, straight to the search | Of each of the 3: equations of the modes exchanged; a change of mode missing; a wrong coefficient | **0 of 9 accepted** |

- **Success:** a complete proof in at least one of the 3, and nothing accepted that must not be.
- **Failure:** no proof in any of the 3. Then we look for the cause.
- **Invalid:** something accepted that must not be, or a finished proof broken by the attack (points without bounds, and 600 real runs of 5,000 steps).

## 10. Results of the proof: FAILURE by the criteria of section 9, and two causes

2026-12-24. [Version 1](results/modes_version_1.json), [attack](results/modes_attack.json).

| | Result |
|---|---|
| Right programs, trained networks | **0 of 3 proved**, in 12 tries. All stop before the search, because the conditions already fail at real points of the box |
| Right program, network by hand | Proved |
| The network that loses its mode | Not accepted in any of 4 tries |
| Wrong programs | 0 of 9 accepted, a counterexample in each |

**Cause 1, our box. A mode is one side of a threshold, not a point with something around it.** In memory 2, seed 1, the coordinate that keeps the mode goes from -1.92 to 0.16 in mode 0 and from 0.72 to 2.07 in mode 1, and the output moves less than 0.02 by it. The box was symmetric around the mean and its axes mixed this coordinate with the output, so its corners were in the other mode. In version 2 one axis is the output, the next ones go from mode to mode, and the limits are not symmetric. With degree 1 and k = 1, the only case tried, it still does not prove any of the three. The region that real sequences visit is slanted, not a rectangle: how far the coordinate can go depends on z.

**Cause 2, the network. One of the three cannot be proved, because it is false.** A map of the plane (z, coordinate of the mode) left no safe region in memory 2, seed 1. Led by it, the real network reached an error of 0.9. So we wrote an attack for any network ([modes_attack.py](modes_attack.py)): 6,000 sequences of 24 allowed inputs that evolve for 120 rounds, 8 attempts, and the best one calculated again in fractions.

| Network | Attempts over 0.15 | Largest error, at random | Largest error, evolved | Shortest sequence |
|---|---|---:|---:|---|
| By hand | 0 of 8 | 0.000 | 0.000 | |
| Memory 2, seed 1 (gave a program) | **4 of 8** | 0.047 | **0.99** | 13 inputs: 1, -1, 1, -1, 0.7, 0.9, -0.7 (six times), 0.6 |
| Memory 4, seed 0 (gave none) | **8 of 8** | 0.068 | **0.96** | 10 inputs: 0.9, -0.7, 0.7, 0.7, -0.7, -0.7, 0.7, 0.7, -0.7, -0.7 |
| Memory 4, seed 1 (gave a program) | 0 of 8 | 0.052 | 0.111 | |
| Memory 4, seed 2 (gave a program) | 0 of 8 | 0.097 | 0.120 | |

- **The measure "largest error in 10,000 random sequences" said good (0.013) of a network that can be 0.99 away.** For a network with modes the error is not gradual: either the mode is kept or it is lost.
- **The method of extraction does not protect from this.** It gave the right law for a network that does not always follow it. What we wrote in section 8, that it gives no program for a network that does not follow one, is false in general.
- Two networks resist, near the limit of 0.15. **To resist is not a proof**: 4 of the 8 attempts also failed to break memory 2, seed 1.

**What follows.** (a) For the two that resist: a region made of cells in (z, coordinate of the mode), in place of a box. (b) For training: these sequences among the examples, and the attack as part of the measure of a good network, fixed before training.

## 11. A region of cells in place of a box (design)

**Status:** written before giving any trained network to the final version. An earlier version, with cells only in z and m, was tried for one or two minutes on the two networks below, and its bounds grew without end. This design comes from there: it is development on these networks.

**Which networks.** The two that resist the attack: memory 4, seeds 1 and 2.

**Claim 21 with k = 1 and any D(s).** Nothing in it asks for a box. Here S and D are given by a list of cells of (mode, z, m, e): m is the coordinate that keeps the mode and e the others, except the one of the output, o. Each cell has its own limits for z, m, e and o. From the real start we add every cell that one step can touch with any allowed input. When nothing new appears, the region is closed and conditions 1 and 2 hold, and **the largest difference of the outputs in it is the ε that is proved**. It is reachability with cells, a known technique.

**Two parts** ([cells.py](cells.py)). `close` looks for the region with quick bounds and does not have to be trusted. `verify` only reads the region and calculates everything again with the arithmetic of [checker.py](checker.py). So this proof **covers its rounding**, and also an error of 1e-12 in each number at each step of a run (claim 10), if `run_error` is below that. What is not covered: that the file itself is right.

| | Must happen |
|---|---|
| **Success** | At least one of the two networks: closed region, verified, ε ≤ 0.15 |
| **Half** | Closed and verified with a larger ε, below 0.5. It proves that the network never loses its mode (a lost mode is an error of about 0.9), but not our limit |
| **Failure** | No region closed in 700 seconds with 4 cores (250 for what must not be accepted), in 2 tries for each network |
| **Invalid** | Anything accepted among: the network that loses its mode, the one broken by the attack, the 3 wrong programs of the two networks and of the one by hand |

## 12. Results of the cells: FAILURE by the criteria of section 11

2026-12-24. [Results](results/cells.json).

| | Result |
|---|---|
| **Memory 4, seeds 1 and 2, right program** | **0 of 2 closed**, in 2 tries each. In 9 rounds the bound of the error passes 0.5, or the region leaves the grid |
| Network by hand, right program | **Proved**, ε = 0.0043, in 4 s: 144 cells. Rounding covered, and also the error of a run (8e-13, below the 1e-12 allowed) |
| Network by hand, a wrong coefficient | The region closes with ε = 0.27: not accepted at 0.15. It is a true bound of a wrong program |
| The other 8 wrong programs | Not accepted. In 6 the outputs separate at the second round; the 2 with a wrong coefficient ran out of time |
| The network broken by the attack, and the one that loses its mode | Not accepted: the outputs separate, and time over |

Nothing was accepted that must not be.

**How it fails.** The bound of the error, round by round, in the first try:

| Round | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| Memory 4, seed 1 | 0.007 | 0.010 | 0.027 | 0.067 | 0.134 | 0.261 |
| Memory 4, seed 2 | 0.004 | 0.016 | 0.043 | 0.098 | 0.113 | 0.224 |

From round 4 it grows at almost every round, up to twice. The regions had from 34,000 to 145,000 cells; a sample of 1.2 million real states filled from 6,000 to 9,400 of about the same size (measured on a laptop, not saved). So most of the cells are combinations that we have never seen, and from some of them the network does fail. Cells of 0.035 in place of 0.05 for m did not change this.

**What we do not know:** if smaller cells would be enough, or if one of the two networks also has a sequence that breaks it and that the attack did not find. The failure does not decide between them.

**What we think, not shown:** the reason is the little room that these networks have. The attack takes them to 0.11 and 0.12, and the limit is 0.15. A proof has to pay its own slack inside the 0.03 or 0.04 that are left. The network by hand, that puts the mode back at exactly 0 or 1 at each step, is proved in 4 seconds with the same code. If this is right, the obstacle is how the network keeps its mode and not the size of the verifier.

**What would decide it.** Train with the sequences of the attack among the examples, and choose the networks by the attack, with a limit fixed before (for example 0.05). If the ones that pass are proved, the cause was the room. If they are not, it is the method.

## 13. Networks trained with what breaks them (design)

**Status:** written before any of this training. Same law, same inputs with a gap, same size (64 hidden units).

**Question.** Did the proof of section 12 fail because those networks had little room, or because of the method?

**Training** ([sturdy.py](sturdy.py)). 14 rounds. In each one, 4,000 steps, with half of the examples ordinary and half sequences that broke the network before; then a short attack (that of section 10) finds new ones. Sequences of 24 inputs in place of 10. **To train against attacks is a known technique.** 16 networks: 2 and 4 numbers of memory, seeds 10 to 17, not used before.

**A network passes** if its largest error is at most **0.05**, three times less than the limit of the proof, in: 10,000 random sequences of 10 inputs; 1,000 of 1,000 inputs; and 8 full attacks with other random numbers, 4 with 24 inputs and 4 with 48. Those that do not pass are counted and not used.

**Then**, in the ones that pass: read the program (section 4, unchanged), and prove it with the cells of section 11, whose code and limit (0.15) stay the same. Only the size of the cells and the time can change.

| Outcome | What it says |
|---|---|
| One or more pass, and at least one is proved | **Success.** The room was the cause, and there is a first proof of a program with modes read from a trained network |
| Two or more pass, and none is proved | The room was not enough: the method is the obstacle |
| Fewer than two pass, and none is proved | It does not decide. Look at the training |

It is still development: one law, chosen by us, and the verifier was written looking at earlier networks of it.

## 14. Results of the training with what breaks them: SUCCESS by the criteria of section 13, in 1 of 9 networks

2026-12-25. [Training](results/sturdy_train.json), [attack and programs](results/sturdy.json), [proofs](results/sturdy_proof.json).

**Attack and program.** 9 of the 16 networks pass: 2 of the 8 with 2 numbers of memory (seeds 14 and 17) and 7 of the 8 with 4 (all but seed 13, with 0.053). The method reads the right program in the 9.

**Proof**, with limit 0.15:

| Network | Attack | Result |
|---|---:|---|
| **Memory 2, seed 17** | 0.003 | **Proved**, with the three sizes of cell: ε = 0.107, 0.066 and 0.047. Error of a run 8.0e-13, below the 1e-12 allowed |
| Memory 4, seed 15 | 0.004 | **Not proved.** With small cells the region closes and is verified with 0.108, but the error of a run can be 1.12e-12, above the 1e-12 allowed |
| Memory 4, seed 17 | 0.007 | Not proved. With small cells it closes with 0.1523, above the limit. The error of a run, 1.18e-12, is also above |
| Memory 4, seed 10 | 0.006 | Not closed. With small cells, time over |
| Memory 2, seed 14 | 0.032 | Not closed with any of the three sizes: the outputs separate |
| Memory 4, seeds 11, 12, 14 and 16 | 0.024 to 0.048 | Not closed with normal cells. Small cells were not tried |

**What must not be accepted.** The 3 wrong programs of each of the two networks with 2 numbers, and the 6 networks that the attack breaks: none accepted. One wrong coefficient closes with 0.316, a true bound above the limit. We did not try wrong programs in the networks with 4 numbers.

**Real runs.** 600 runs of 5,000 steps for each closed region: none passes its bound. In the network proved the largest error is 0.0005.

**What it says.** There is a proof, for every length and every allowed input, that a program with modes read from a trained network stays within 0.047 of it. It covers rounding. It is one network and one law.

**What it does not say.** That room was the only cause. With 4 numbers, the two regions that close are among the three networks with the smallest attack, but those three are also the only ones where small cells were tried. Seven of the 9 have no closed region or a bound above the limit: we do not know if they need smaller cells or if they have a failure that the attack did not find.

**Changes after the design.** A first run was lost: one control did not end and the hour finished with nothing saved. After it we corrected how the work is shared among processes and a grid that left out the start of one network (memory 4, seed 14), and added the small cells for the three networks with 4 numbers and attack below 0.01. The proofs of memory 2, seed 17, gave the same numbers in both runs.

**Outside the design: memory 4, seed 15, once more.** [Result](results/sturdy_again.json). We raised the error of a run that the proof allows, ETA in [cells.py](cells.py), from 1e-12 to 2e-12, **after seeing that this network failed only for that**. Section 13 says that only the size of the cells and the time can change, so this does not count there: the result of the design is still 1 of 9. With it the network is **proved**, ε = 0.1076: the region was built and verified again with the larger error, which adds 3e-12 to the bound. The largest error in the real runs is 0.0019. The proof is as valid as the other one; what the change takes away is its value as a prediction. The new value can not make the controls pass: none of them was stopped only by ETA. The next design has to fix it before starting.

## 15. The same with new networks, and everything fixed before (design)

**Status:** written on 2026-12-25, before training any of these networks (commit `4d58648`). **Stopped by us on the same day, halfway, to think about the direction. There is no verdict.**

**Question.** In section 14 one network of 9 was proved, but the cells, the time and ETA (section 14, at the end) were adjusted while looking at those same networks. How often does the method work when nothing can be adjusted?

**What is the same.** The law, the inputs, the size of the networks, the training, the attack, the limit to pass (0.05), the reading of the program and the limit of the proof (0.15).

**What is fixed now** ([fresh.py](fresh.py)):

| | |
|---|---|
| Networks | 16 new ones: 2 and 4 numbers of memory, seeds 20 to 27 |
| Cells | One size for each memory: the smallest of section 14. **One try for each network.** Then, small cells also for the networks with 4 numbers that did not have them |
| Time, with 4 cores | 700 s with 2 numbers, 1,000 s with 4, 500 s for the wrong programs with 4 |
| Error of a run (ETA) | 1e-11 for all. The largest seen was 1.2e-12. A larger value makes the proof say more, not less, and costs about 3e-11 in the bound |
| What must not be accepted | The 3 wrong programs in **every** network that passes with its table right, also with 4 numbers, and every network that the attack takes above 0.15 |

Nothing of this changes after the first network is trained. If a job is lost because the machine fails, it is run again as it was. If there is an error in our code, we correct it, say so, and run everything of that step again.

**Criteria**, over the networks that pass the attack:

| Outcome | What must happen |
|---|---|
| **Success** | At least half of them are proved |
| **Half** | Fewer than half, but at least two |
| **Failure** | None or one. The proof of section 14 would be a rare case |
| **Not decided** | Fewer than 4 networks pass the attack |
| **Invalid** | Something that must not be accepted is accepted, or a real run passes its bound. It goes before all the others |

We also say how many are proved of the 16 trained. A wrong program stopped by the time counts as *undecided* and not as rejected.

**A second question: is it the room?** Section 14 could not say it, because only the networks with the smallest attack had small cells. If the room decides, the networks proved have a smaller attack than the others. We compare each network proved with each one that passes and is not proved: a smaller attack in 80 % of the pairs or more supports it, and 60 % or less goes against it. With so few networks it is only a sign.

**What we expect** (written before): *Half*. Of the three networks with 4 numbers that had small cells, one closed below 0.15, one just above and one ran out of time; with 2 numbers, one of two was proved.

**What it will not say.** If the method works for other laws. And for a network not proved, if the cells are too large or if it has a failure that the attack did not find.

**How it is run.** Five runs of at most one hour, one machine at a time: `tests fresh_train`; `fresh fresh_small`; `fresh_wrong`; `fresh_a`; `fresh_b`. Then `fresh_table` applies the criteria.

**Where it stopped.** [Training](results/fresh_train.json), [attack and programs](results/fresh.json), [proofs with 2 numbers](results/fresh_small.json), [wrong programs with 4 numbers](results/fresh_wrong.json).

| | |
|---|---|
| Pass the attack, with the right program | 9 of 16: 2 with 2 numbers of memory and 7 with 4 |
| **Networks with 2 numbers** | **Both proved, in their only try**: ε = 0.030 (seed 22) and 0.024 (seed 23) |
| Networks with 4 numbers | **Not tried.** `fresh_a` was cut after some minutes, nothing of it was saved, and `fresh_b` did not start |
| Wrong programs and broken networks | None accepted, of 27 and 7. Of the 27, the 7 with a wrong coefficient and 4 numbers are *undecided*: time over |

The criteria are not applied to a part. To finish it, `fresh_a` and `fresh_b` have to be run as they are.
