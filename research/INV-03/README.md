# INV-03 · When can a network be decompiled? Change of direction

**Status:** 2026-12-23. Reading, short proofs, a proposal and a first test with networks built by hand. **The proofs have not been reviewed by anyone else. Step 0 of section 7 did not meet its criterion the first time. After a repair it met it on new networks: 12 of 12 true programs certified, 0 of 40 false ones. That success depends on how we build the networks. With trained networks there is only development: when the state has spare room, 2 of 6 were proved, none of the 2 wide ones. In another rehearsal, the variables that a network remembers and never shows were found in 8 of 8 networks ([HIDDEN.md](HIDDEN.md)). [Evaluated](HIDDEN_EVAL.md) on new laws, the verdict is partial: 21 of 30. Nothing is proved there. Both things together, hidden variables and a proof for every length, first in the two smallest development networks ([WHOLE.md](WHOLE.md)). [Evaluated](WHOLE_EVAL.md) on new laws, in small networks without spare memory: partial, 16 of 30 proved, no false proof found.**

**In short**
- We were looking for steps that nothing forces to exist. All our networks receive every input at once and give one number. Then the function does not fix any step before the last one, and training is free to have none.
- A step is forced when **something arrives later and there is little room to remember**. Then what the network keeps is fixed, and it can be proved.
- So we change the object: from the order of the operations inside one calculation to **the state that a network carries from one moment to the next**, and the rule that updates it.
- There, looking inside has a use that answers alone can never have: **a proof for sequences of any length**.
- The principle is old (minimal automata, causal states). What we have not found is the whole chain for states that are real numbers. Novelty is **not established**.

## 1. What changes and why

| Before | Now | Reason |
|---|---|---|
| "Which operations does the network do inside, and in what order?" | "What does it have to remember, and how does it update it?" | [RECOVERABLE](../INV-01.07/RECOVERABLE.md): operations are not recoverable, only what is kept and forgotten |
| All the inputs at once, one output | Inputs that arrive one after another | Section 3: without something that arrives later, no step is forced |
| Weights as a way to **find** the program | Weights as a way to **prove** it | [MIDDLE_STEP](../INV-02/MIDDLE_STEP.md) and [ACCESS](../INV-02/ACCESS.md): no advantage shown when searching |
| Failure = our detector is bad | Failure may be the right answer: "nothing forces a step here" | Méloux et al.: fewer than 2 % of tiny networks have a single minimal mapping |

**The question of the project does not change.** This restricts where we try to answer it first.

**Results of ours that this explains afterwards.** An explanation made after seeing the data is not evidence.

- Networks trained from zero show no stages (30 of 30), and those trained by parts do (30 of 30): in the second case we forced them.
- An order appears in 44 % of the networks with a middle layer of 2 units, 19 % with 3, and none in the 60 without a narrow layer ([H4_WHEN](../INV-01.07/H4_WHEN.md)). Less room, more order. *Against it:* in only 10 of those 29 the order holds for all inputs, and our test of which order needs least room failed ([H4_COST](../INV-01.07/H4_COST.md)).

## 2. What was read, and what it changes

Depth: **F** = full text; **M** = main text, or most of it, without appendices; **D** = definitions only; **S** = search extract only.

| Work | What it says | Consequence |
|---|---|---|
| [Méloux et al.](https://arxiv.org/abs/2502.20914) (2025), M | Tiny networks, all explanations listed. They grow with the width (medians from 38 to 910,000 circuit interpretations) and **fall when the network has more tasks**, up to four | To list all the mechanisms of small networks is already done. The two trends fit "room against demand" |
| [Sutter et al.](https://arxiv.org/abs/2507.08802) (2025), M | With free maps, any algorithm fits any network, under five assumptions. One is that **no layer loses information** | Forgetting is what breaks their theorem. That is where to work |
| [Geiger et al.](https://arxiv.org/abs/2301.04709) (2025), D | General theory of when one model abstracts another | We use it and do not define another |
| [Decompiling transformers to RASP](https://arxiv.org/abs/2602.08857) (2026), M | It exists and is automatic. 8 of 8 algorithmic tasks and 9 of 14 languages that work on longer sequences are decompiled; those that do not generalise, none. It accepts 90 % agreement on samples; we saw no proof | The closest rival. What can be decompiled is what works for **any length** |
| [MIPS](https://arxiv.org/abs/2402.05110) (2024), F | Programs from recurrent networks, 32 of 62 tasks | Another success with inputs that arrive one after another |
| [Compact proofs](https://arxiv.org/abs/2406.11779) (2024) and [its use on modular addition](https://arxiv.org/abs/2412.03773), M | The length of a proof measures how much is understood. In the second, a whole layer computes one integral and each unit is one rectangle | Our H3 of 23 December ("cheap proof = right mechanism") is mostly theirs. A unit need not be a step |
| [Compositional interpretability](https://arxiv.org/abs/2605.08934) (2026), S | Explanation = program + map, with a cost for both | **"Budget for the interpreter" is already proposed** |
| [Uyar](https://aliuyar.dev/research/what-survives-control-calibration/) (2026), S, not peer reviewed as far as we saw | Tests a cost of program + map + error with controls. It accepts nothing, **not even the mechanism planted by the author** | A warning against choosing mechanisms by total cost |
| [Causal states](https://arxiv.org/abs/cond-mat/9907176) (1999) and [belief states in transformers](https://proceedings.neurips.cc/paper_files/paper/2024/file/8936fa1691764912d9519e1b5673ea66-Paper-Conference.pdf) (2024), S | The least memory that predicts the future is unique, and transformers show it | The principle of section 3 is not ours |
| [Prediction is not a sufficient memory state](https://arxiv.org/abs/2610.13881) (2026), S | How many numbers a memory needs at least, for some learning problems | Close to section 4, for another purpose |
| [Automata from recurrent networks](https://proceedings.mlr.press/v80/weiss18a/weiss18a.pdf) (2018) and [register automata](https://arxiv.org/abs/2511.19100) (2025), S | Extract the machine from answers. The second allows real numbers, with statistical guarantees | **Finding the program may not need the inside** |
| [Exact certificate of a finite machine](https://doi.org/10.5281/zenodo.23972276) (2026), S, not peer reviewed | Proof for every length, if the state is a finite code by design. It says that it does not apply to a continuous state | The gap where we want to work |

| [Jacoby, Barrett and Katz](https://arxiv.org/abs/2004.02462) (2020), M | Proofs for recurrent ReLU networks with an interval for each memory unit that every step respects, instead of unrolling. The bounds grow with time and hold up to a chosen length | **The proof by invariant boxes is theirs before ours.** They prove a property of the output, not that the network follows a program |
| [Harapanahalli, Jafarpour and Coogan](https://arxiv.org/abs/2309.09043) (2023), first part | Finds boxes, and boxes after a linear change of coordinates, that a system with a neural controller never leaves | Finding invariant regions needs no new algorithm |
| [Harapanahalli and Coogan](https://arxiv.org/abs/2408.01273) (2024), first part | Invariant polytopes: the system is written with more coordinates than its state has, and a box there is a polytope here | Exactly what a wide cell needs: one coordinate for each hidden unit |
| [Approximate bisimulation for neural networks](https://arxiv.org/abs/2202.01214) (2022), S | A bound of the distance between two networks for the same inputs | Claim 3 is a relation of this family |

| [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (2026), S, not peer reviewed as far as we saw | Small recurrent networks with a **finite alphabet**: the machine is extracted by merging pasts with the same futures, and boxes prove the network for every length (parity: yes) | **The whole chain already exists for finite states.** The specification must be known. What is left for us is numbers, not symbols |
| [What can a recurrent state safely forget?](https://arxiv.org/abs/2609.23366) (2026), main text, in part | States with the same futures form a quotient. What is erased without changing the answers has at most (size of the memory − predictive dimension) directions. Guarantees by sampling, on a declared set of tests | The principle of HIDDEN.md is theirs too, and better developed. No program is extracted, in what we read |
| [Sparse dynamics from partial observations](https://www.nature.com/articles/s42005-022-00987-z) (2022), S | Finds hidden variables and their equations from what is seen, for differential equations | **Finding hidden variables and laws is known.** They also say that the variables come out up to a change of coordinates |
| [SINDy-SHRED](https://www.pnas.org/doi/10.1073/pnas.2508144123) (2026), S | A recurrent network trained so that its inside follows short equations | It changes the training; we take the network as it is |
| [Non-Euclidean contraction of recurrent networks](https://doi.org/10.23919/acc53348.2022.9867357) (2022), S | Norms in which a recurrent network forgets, found by linear programs | Finding coordinates in which a network forgets is not new |

**The gap, as far as these searches show (24 December 2026, not exhaustive):** hidden variables that are **real numbers**, found without being told, turned into a program, **and** a proof for every length that a network trained without restrictions follows it. We found each half and not both together. We do not have both together either.

**Not read, although the plan named them:** AI Feynman 2.0, hidden symmetries of ReLU networks, minimising neurons, and Kolmogorov or circuit complexity. The counting arguments (not every function has a short program) are textbook results. No code of others was run.

## 3. The common principle

**What is known.** In an automaton, two pasts are the same state if no future tells them apart. The smallest automaton is unique except for the names of its states (Myhill–Nerode). A larger one may keep useless differences, and then it is not unique.

**Applied to networks.** Two quantities decide:

- **Demand:** how many different things have to be remembered because a later input, or another output, will ask for them.
- **Room:** how much the network can keep at that point.

| | What follows |
|---|---|
| Room below demand | The function cannot be computed with that error |
| Room equal to demand | **The step may be forced.** Counting dimensions is not enough: claim 1 needs a continuous state, an exact function and a step that is not constant on open sets |
| Room above demand | It may keep anything else. Nothing is guaranteed |
| No later input and only one output | The demand is the output itself. **The function alone forces no earlier step.** The architecture still may: a narrow layer, or few layers |

The last row is the case of nearly all our experiments.

## 4. Proofs: with one number, forgetting is forced

RECOVERABLE says what a layer must **keep**. This adds what it must **forget**.

A network computes f(x, z), where z arrives later. Of x it keeps only one number, h(x), which is continuous. So N(x, z) = R(h(x), z). Let u(x) be a continuous middle step such that different values of u give a different f(x, z) for some z.

**Claim 1 (exact).** If N = f and u is not constant on any open set of x, then h is constant on every connected piece of each set {u = c}.
*Proof.* If h(x) = h(x′), then f(x, ·) = f(x′, ·), so u(x) = u(x′). Hence u = φ(h) for some φ. Let C be a connected piece of {u = c}. h(C) is an interval. If it had more than one point, let J be its interior. The set of all x with h(x) in J is open and not empty, and there u = φ(h) = c. So u would be constant on an open set. ∎

**Example.** For f = (a·b)·c, with a and b between −1 and 1 and c arriving later, **h is a strictly monotonic function of a·b**. It cannot even keep the sign of a.
*Proof.* {a·b = 0} is connected (a cross), so h has one value h₀ there. In each quadrant a·b takes each value on a connected curve, so h is a function of a·b, continuous and one-to-one, that starts at h₀. The quadrants with a·b > 0 and those with a·b < 0 cannot share values of h, so they lie on different sides of h₀. The two positive ones lie on the same side. There φ inverts both, so they are the same function. The same holds for the two negative ones. ∎

**Claim 2 (with error).** Let f = u·z with |z| ≤ 1, and error at most ε. Take values c₁, …, c_m of u, each more than 2ε from the next, and a connected piece of each {u = cᵢ}. Then **the lengths of the pieces of h that they occupy add up to at most the whole range of h**. On average each one takes at most 1/m of it.
*Proof.* If two inputs have the same h, the outputs for z = 1 are the same, so their u differ by at most 2ε. So the intervals h(Cᵢ) do not meet. ∎

For a·b with ε = 0.05 there are 20 such values: on average, at most 5 % of the scale is left for anything else.

**Why it matters.** The conditions are only the error of the output and the room. A **certificate of the output**, which INV-02 can give, becomes a **certificate about the inside**, without choosing any detector.

**Limits**
- With two numbers it is false: (a·b, a) computes the same. That is the point: with more room there is nothing to prove.
- It says that the network is at a·b. It does not say how it got there (product, table, squares).
- Claim 2 is an average. A small part of the scale may still hide something that the rest amplifies.
- An exact product is impossible for a ReLU network with a finite number of units. Only claim 2 applies to our trained networks.

## 5. With more room: prove that the rest does not matter

A real network has more room than it needs. Then the step is not forced, but it can be **checked**.

The network has a state h, a step h′ = T(h, x) and an output O(h). The program has a state s, a step s′ = P(s, x) and an output Q(s). The reading of the state is φ(h), **affine**, so it can multiply nothing.

**Claim 3.** Let H be a box of states with T(h, x) in H for all h in H and every allowed x. If for **all** h in H and all x

- |φ(T(h, x)) − P(φ(h), x)| ≤ η, and |O(h) − Q(φ(h))| ≤ η′,
- the program does not amplify a difference of state more than ρ times in a step, nor more than L times at the output,

and both start at the same state, then after t steps the outputs differ by at most **η′ + L·η·(1 + ρ + … + ρᵗ⁻¹)**. If ρ < 1, that is at most η′ + L·η/(1 − ρ) **for every length**.
*Proof.* By induction: the difference of states after a step is at most ρ times the previous one, plus η. ∎

**Two conditions that the statement above hid** (found on 23 December, when reviewing it):
- The program must not amplify differences **where its own state can be**, which is up to the error outside the readings of the box. If ρ depends on the state, it has to be computed there.
- If they start with a difference e₀, the bound for every length is η′ + L·max(e₀, η/(1 − ρ)).

The programs of step 0 are linear in the state, so their ρ is the same everywhere and nothing changes for them. [prove.py](prove.py) computes both.

**What it gives**
1. **All four objectives at that level**: a program that runs without the network, a proof for every length, and a correspondence between the inside and the program at each step.
2. **It holds under changes of the state, not only on what was observed.** For every h in the box, also for states that no input produces, changing whatever else h keeps does not matter beyond η. It is a statement about states and the steps between them. **It says nothing about the mechanism inside a step.**
3. **Three finite questions about one step.** All have the form that the [verifier](../INV-02/verifier.py) of INV-02 already accepts: a network against a formula, on a box.
4. **Something that a finite number of answers cannot give without other assumptions.** Answers cover the lengths that were tried. For some known classes of systems (for example, automata with a known largest size) answers can be enough.

**Limits**
- If ρ = 1 (a maximum, a sum, a value that is kept), the errors add up and there is a bound only for each length. We expect no proof for every length there unless the network corrects itself.
- The box may not exist, or be so large that the check fails. For general recurrent ReLU networks equality with an automaton is undecidable (cited in the certificate paper above, not read). **It may answer "cannot say".**
- It is a simulation proof, a standard tool for programs. The mechanism has the grain of one step: what happens **inside** a step stays unknown.

**Claim 4 (a box that comes back after k steps).** Let B be inside a larger box C. Suppose that every sequence of k allowed inputs takes every state of B back into B, that the states visited between are in C, and that the first condition of claim 3 holds in C. If the first state is in B, the bound of claim 3 holds for every length, and for the output too if its condition holds in C.
*Proof.* The states after 0, k, 2k, … steps are in B, by induction. All the others are in C. So the relation of one step holds at every step, and the induction of claim 3 does not change. ∎

Claim 3 is the case k = 1 and B = C. The idea is known (k-induction).

**Claim 5 (k steps at once, without the larger box; proposed on 23 December, no proof of a network has used it).** Let B be a set of states that holds the states at times 0, 1, …, k − 1 of every sequence. Suppose that every sequence of k allowed inputs takes B into B, and that for all h in B and all k inputs

- |φ(Tᵏ(h, x₁…x_k)) − Pᵏ(φ(h), x₁…x_k)| ≤ ε,
- Pᵏ does not amplify a difference of state more than σ < 1 times.

If the difference between φ(h_t) and the state of the program is at most e₀ at the times 0, …, k − 1, then it is at most **max(e₀, ε/(1 − σ)) at every time**.
*Proof.* For t ≥ k, h_t is the result of k steps from h_{t−k}. By induction h_{t−k} is in B, so h_t is too. Its difference is at most σ times the one at t − k, plus ε. If that one is at most M = max(e₀, ε/(1 − σ)), then σM + ε ≤ M. ∎

σ has to hold where the program can be, as in claim 3. If the output is not the reading, its error η′ on B is added.

**What it changes.** Claims 3 and 4 ask the relation of **one** step on every state of the box, also on states that no sequence produces. Here those states are compared only after k steps, when the network may have forgotten what made them impossible. **What it loses:** it no longer says that the network does the step of the program from every state of the box, only that both agree after k steps. The first k − 1 steps need a separate proof, by unrolling. Comparing after several steps is a standard idea; we do not claim it as new.

**Claim 6 (the program as the coordinates of the memory).** It replaces claims 3 to 5 in the check that is now in development ([SHADOW.md](SHADOW.md)). s_t is the state of the **program**, which runs by itself, and |s_t| ≤ S for every t. A is an affine function (the *anchor*). Write the state of the network as

> h_t = A(s_t, x_t) + d_t, where d_t is the *rest*.

Let D be a box of rests. Suppose that

1. for every |s| ≤ S, every allowed input x₀ and every d in D: start the network at A(s, x₀) + d and the program at s, and give both any k allowed inputs. Then the new rest is in D and the outputs differ by at most ε;
2. from the real start, the rests at the times 1, …, k are in D, and the outputs at the times 0, …, k differ by at most ε.

Then **the outputs differ by at most ε at every time**.
*Proof.* Let t > k. By induction d_{t−k} is in D, and s_{t−k} and x_{t−k} are allowed values. Condition 1 from there gives d_t in D and the bound for the output. The times up to k are condition 2. ∎

*In parts.* Condition 1 may be cut: from D to a box D₁ in some steps, from D₁ to D₂, and so on until D. Each part is a question of the same form with fewer steps.

**What changes with respect to claims 3 to 5**
- **There is no ρ.** The program is not compared with a reading of the state that carries an error: it is the reference. Errors do not add up, they are inside D. The program does not have to fade. The network has to correct itself, and if it does not, no D exists.
- One condition says it all: region, relation and output.
- The states asked about are close to states that the program can explain. They may still be impossible, but only by as much as D.

**Claim 7 (the network restarted from the program as the anchor).** As claim 6, with another anchor. The network starts from s with the state u·s. Let G(s; x₁…x_j) be its state after starting from s and reading j inputs. Write

> h_t = G(s_{t−j}; the last j inputs) + d_t for t ≥ j, and let D be a box of rests with 0 in it.

Suppose that

1. for every |s| ≤ S, every j + k allowed inputs and every d in D: start from G(s; the first j) + d and read the other k inputs. Then the new rest is in D;
2. the same for 1, …, k − 1 steps instead of k, only for d = 0;
3. for every i ≤ j, the output at G(s; x₁…x_i) differs from the program after those i inputs by at most ε₁, and the output changes by at most ε₂ for every d in D.

Then the outputs differ by at most **ε₁ + ε₂ at every time**.
*Proof.* The real start is s₀·u, so h_t = G(s₀; x₁…x_t) for t ≤ j: the program is followed with error ε₁, and d_j = 0. Condition 2 gives d in D at the times j + 1, …, j + k − 1. From there, condition 1 gives it at every later time. Condition 3 gives the output. ∎

*ε₁ one restart at a time.* The difference between the output of G(s; x₁…x_i) and the program is a sum of i terms and the error of the reading at the start. Each term compares the network that has done one step with the network restarted after that step, some inputs later. (The same way of adding is used in probability and in cryptography.)

**Claim 8 (the rest measured by what it can still do).** As claim 7 with one step at a time, but D is the set of rests with |d · f| ≤ 1 for every f in a finite list of faces. The output is one of them, divided by its room. Suppose that for every face f, every matrix J that one step can apply to a rest of D, and e = the most that restarting one step later changes f: J f is a mix of faces with weights that add up to at most 1 − e. Then no rest leaves D.
*Proof.* |new rest · f| ≤ |d · J f| + e ≤ (1 − e) · 1 + e = 1. ∎
The faces can be built from the output backwards. Then they say what a rest can still do to later answers. The idea of building a set backwards from the output is Gilbert and Tan's (maximal output admissible sets, 1991; cited from memory, not read). It hardly worked: [SHADOW.md](SHADOW.md), section 10.

**Claim 9 (claim 6 with several variables).** The program is z′ = f(z, x) with output g(z, x), from z = 0. C is a finite union of cells that has 0 and f(z, x) for every z in C and every allowed x. E is any function from C to the memory, D a set of rests. Suppose that:
1. from E(z) + d, for every z in C, d in D and k allowed inputs, after k steps the new rest is in D and the output differs from the program by at most ε;
2. from the real start, the same holds after 1, …, k steps.

Then the output differs from the one of the program by at most ε at every time.
*Proof.* z_t is in C at every time. The rest is in D at the times 1, …, k by condition 2, and at t + k if it was at t, by condition 1. So every time after k comes k steps after a time with its rest in D. Conditions 2 and 1 give the output. ∎
C is not a box because a box holds pairs that no past gives. It is claim 6 with more than one number and nothing else new. Used in [WHOLE.md](WHOLE.md). Claim 10, with rounding, is in [CHECKER.md](CHECKER.md); claims 11 to 14, on when a program can exist, in [LIMITS.md](LIMITS.md).

## 6. Against our own proposal

- **It may be old.** Each part is. We made four searches, and this is not evidence of novelty.
- **Is it an easier question?** Yes, on purpose. A network that receives all its inputs at once stays without an answer. Section 3 says why there may be none to find.
- **The program can probably be found from answers alone.** So we do not claim that weights help to discover, only to prove.
- **Transformers are not covered.** They keep the whole past, so their room grows with the length.

## 7. Proposed experiment (only step 0 was approved and run)

**Hypothesis.** For ordinary recurrent ReLU networks, trained from zero and with more room than needed, an affine reading of the state and a short program can be certified for every length when the task fades (ρ < 1).

**Refuted if** the programs are right on samples but the box or the bound of one step cannot be proved in most of the networks.

| Step | What | Stop if |
|---|---|---|
| **0** | Networks built by hand, with a true program and a false one for each. No training | A false program is certified, or a true one is not |
| **1** | 5 tasks with one real number of state: average s/2 + x/2; product s·x with \|x\| ≤ 0.8; maximum; keep or replace, according to a gate; average that a gate can stop. State of 1, 4 and 16 units, 2 seeds: 30 networks | Fewer than 5 of the 12 networks with ρ < 1 (first two tasks) are certified for every length |
| **2** | Design of an evaluation with new tasks made at random | – |

**Rivals from the beginning**, by the lesson of MIDDLE_STEP:
- **Answers only:** the same program found without looking inside, tested on lengths 10, 100 and 1,000. We expect it to **find** as many. If it does, that is reported.
- **Unrolling:** the verifier on the whole network repeated 2, 4 and 8 times, without intermediate states. If it proves the same for the lengths that matter, claim 3 is not needed.
- **Untrained networks and wrong programs:** they must never be certified.

**Predictions:** certified in most networks with 1 and 4 units and fewer with 16; none for every length in the maximum or in keep-or-replace.

**Step 0, fixed before running it** ([one_step.py](one_step.py)). 5 tasks; states of 1, 4 and 16 units; the state is turned at random, so that no unit holds s, and the rest of the units keep memory that nothing needs. The check gets the network, a program and sequences of 30 steps, and never sees how the network was built. η = 0.01.

- **Must be certified for every length:** the true program in the two tasks that fade, for the three sizes. In the other three tasks, the relation of one step, near the data.
- **Must never be certified:** two false programs for each task (one a little wrong everywhere, one wrong only in rare inputs), the true program with a wrong reading, and the **traps**: networks that follow the program for 45 steps and then leave it.
- If any of these fails, stop and look for the cause before training.

### Result of step 0: criterion not met

Numbers: [one_step_hand.json](results/one_step_hand.json). The first launch stopped with an error of ours in the draw of the inputs and gave no result.

| | Expected | Result |
|---|---|---|
| True program, tasks that fade, every length | 6 of 6 | **4 of 6**: sizes 1 and 4 yes, **16 no**, in both tasks |
| True program, other three tasks, one step near the data | 9 of 9 | 9 of 9 |
| False programs, wrong readings and traps | 0 of 50 certified | **0 of 50**. The verifier gives a counterexample for each |

The ten traps follow the program for 30 steps with an error of at most 0.004. Tests of that length would accept them; the check does not.

**The error is on the safe side**: it refuses true programs and never accepted a false one. But with 16 units it is useless, so training does not start.

**Cause** ([one_step_why.py](one_step_why.py), 18 networks, opened by us). It certifies 6 of 6 with 4 units, 2 of 6 with 8 and none of 6 with 16.

- **The question was too strict.** We asked for a box that **one** step does not leave. In turned coordinates the corners of a box mix many units, and one step takes them out, up to 39 times the size of the box, although every sequence fades. **After 8 steps all the sampled corners are back inside**, in the 18 networks and with the three ways of choosing coordinates.
- **It is not a limit of these networks.** By construction each one has a box that one step does not leave. Our way of growing the box does not find it with 16 units, not even with the true coordinates.
- **A smaller defect:** in the product the state goes to zero, the sequences visit few states, and the reading is up to 2 % wrong. With the true reading one more network of 16 units passes the test near the data, but not the whole proof.

### Repair and second test: criterion met, with a warning

[several_steps.py](several_steps.py). It was adjusted only on the networks already seen, and then run **once** on new ones, with the same criterion and at most 25 minutes for each program.

| Version, on the networks seen | True, 4 units | True, 16 units | False |
|---|---|---|---|
| 1. Claim 4 with k = 1, 2, 4, 8 | 6 of 6 | 2 of 6 | 0 of 16 |
| 2. Box grown by following slopes, and coordinates taken from the weights | 6 of 6 | 3 of 6 | 0 of 16 |
| 3. Reading fitted only where the network was seen to work | 6 of 6 | 3 of 6 | 0 of 16 |
| 4. Reading fitted also on states from the whole box | stopped with an error (the reading grew without limit) | | |
| 5. The same, without the error | 6 of 6 | 5 of 6 | 0 of 16 |
| 6. Another way to fit the reading, and two more conditions | 6 of 6 | 6 of 6 | 0 of 16 |

Only the results of version 6 are kept in a file (several_steps_dev.json).

**An error of ours in the check, found in version 5.** One true program was certified with a reading whose error was 68 times its right size. The check proved that reading and program move together, but not that they start together, nor that the reading gives the **output** of the network. A reading that is always zero passes for the product. Versions 1 to 5 had this gap. Version 6 requires both, and there is a test for it. [one_step.py](one_step.py) does not check them either, so what step 0 calls "certified" lacks these two conditions.

**Second test, new networks** ([several_steps.json](results/several_steps.json)):

| | Required | Result |
|---|---|---|
| True program, every length, 1, 4 and 16 units | 12 of 12 | **12 of 12** |
| False programs, wrong readings and traps | 0 of 40 | **0 of 40**. Always a counterexample |
| Time for a program | 25 minutes at most | 3 seconds at most |

**Warning: the repair that worked is not the one we proposed.** The 12 proofs use **one** step, in coordinates taken from the weights: directions of the state that depend on one hidden unit only. Our networks have them because we build each spare value with its own unit.

**So we took those coordinates away** ([several_steps_why.json](results/several_steps_why.json), 20 true programs on networks already seen, done after the test, not an evaluation):

| Without those coordinates | 4 units | 16 units |
|---|---|---|
| Average | 5 of 5 | 5 of 5 |
| Product | 5 of 5 | **0 of 5** |

- Several steps do help in some networks of the average: there the proof needs k = 2 or 4.
- In the product with 16 units there is no proof. The relation of one step is certified in a small box, but the box is not shown to come back, or it has to grow so much that the relation fails.

**When do such coordinates exist?** (Deduction.) A hidden unit has one if its output weights are not a combination of those of the other units. With no more hidden units than state values this is the usual case. With more hidden units than state values it can never hold for all, and with weights in general position it holds for none. So for wide networks the second table is the better guide.

**What is established:** the check can accept true programs and refuse false ones in networks built by hand with up to 16 units. **What is not:** that it works on trained networks. The certificate is about the composed network in floating point; rounding in the composition (about 1e-15) is not covered.

**Step 1 is now designed in [TRAINED.md](TRAINED.md)**, which replaces the row of the table above. Only its development networks have been trained. In a rehearsal with them the proof worked in 2 of 2 without spare room and in 0 of 6 with it. With another description of the memory, [SHADOW.md](SHADOW.md), in 2 of 6.

**For step 1, before training:** the cell should be fixed in advance, and both cases should be there, with as many hidden units as state values and with more. A failure in the second would then be expected and not a surprise.

## 8. What was considered and left out

| Idea | Why not |
|---|---|
| Budget for program + interpreter | Already proposed, and one strict test rejected even the planted mechanism |
| List all the mechanisms of tiny networks | Done by Méloux et al. |
| Give each layer credit for how much easier it makes a value to read | Close to known work on probes, and random layers also make products easier to read |
| Shortest proof = true mechanism | Compact proofs, and our own H3 |
| Deform the network little by little into a readable one | The path does not keep the mechanism: it can end in a different network with the same output |
| Eight documents before any result | One is enough until there is something to separate |
