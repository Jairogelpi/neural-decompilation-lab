# INV-03 · When can a network be decompiled? Change of direction

**Status:** 2026-12-23. Reading, short proofs, a proposal and a first test with networks built by hand. **The proofs have not been reviewed by anyone else. Step 0 of section 7 was run and **did not meet its criterion**: no false program was accepted, but true ones were refused with 16 units. Nothing was trained.**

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

**Not read, although the plan named them:** AI Feynman 2.0, hidden symmetries of ReLU networks, minimising neurons, and Kolmogorov or circuit complexity. The counting arguments (not every function has a short program) are textbook results. No code of others was run.

## 3. The common principle

**What is known.** In an automaton, two pasts are the same state if no future tells them apart. The smallest automaton is unique except for the names of its states (Myhill–Nerode). A larger one may keep useless differences, and then it is not unique.

**Applied to networks.** Two quantities decide:

- **Demand:** how many different things have to be remembered because a later input, or another output, will ask for them.
- **Room:** how much the network can keep at that point.

| | What follows |
|---|---|
| Room below demand | The function cannot be computed with that error |
| Room equal to demand | **The step is forced** |
| Room above demand | It may keep anything else. Nothing is guaranteed |
| No later input and only one output | The demand is the output itself. **No earlier step is forced** |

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

**What it gives**
1. **All four objectives at that level**: a program that runs without the network, a proof for every length, and a correspondence between the inside and the program at each step.
2. **Causal, not only observed.** It holds for every h in the box, also for states that no input produces. Whatever else h keeps, changing it does not matter beyond η.
3. **Three finite questions about one step.** All have the form that the [verifier](../INV-02/verifier.py) of INV-02 already accepts: a network against a formula, on a box.
4. **Something that answers alone cannot give.** Answers cover the lengths that were tried.

**Limits**
- If ρ = 1 (a maximum, a sum, a value that is kept), the errors add up and there is a bound only for each length. We expect no proof for every length there unless the network corrects itself.
- The box may not exist, or be so large that the check fails. For general recurrent ReLU networks equality with an automaton is undecidable (cited in the certificate paper above, not read). **It may answer "cannot say".**
- It is a simulation proof, a standard tool for programs. The mechanism has the grain of one step: what happens **inside** a step stays unknown.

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

**Proposed repair, not done: a proof by several steps.** If k steps bring the box back inside itself, and the relation of claim 3 holds in all the states visited between, the same induction works. It is a known technique (k-induction). The samples say k = 8 is enough here; they prove nothing, and the verifier may not manage 8 steps of 16 units. New hand-built networks would be needed, because these have been seen.

## 8. What was considered and left out

| Idea | Why not |
|---|---|
| Budget for program + interpreter | Already proposed, and one strict test rejected even the planted mechanism |
| List all the mechanisms of tiny networks | Done by Méloux et al. |
| Give each layer credit for how much easier it makes a value to read | Close to known work on probes, and random layers also make products easier to read |
| Shortest proof = true mechanism | Compact proofs, and our own H3 |
| Deform the network little by little into a readable one | The path does not keep the mechanism: it can end in a different network with the same output |
| Eight documents before any result | One is enough until there is something to separate |
