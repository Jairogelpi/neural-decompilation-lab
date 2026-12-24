# INV-03 · When can a network become a program? Conditions and limits

**Status:** 2026-12-24. Short proofs on paper and one hypothesis. **Nothing run, and nobody else has reviewed it.** Most of it is known or an easy consequence of known things, and it is marked. It is not a theory of decompilation: it is what we can say today with a proof, and what is missing.

## 1. Three questions that we were mixing

| Question | What decides it | Here |
|---|---|---|
| **A. Is there a program** with so many states or variables, at a distance of at most ε? | What the answers of the network tell apart | Claims 11 and 12: lower limits |
| **B. Does this program stay near** for every length? | Its error in one step, and how the network forgets | Claim 13: a sufficient condition |
| **C. Can we prove it** at a reasonable cost? | The room that is left, and how the memory is written | **Open.** Section 5 has a hypothesis |

A network can pass A and B and fail C. Our failures are often of this kind: in EXTREMES.md the true law was proved in 23 of the 76 networks where our own program was not.

**Notation.** The network has memory h, one step F(h, x) and output r·h′ + o. The program has state z in a region C, one step f(z, x) and output g(z, x). A *past* is a sequence of allowed inputs from the start. A *future* w is another one, read afterwards. N(h; w) is the last output of the network if it reads w from the memory h, and P(z; w) the same for the program. "At a distance of at most ε" means for every sequence and at every time.

## 2. Lower limits

**Claim 11 (states).** Suppose that there are m pasts and that, for each pair of them, some future gives outputs of the network that differ by **more than 2ε**. Then every program at a distance of at most ε has at least m states.
*Proof.* If two of those pasts left the program in the same state, it would give the same output a after the future that separates them. The network would be within ε of a in both cases, so its two outputs would differ by at most 2ε. ∎

It holds for any program, however it is written. It is one half of Myhill–Nerode with a tolerance. With a tolerance the other half is lost: "to differ by at most 2ε" does not divide the pasts into classes, because A can be near B, and B near C, with A far from C.

**With real variables it says nothing**, because one variable already has infinitely many states. In principle one variable can hold two, with their digits mixed. What stops it is that such a variable is too sensitive, and this can be counted:

**Claim 12 (variables; it is theorem 4 of [Zhang and Xu](https://arxiv.org/abs/2609.23366), see section 7).** The program has d variables with |zᵢ| ≤ S. It is **not too sensitive**: |P(z; w) − P(z′; w)| ≤ L·max|zᵢ − z′ᵢ| for every future w. Suppose m pasts, and for each pair a future where the network differs by more than 2ε + γ, with γ > 0. If the program is at a distance of at most ε,

  m ≤ (1 + 2SL/γ)ᵈ, that is, **d ≥ ln m / ln(1 + 2SL/γ)**.

*Proof.* For each pair, the outputs of the program differ by more than γ, so their states are more than γ/L apart in some variable. Cut the interval [−S, S] of each variable into at most 1 + 2SL/γ pieces of length at most γ/L. Two of the states cannot be in the same cell. ∎

- **The futures that we try are enough.** Each separation found is a fact, so the limit is valid with any number of them. With few it is only weaker.
- It is a limit for the pair "variables and sensitivity". **There is no minimum number of variables without saying how sensitive they may be.** This corrects how we have been speaking of "the number of variables that the network needs".
- What is not covered: how long the formulas are. The shortest program in a general language cannot be computed (Kolmogorov). It only makes sense in a fixed language, and what we find is an upper limit.

## 3. A sufficient condition

**Claim 13.** E is a function from C to the memory, ‖·‖ a norm of the memory, 0 ≤ λ < 1 and ρ ≥ δ/(1 − λ). C has the first state and is closed under f. Suppose that for every z in C, every allowed x, and every d with ‖d‖ ≤ ρ:

1. ‖F(E(z), x) − E(f(z, x))‖ ≤ δ: *the error of one step*;
2. ‖F(E(z) + d, x) − F(E(z), x)‖ ≤ λ‖d‖: *it forgets*;
3. |r·E(f(z, x)) + o − g(z, x)| ≤ α, and |r·d| ≤ β‖d‖;
4. the first memory is at most ρ from E(first state).

Then at every time the rest, memory − E(z), is at most ρ, and the outputs differ by at most **α + βρ**.
*Proof.* If the rest is at most ρ, the next one is at most λρ + δ ≤ ρ, by 2 and 1. The output is r·E(z′) + o plus r·(rest), so 3 gives the bound. ∎

**This is standard** in control theory, and it is claim 9 with one step and a ball for D. **So a fixed bound for every length is not our novelty.** The work is to find f and E, and to prove 1 and 2 in the whole region.

**It is not necessary.** A network may keep for ever something that never reaches the output. There λ = 1 is unavoidable and the program can still be perfect.

## 4. What cannot be hoped for

[Chen et al.](https://arxiv.org/abs/1711.05408) (2018): for recurrent ReLU networks with rational weights and symbols as inputs, as recognisers of weighted languages, **equivalence and minimisation are undecidable** (read: abstract).

So there is no method that always decides if two such networks do the same, nor one that always finds the smallest. **Our case is different** (real inputs in an interval, a tolerance ε, a memory in a bounded region) and we have no proof for it. We suspect that a criterion that is general, exact and calculable does not exist there either. What is realistic: sufficient conditions, lower limits, and "don't know".

## 5. Hypothesis: the effect on the future

**What we saw** ([SHARP.md](SHARP.md), section 7): the size of the rest puts the networks in order (0.80) and how slowly they forget does not (0.46).

**A possible reason.** By claim 13 the rest is limited by δ/(1 − λ). Forgetting alone is only λ: it lacks δ. This was thought **after** seeing the data, so it explains and does not confirm. It also has a hole: in many networks the growth in one step is over 1, and there the formula says nothing.

**What is wrong with the rest.** The same network can be written with its memory multiplied by an invertible matrix. Nothing that it calculates changes, and the rest does.

**Proposal.** To measure what the rest **does** and not its size:

  effect = largest |N(h; w) − N(E(z); w)| / ε,

over pairs (h, z) reached by the same past and over futures w. In words: exchange the real memory for the one that the program predicts, and see how much the answers change.

**Claim 14.** With E fitted by least squares, the effect does not change if the memory is written as hA + b, with A invertible.
*Proof.* The same network in the new coordinates gives the same outputs from hA + b. With a constant among the terms, least squares gives E·A + b in place of E. So both memories change in the same way, and their futures do not change. ∎

**Against it:**

- **In our networks, with no spare memory, it may say little more than the distance** (section 7).
- It is measured in runs. It can only say "at least this much".
- It does not see the part of the rest that never reaches the output. The proof does have to contain it, so **here the size could predict better**.
- E(z) may be a memory that the network never reaches. There the effect can be large although the program is perfect: it would show a bad E, not a bad program.
- It is near things that we already have: claim 7 restarts the network from the program, and claim 8 measures the rest by what it can still do. The measure itself is that of Zhang and Xu. **What is new for us is only to use it to predict.**

**What would refute it** is in SHARP.md, section 7, written before measuring it in any network.

## 6. Smallest experiments, none approved

| Question | Experiment | What would refute or empty it |
|---|---|---|
| Does claim 12 say anything useful? | In the networks already trained: pasts and futures at random, a set of pasts all separated by more than 2ε + γ, and the limit of d with the S and L of the program found | If it gives d ≥ 1 where the law needs 2, it is true and useless. We fear this with ε = 0.15 |
| Does the effect predict the proof? | SHARP.md, section 7 | It does not order better than the size and the distance |
| Is δ/(1 − λ) the reason? | δ and λ measured apart, with λ in several steps, and compared with the rest | The rest does not follow δ/(1 − λ), or δ alone does as well |

## 7. What exists already

One short search on 2026-12-24, by titles and extracts. Not a review.

- [Canonical state of a filter](https://arxiv.org/abs/2007.12141) (2021): the smallest state system for a map from sequences to sequences, also with real values. It is the exact version of A.
- [Metric entropy and recurrent networks](https://arxiv.org/abs/2407.01250) (2024): counts how many systems can be told apart at a precision, and how large a network must be. Claim 12 is a count of the same kind, for the pasts of **one** network.
- [Zhang and Xu, What can a recurrent state safely forget?](https://arxiv.org/abs/2609.23366) (September 2026, not reviewed; **read in full**). See below.
- Claim 13: control theory, approximate bisimulation.

**So there is nothing here that we can call new today.** What it gives us is order: which failures are of the network, which of the program and which of our proof.

### What changes after reading Zhang and Xu in full

Their question is another one: which part of the memory of a network can be corrected without changing its predictions. But the ground is the same.

| Theirs | Ours |
|---|---|
| Two memories are the same if every future is the same (it comes from predictive states, 2001) | The principle of section 1 |
| Theorem 4: d ≥ ln M(2δ) / ln(1 + R/r), where M counts states that differ by more than 2δ and r is the noise that the state stands | **Claim 12 is this theorem.** With R = S, r = γ/(2L) and δ = ε + γ/2 it is the same formula. It is not ours |
| The error follows e′ ≤ L·e + b, with limit b/(1 − L). With L = 1 it does not stop growing, and only new inputs can repair it | Claim 13, also with its limit |
| "Semantic distortion": the largest change in a list of futures when a memory is exchanged for another | **The effect on the future is this measure**, with E(z) as the other memory |
| Proposition 12: if the data never visit a region, no estimate made only from them can guarantee anything there | The reason why sampling is not enough and we use the weights |

**What it does not have:** a program, a proof for all the states (its guarantees are statistical, about a list of futures and with the power of restarting the system where one wants), or a prediction of which networks can be proved.

**Three consequences for us** (deductions, not measured):

1. **In our networks the rest is not "memory that the program leaves unexplained".** They have 2 numbers of memory and their laws need 2 variables: nothing is left over. If E can be inverted near there, the real memory is E of **another state of the program**. So the rest is the error of the state of the program, in other units. It is a close relative of the distance at the output, and it may well not beat it. The idea of unexplained memory needs networks with spare memory, which are our declared limit.
2. **Why forgetting did not order the networks: a better reason.** We said here that a good network must not forget what the program keeps. That was loose: their theorem speaks of corrections, not of the steps of the network, and all our laws do forget. The simpler reason is that, with no spare memory, the speed at which a good network forgets **is that of its law**. Inside one law it can hardly tell anything.
3. **A border of our present proof, not of decompilation.** Claim 13, and claim 9 with a box in all the directions of the memory, need that everything fades, also what the program keeps. **The first version of this page said that only laws that fade, or that keep separate values, can be decompiled for every length. That was too strong and it was wrong** (pointed out in an outside review). A network that calculates s′ = s + x exactly forgets nothing, and its program is right for every length by induction, because the error of each step is zero. Section 8 separates the two cases.

**And then?** Of the four claims, 11 is a line of reasoning, 12 is theirs, 13 is standard and 14 is a remark. The most useful thing is to know what our proof asks for without need (section 8).

## 8. When something is kept for ever

**Claim 15.** Write the memory as E(z + e) + d: e is the error of the state of the program, *along* what it calculates, and d what is *across*. Suppose that, wherever the network and the program go:

1. the program does not enlarge errors: |f(z + e, x) − f(z, x)| ≤ |e|;
2. across, it forgets: ‖d′‖ ≤ λ‖d‖ + δ₁, with λ < 1;
3. along, one step adds at most μ‖d‖ + δ₂ to the error.

Then after t steps

  |e| ≤ |e₀| + μ‖d₀‖/(1 − λ) + **t·(δ₂ + μδ₁/(1 − λ))**.

*Proof.* By 2, ‖d‖ at time s is at most λˢ‖d₀‖ + δ₁/(1 − λ). By 1 and 3, |e| grows at each step by at most μ‖d‖ + δ₂. Add from 0 to t − 1. ∎

| Case | What follows |
|---|---|
| δ₁ = δ₂ = 0: the program is **exact** where the network ends up | A fixed bound for every length, **without forgetting what is kept** |
| Not zero, but small | A bound for a number of steps that we can calculate, not for ever. **It is a worst case:** the errors could cancel, or the inputs could correct them |
| The program also forgets | Claim 13 |

**The pair (e, d) is not unique.** The claim holds for any choice that satisfies 1 to 3 at every step, but to use it one has to choose. A projection p from the memory to the states of the program, with p(E(z)) = z, fixes it: e = p(h) − z and d = h − E(p(h)). Another p gives other values of λ and μ, so choosing p well is part of the work. If the step were one linear map, with what is kept and what fades well separated, there is a p with μ = 0 (the one of the invariant subspaces). With units that switch there may be none that serves for all.

**Claim 16 (from the state to the output).** Suppose also that |r·E(f(z, x)) + o − g(z, x)| ≤ α, |r·(E(z + e) − E(z))| ≤ κ|e| and |r·d| ≤ β‖d‖. Then the outputs differ by at most **α + κ|e| + β‖d‖**, with e and d after the step.
*Proof.* The output of the network is r·E(z′ + e) + r·d + o, with z′ = f(z, x). Subtract g(z, x) and use the three bounds. ∎

**Claim 17 (the opposite case).** The program forgets, |f(z + e, x) − f(z, x)| ≤ λ₂|e| with λ₂ < 1, and *across* nothing has to fade: it is enough that ‖d‖ ≤ Q always. With 3, |e| ≤ max(|e₀|, (μQ + δ₂)/(1 − λ₂)) at every time.
*Proof.* If |e| is at most that number, call it M, the next one is at most λ₂M + μQ + δ₂ ≤ M. ∎

So what decides is not if the memory forgets, but **what the part that stays does to the rest**:

| | Across, it fades | Across, it stays |
|---|---|---|
| **The program forgets** | Claim 13 | Claim 17: a fixed bound, small if μ is small |
| **The program keeps** | Claim 15: a fixed bound only if the program is exact | Nothing here helps, except if μ = 0 |

It is a simple sum. Stability across a surface is a known subject in control theory (transverse stability, invariant manifolds), and we have not looked for this form of it.

**What it asks of the program.** For a law that keeps a number, near is not enough: it must be the **real** law of the network and not the ideal one. A trained network will hardly calculate s′ = s + x. It will calculate something like s′ = 0.9998s + 1.0003x, and the difference between the two grows. While no hidden unit switches, the step of a ReLU network is exactly affine and can be read from its weights. So δ can be zero there, at the price of an uglier program. **We have not tried it.** A coefficient over 1 enlarges the errors **while the network stays in that piece**. That does not mean that the whole network fails: another unit may switch, or a limit may stop it, and then the error may even disappear. It has to be studied with all the pieces that are visited, and condition 1 fails in some of them.

**Two things that remain hard:**

- **The range.** With inputs that are always positive, a sum leaves every bounded region, and the network was trained in one. The promise needs a condition on the inputs ("while |s| ≤ S"), or a law that keeps without growing.
- **The rounding.** As a computer runs it, each step adds some 1e-14 along what is kept, and nothing removes it. If the errors of the two runs are bounded apart, claim 10 cannot hold in those directions. There are two ways out: that the operations are exact (for example with fixed point), or that **both runs make the same operations in the same order, so that they round in the same way** and their states stay equal. The second does not serve as it is for a short program, because it replaces 64 units by one formula and rounds in another way. Only the difference between both roundings matters, and we have no bound for it better than the sum. Without that, what can be promised is a number of steps: with 1e-14 at each one and a margin of 0.01, some 10¹².

## 9. An experiment with spare memory (idea, no design)

The review proposes the same law with 2, 4, 8, 16, 32 and 64 numbers of memory. It is the right question, because with 2 there may be nothing left over.

**Part of the answer is already in the repository:**

| Known | Where |
|---|---|
| Spare memory hardly disturbs the extraction. With unused memory added, the number of variables found is the same in 40 of 45 | [HIDDEN_EVAL.md](HIDDEN_EVAL.md) |
| **The size of the memory alone does not forbid the proof.** Two networks with 32 numbers of memory and a law of one variable were proved for every length. They had as many hidden units as memory | [SHADOW.md](SHADOW.md), section 4 |
| With 16 numbers of memory, 0 of 4: two networks with 16 hidden units and two with 64 | The same |
| In sequences, a small change of the whole memory dies in 17 of 18 networks. In the other one, *Product C*, something stays | SHADOW.md, section 10 |

So "more memory, more difficult" is too simple. The hidden units, or how many directions are lost in them, may matter more than the size. With 8 networks this is only a suspicion.

**What to settle before a design:**

- **Change the memory and the hidden units apart.** In the table of the review only the memory changes. With 64 hidden units and 64 numbers of memory the relation between the two also changes, and we already suspect of it.
- **A control that does not depend on the training.** With more memory the training and the number of weights change too. So take also the networks of 2 and add unused memory, mixed with the rest ([hidden.py](hidden.py) does it). The function is the same and we know what is left over.
- **Measure each stage apart:** variables, program, error along and across, proof. If only proofs are counted, the present verifier decides the result, not the network.
- **At least one law that keeps something.** None of the networks that we have is of this kind.
- **First, *Product C***, with the networks that we already have (section 10).

That the memory has 2 numbers and the law 2 variables does not prove that nothing is left over: the map between them could be not invertible somewhere. It can be checked with the slope of E, and we have not done it.

## 10. Product C: what the saved data already say

The review asks if what stays in the memory of *Product C* changes its later answers. It had been measured, in 4,000 sequences, throwing the memory away and starting again from the state of the program ([SHADOW.md](SHADOW.md), section 2; [numbers](results/shadow_look.json)):

| Steps after the change | 0 | 1 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Difference in the memory, as part of its size | 0.34 | 0.21 | 0.16 | 0.16 | **0.16** |
| Difference in the output | 0.014 | 0.017 | 0.005 | 0.0023 | **0.0021** |

- **Something stays in the memory and it hardly touches the output:** 0.0021, when the distance allowed in the proofs is 0.15. So, in what was measured, the program is not missing a variable that matters.
- **But it does not go to zero.** From 8 to 16 steps it goes down very little. We do not know what happens after 16, nor in the worst case: these are sequences, not a proof. And the state of the program was that of the **true** law, not that of the extracted one.
- **It is not the case of claim 15, as an earlier version of this page suggested, but the opposite one:** its law forgets and what stays is across. It is claim 17, and it asks for two things: a bound Q for what stays, and that μ is small.

**Why our proof could not do it.** It asks for a box that comes back in **all** the directions. Along something that stays, a box never comes back smaller. Claim 17 does not ask for that. But a bound Q for every length still has to be proved, and that is the difficult part: something that stays may also grow slowly.

**Smallest experiment** (not approved): in *Product C* only, find the direction that stays, follow it for 1,000 steps and more, and see (1) if it stays in a bounded interval, (2) if it takes separate values or any value, and (3) how much it moves the rest, which is μ. If it grows without limit or μ is not small, claim 17 is of no use for this network. It is one network and minutes of one core.
