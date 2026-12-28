# What has to be observed to know a mechanism, and what cannot be known

2026-12-27. Asked by the owner: *what do we have to observe of a system that computes to rebuild its inner mechanism without doubt, and what part of it can never be recovered?* Theory and literature. **Nothing was run.** Lean: [Mechanism.lean](Theory/Mechanism.lean), no `sorry`, usual axioms.

Sections named "COMMON" are of `COMMON.md`, and `swap.py` and `ask.py` are of `research/INV-03`, in the branch `inv-03-wide-night`.

## 1. The answer

The question has a hidden premise: that the mechanism is one thing that is hidden. We have all the weights, so nothing is hidden. What is missing is not information: it is **what counts as the same mechanism**. "Mechanism" is four things, and each one has its own answer.

| Part | What it is | What has to be observed | Is it one? |
|---|---|---|---|
| **Law** | Which pasts the machine keeps apart, and what each does to the future | Answers only | **Yes**, up to a change of names. And it is stable: networks within ε keep the pasts apart by the same amounts, within 2ε |
| **Address** | Where in the memory the law is written and read | The memories that it reaches **and** what later answers feel | **Yes, only with both.** With one of them, no: section 3 |
| **Reserve** | What it would do from memories that it never has | The weights, or changing the memory | It is one, but **no behaviour says anything of it**, and it is not what the network does |
| **Operations inside one step** | In which order and in which pieces it is calculated | For any machine, nothing is enough. For a ReLU step, the step itself: each unit leaves a fold | **No** in general, until somebody says which rewritings count as the same ([INVARIANCE.md](../research/INV-01.07/INVARIANCE.md)). **Yes in ReLU steps**, up to order, scale, side, and units that fold in the same place (corrected the same day: `operations_seen`, [Folds.lean](Theory/Folds.lean)) |

What can never be recovered, whatever is observed: names and scale of the numbers; which of two equal ways of cutting one step is "the real one"; and any difference under 2ε, if ε is the tolerance. From answers alone, also the address and the reserve.

## 2. What is proved (Lean)

| Theorem | Says | Whose |
|---|---|---|
| `whole_swap_says_nothing` | Two machines with equal answers. Put in one the **whole** memory of another past: it gives what the other machine gives | Known in substance: Nerode; Sontag 1998, theorem 30 of section 6.8; Tanyel and Ayvaz 2026, proposition 4, for one network |
| `same_pasts_joined` | They keep apart the same pasts | The same |
| `distance_of_pasts_near` | The same with a tolerance: 2ε | Two lines. Not found written |
| `never_reached_is_free` | For a memory that is never reached, a machine with the same behaviour can answer anything | Plain |
| `passes_of_rest_unused` | **Any** network: the exchange test of COMMON 17 passes if what the exchange leaves out is unused. Nothing is asked of *what it reads* | Ours, short |
| `straight_first_half_iff` | If answers are a straight function of the memory, the second half of the test (change all the rest) passes by itself | The same |
| `Decoy.passes`, `Decoy.copy_unused` | **A network where both halves pass, exactly, for every pair of pasts and every future, and the number that is read is used by nobody** | The idea is the illusion of Makelov and others 2023, and "parasite features" (Sutter and others 2026). That it passes our two halves: ours |
| `one_read`, `one_exchange` | If the exchange reads nothing unused, its effect is one. If it also writes only where the network goes, and nothing unused is reached, the exchange itself is one | Linear algebra, near to Kalman's decomposition |
| `balanced_read`, `balanced_write` | The directions of (covariance of memories) × (slopes of later answers) meet both conditions, without knowing any program | Known: balanced truncation; ACE |

## 3. What this changes in what we had said

**The "96 %" of the exchange test.** The test finds its directions V (read) and U (write) *by training them to pass the test*. It shows that a copy of the number of the program is in the memory in a straight way, and that there is a push that moves the answers as the program says. That is more than a correlation. It does **not** show that the network uses what V reads. The sentence of COMMON 17, "the program names a real part of the memory, and the network uses it", is stronger than its proof, and is not yet earned. We do not know if any of our networks is a case of `Decoy`: it has not been looked at. (The 96 % itself is not in the repository; the development numbers of COMMON 17 are.)

**The "9 of 12 nearer to its network than to a twin".** `ask.py` sees only answers. So it shows that the program follows the particular *law* of that network, with its errors. It is good evidence against "we only find the task again". It is no evidence about address or operations.

**"Networks with the same function and different mechanism on purpose."** With `ask.py` this experiment does not have to be run: a method that sees only answers gives the same to equal functions. With `swap.py`, `Decoy` against the same machine without the copy shows that passing does not tell them apart.

**A trap in the other direction.** To ask that a changed memory must always be natural takes away what the experiment can teach about the reserve. A natural memory answers as some past does, and the only news is *which* past: that is the address. An unnatural one says what the network would do, and not what it does. Both are worth having, with their name.

**Wrong idea of ours, on the way.** "Probes fail by what is reached and not used, and exchanges by what is used and not reached" (two blocks of Kalman). In `Decoy` both blocks have dimension 0. The right sentence: *what is read is fixed only where the network goes, and what is written is fixed only up to what the network ignores.*

## 4. The "modest theorem" is false as it was written

> "If the task has a short program, the method finds it and proves it at a cost that grows with that program and not with the network. If not, it says so."

What takes its place is in [DECOMPILE.md](DECOMPILE.md), sections 3 and 4.

**It would give P = NP** (deduction on paper. Added 2026-12-28: the central step, that to know if the program `0` is right decides the formula, is now in Lean for a very near network: `Hard.right_iff`, [Hard.lean](Theory/Hard.lean)). Take a formula with m clauses of three different variables, and a ReLU network that keeps its last n inputs, with bᵢ = max(xᵢ, 0). With cⱼ = min(1, sum of the three literals), it answers

  y = relu( Σ cⱼ − (m − 1) − m · Σ min(bᵢ, 1 − bᵢ) ).

- If the formula has no solution, y = 0 always. Rounding every bᵢ moves Σ cⱼ by at most m · Σ min(bᵢ, 1 − bᵢ), and at whole numbers Σ cⱼ ≤ m − 1. **So the program is "0", the shortest that exists.**
- If it has one, some inputs give y = 1.

With a tolerance under 1/2, a method that always ends in a time that is a polynomial of the network and of the shortest program, with a proved program at most c times longer than the shortest, would decide the formula: only finitely many programs are that short, and it is enough to see if the one given is always under 1/2. So **a short program is not enough**. The hidden cost is to be sure that no rare input wakes something up. That verifying ReLU networks is NP-complete is known (Katz and others 2017; Sälzer and Lange 2021). What it adds here is that asking for a short program does not save us.

**What may be true** (hypothesis): the cost follows how many reached states can be told apart by a ruler in which the network forgets, with their *room*. `at_least` and `at_most` (COMMON 16) are the two halves for balls. It is a property of the network and not only of its program. The weights have to be read at least once.

## 5. Proposal: the address without training

- **S** = covariance of the memories reached. **G** = mean of JᵀJ, with J the slopes of the next answers with respect to the memory.
- V and U = the first d left and right eigenvectors of S·G, scaled so that V·U = 1. d is the number of numbers of the program.
- Only one thing is fitted: the straight map of d numbers between V·h and the numbers of the program. Then the same test of `swap.py`.

**This is not a new method.** S·G is balanced truncation (Moore 1981; with slopes, CoBRAS, Otto and others 2022), and Schiffman 2026 (ACE) uses the same two matrices in transformers, cites Kalman, and exchanges what it finds. ACE reads and writes with the same directions, QQᵀ. *Deduction:* if something unused moves together with the number, QQᵀ reads it too and spoils a right exchange, and V, U apart do not. **What was not found:** to use them to test a program that came only from answers, in recurrent networks, for every future. "Not found" is not "new".

### Smallest experiment. Design, not approved, not run

Networks: the 54 of COMMON 17 with memory in their program (already seen: development). Each one also with a **planted decoy**: a copy of its used memory that nobody reads, and a path that is never used, all mixed by a random invertible matrix. Same function, and we know what is unused.

| Arm | Its role |
|---|---|
| Trained V, U (`swap.py` as it is) | What we have |
| V, U of S·G | The proposal |
| QQᵀ of ACE | The nearest work |
| Most movement (PCA) | Rival |
| V, U of S·G, with the numbers of the program of **another** law | Must fail |

| | Asked | Refuted if | Prediction |
|---|---|---|---|
| Without training, usual error within .1 | 3/4 of the networks where the trained one is | under 1/2: then our evidence of section 17 rests on the training | 80 % |
| Planted decoys: part of what V reads that is unused | S·G under 1 % in all | over 1 % in any | trained: over 10 % in most |
| Eigenvalues that matter (99 % of the sum) = numbers of the program | 2/3 | under 1/3 | 70 %. The bent memories fail |
| Program of another law | fails in 9 of 10 | passes in 1/4 | fails in all |

If the trained test does **not** read the decoys, the danger of section 3 is real in theory and small in practice, and that is written too. After it, and only if it passes: new networks, frozen, with the seed from the commit.

**The ten transformers of the review** come after this. To join each program with its network needs only answers (it works when the error of the program is under half the distance between networks), so it is a test of the law. To make it a test of the address, predict from V and U what happens when only *part* of the memory is changed, in networks with **equal** answers.

## 6. Limits

- Sontag's theorem gives a one to one map between states, and not always a continuous one. A counterexample: an angle kept in [0, 2π) or on a circle. (*Deduction, on paper:* if the reached sets are closed and bounded, steps and answers are continuous, and different states have different futures also on the border, it is continuous in both directions.)
- Inside one fixed kind of network, answers may say almost everything: for x′ = σ(Ax + Bu), generic, equal answers mean equal weights up to order and signs (Albertini and Sontag 1993). It fails with spare units, and small errors in the answers can be large in the weights (Petersen and others 2021). No such theorem was found for GRU or LSTM. So "answers never say the address" is true for *any machine* and not for *one fixed kind without spare parts*.
- `one_read` and `one_exchange` ask for exact conditions. With S and G measured, "unused" becomes "little used", and there is no theorem here for that.
- S·G sees straight directions. If the number is written in a bent way, it needs more directions than the program has numbers.

## 7. Literature

T = the statement was read at the source, by us or by a search agent. A = abstract. Three searches on 2026-12-27 (arXiv, OpenAlex, web); proofs and most appendices were not read.

| Work | What it gives | What it does not |
|---|---|---|
| Schiffman 2026, [Algorithmic cores](https://arxiv.org/abs/2602.22600) (T) | **The nearest.** Kalman's decomposition for networks, S and G, exchange, the same core in networks with other weights | No program from answers, no proof, one Q to read and write |
| Sutter and others 2026, [Parasite features](https://arxiv.org/abs/2611.26711) (T in part) | Trained straight maps can find a feature "regardless of any causal relationship" | No exchange of the rest, no cure by S and G in the part read |
| Makelov and others 2023, [Illusion](https://arxiv.org/abs/2311.17030) (T in part); Wu and others 2024, [Reply](https://arxiv.org/abs/2401.12631) (T) | The construction of `Decoy`, and the dispute about it | Different directions to read and write |
| Sutter and others 2025, [Non-linear dilemma](https://arxiv.org/abs/2507.08802) (T) | With any map, every algorithm matches every network | Straight maps |
| Méloux and others 2025, [Identifiable?](https://arxiv.org/abs/2502.20914) (T in part) | Many circuits and algorithms fit one small network perfectly | A theorem |
| He and others 2026, [The price of knowing](https://arxiv.org/abs/2611.08469) (T in part) | A claim can be certified only if some action tells it from its rivals | Which actions are natural |
| Tanyel and Ayvaz 2026, [Whose effect is it?](https://arxiv.org/abs/2611.05033) (T in part) | Copying the whole state at a cut is the same as changing the input | That nothing more is learned from it: it is said near, not as we say it |
| Grant and others 2025, [Divergence](https://arxiv.org/abs/2511.04638) (T, main text) | Changed memories are often not natural; some of that is harmless | The other half: what is lost if they always are |
| Hamadouche and Hussain 2026, [Compression](https://arxiv.org/abs/2607.05457) (T in part) | Moved and not felt; felt and seldom visited | Interpretation |
| Otto and others 2022, [CoBRAS](https://arxiv.org/abs/2207.14387) (A) | S·G with slopes, with V and U apart | Networks |
| Sontag 1998, [Control theory](http://www.sontaglab.org/FTPDIR/sontag_mathematical_control_theory_springer98.pdf), section 6.8 (T) | The law is one, up to names | Tolerance, continuity |
| Albertini and Sontag 1993, [discrete time](https://www.math.unipd.it/~albertin/8.pdf) (T) | Answers give the weights, in one kind of network | GRU, LSTM, spare units |
| Petersen and others 2021, [Topology](https://arxiv.org/abs/1806.08459) (T) | Near answers do not mean near weights | |

**Not read, and to read before calling anything ours:** the thesis of Jeevash on joint exchange tests ([zenodo](https://doi.org/10.5281/zenodo.24555439), only its abstract), and the first versions of Schiffman.
