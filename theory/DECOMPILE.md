# A network turned into a program, with a proof for every stream and every intervention

2026-12-28. Lean: [Decompile.lean](Theory/Decompile.lean), [Linear.lean](Theory/Linear.lean), [Reach.lean](Theory/Reach.lean), [Axes.lean](Theory/Axes.lean), [Window.lean](Theory/Window.lean), [Wide.lean](Theory/Wide.lean), [Ball.lean](Theory/Ball.lean), [General.lean](Theory/General.lean), [Exact.lean](Theory/Exact.lean), [Extract.lean](Theory/Extract.lean), [Shortest.lean](Theory/Shortest.lean), [Folds.lean](Theory/Folds.lean), no `sorry`, usual axioms. Experiments: [MOVED.md](../research/INV-03/MOVED.md), and the second way, that is better, in [READOUT.md](../research/INV-03/READOUT.md) and, for larger memories, [BALL.md](../research/INV-03/BALL.md). What each word means: [MECHANISM.md](MECHANISM.md).

## 1. The answer to the question of the project

*Can we extract by a machine what a network has learned, as a program that is independent, readable and verified?*

| Part of the question | Answer | What it rests on |
|---|---|---|
| Is there a program? | Exact answer, for every machine with a continuous step and a bounded closed memory, of any size and kind: there is a finite program as near as one wants, right for every stream and right again after any change of the memory, **if and only if the past inputs decide the answers** | Lean, `exactly_those` |
| Can a machine find it, always? | **Yes, in principle.** There is a procedure that takes any network of a very wide class and any tolerance. If the past inputs decide its answers, it ends with a program, the proof that it is right, and the proof that no shorter one is. If they do not, some tolerance is out of reach for every program. It is far too slow to be used | Lean, `every_network`; section 2 |
| Does the practical method have a hole? | In principle, no: the graph of classes with small sets closes as finely as one wants **if and only if** the machine forgets. How many classes it needs, and whether an ellipse is good enough, is another matter | Lean, `graph_iff_forgets` |
| Can it be short, and proved for one trained network? | Yes in small ReLU networks: found without the law, and accepted by the kernel of Lean for every stream and any number of changes in the memory | Lean, `decompiled`, and the count in MOVED.md |
| And a network that was not trained for this? | **Yes, in 16 of 36 new ones** with 4 numbers of memory, exactly as they were trained (12 were asked before looking, 13 predicted). No wrong program was accepted. Fifteen by the evaluator of Lean, one also by its kernel | Lean, `original_as_program`, and READOUT.md |
| And with a larger memory? | **In part, and not in a way that can be trusted to work.** 15 ordinary networks of 16 numbers have a full proof (18,705 classes each, by the compiled checker of Lean, and 150 wrong programs or networks rejected), and 2 of 32 that were trained to forget. But the three evaluations written before gave 1, 1 and 0 of 16, and 5 were asked: 13 of the 15 came after mending the method | Lean, `ball_sound`, `wide_sound`; BALL.md; READOUT.md, section 5 |
| And networks that learned real measures? | **No: 0 of 6.** They do not seem to have a short mechanism inside | READOUT.md, section 4 |
| And if the network is built for it? | **Yes, and the proof is cheap**: a cascade whose units each keep one number and forget. One look at each unit, for every stream and every change in the memory. In the evaluation written before: as good as a GRU and an ordinary ReLU network in 6 of 6 series (but a line was better in 4), under 5 % in 7 of 12 laws (9 were asked), a program accepted by Lean in 41 of 54 (43 were asked), no wrong one. Not useful by its criterion, not refuted: [INV-04](../research/INV-04/README.md), section 4 | Lean, `sound`, `cascade`, `mix`, `loses_nothing` |
| And a copy with few digits, of a network trained as usual? | Yes, if it forgets, or if it has a window (a transformer): for every stream. A copy is not a shorter program | Lean, `every_copy`, `every_windowed`, `convex`; [INV-05](../research/INV-05/README.md) |
| How many digits, and who checks it? | A formula gives the digits, and one checker is for GRU, LSTM and transformers. For all texts at once, in networks trained as usual they are too many. For the text that is read, 5 or 6 digits: the copy carries its own guarantee | Lean, `Any.sound`, `Any.upto`, `Any.every_stream`; [INV-06](../research/INV-06/README.md). `Live.sound`; [INV-07](../research/INV-07/README.md) |
| And a short program, always? | **No, and no method can**: for each `n` there is a network with `n` numbers and no program under `n` bits, in any language | Lean, `some_network_is_its_own_program` |
| And a **short program** of a model of any size? | Not a proof for every input. A limit to how often the program can be wrong, that does not depend on the size | Lean, `tests`, and `rate` when it is wrong sometimes. Tried with a letter model of 410,720 numbers: the short program says the same next letter in 46 % of the cases at least, and a plain table does better: [INV-08](../research/INV-08/README.md) |
| And the operations inside a step? | In ReLU steps they are **not** free: units with a fold of their own can be seen, up to order, scale and side | Lean, `operations_seen`. Known in substance |

**So the question has two answers, and they must not be mixed.** *Is it possible?* Yes, for every network of the class whose past inputs decide its answers, and only for those: a theorem. *Can we do it today with a given network?* For small ones that learned a law, in part of the cases. It is not shown for large models, nor for networks that learned real data. The general procedure proves that nothing is out of reach. It does not bring it near: its work is exponential.

## 2. The procedure that never misses

`Extract.lean` and `Shortest.lean`. **The class**: a memory of any size, with each number kept in a range; inputs between -1 and 1, one or many; a step and an answer made with `+`, `*`, fractions, and any increasing function that can be computed as near as one wants. ReLU, `exp`, `1/x` and the square root are there, and with them `tanh` (`tanh_is`). So sigmoids, the gates of an LSTM, attention over a window and layer normalization can be written, although only `tanh` has its lemma. A program is a machine of the same class.

**What is asked of a program** (`Good`, with a promise `k`): alone, from its start, it is within ε of the network for every stream of every length. And if the memory of the network, the state of the program or both are changed for any other, it is within ε again after `k` inputs, and for ever.

| | What it says |
|---|---|
| `verdict` | For **any** network, program and `k`, and ε < ε₂: it always ends. Yes: right within ε₂, for every stream and every change. No: not right within ε. Both are proofs (`verdict_yes`, `verdict_no`). Nothing is asked of the network: it can be one that never forgets |
| `extract_right` | Go along any list of programs, in the order that the reader prefers. The first yes is right, and nothing before it was. **So "readable" is not something that we decide: it is the order that is given** |
| `shortest_right` | With all the programs by length: right within ε₂, and no shorter one is right within ε |
| `shortest_ends` | It ends for every tolerance **if and only if** the past inputs decide the answers |
| `every_network` | All together, and the other side: if they do not decide them, there is a tolerance that no program of the class reaches, with any `k` |

**Why it works.** The promise `k` is part of the program. With it, "for every stream of any length" is a question about `k` inputs and two memories: a closed bounded set of numbers. Small cells answer it, up to the space between ε and ε₂. Without the promise, a program that never settles could block the search for ever.

**What cannot be better.**
- The space between ε and ε₂ cannot be zero in this proof. It is the usual price with real numbers.
- No program can say beforehand, for every network, if the search will end. *Deduction, not in Lean*: for steps `x' = σ(Ax)`, that are in the class, whether all goes to zero is undecidable ([Blondel, Bournez, Koiran and Tsitsiklis 2001](https://www.mit.edu/~jnt/Papers/J085-01-vb-satur.pdf), Theorem 2.1), and with no input and an answer that measures the memory, that is our condition.

**What it does not say.**
- *That there is a program shorter than the network.* The network itself is in the list. If nothing shorter is right, what comes out is the network, and that is an answer too: there was nothing to simplify, in this language.
- *That it can be run.* `verdict` runs: four small cases are checked each time that the file is built, two yes and two no. The list of all the programs is already too large for programs of a few symbols. That is why the rest of this work looks for the program in another way and only proves it.
- *Anything about floats on a chip*, or inputs out of the range.

## 3. The certificate

A network has memory `h`, a program has a few numbers `z`. The certificate says where the program lives inside the network: **h = E(z) + rest**, with the rest in one fixed box `K`.

If from any `z` allowed and **any** rest of `K`, one step leaves the numbers allowed, the rest in `K`, and the answers within ε, then (`every_intervention`):

- the program, running alone, is within ε of the network for every stream of every length;
- the same after **any** list of changes inside the memory, at any moment: put another number (`setNumber`), or change all that the program does not know (`setRest`). The network does what the program says;
- so the exchange test between two pasts is not a test any more: it is true for every pair and every future (`every_exchange`).

One step is checked, and all the lengths come with it. This is why it is a proof of the *mechanism between steps* and not only of the answers.

**The checker** (`check`) uses whole numbers only. It cuts numbers and input in pieces and, in each piece, follows the step with sums of symbols (affine arithmetic). `sound` proves that what it accepts is true, and `decompiled` puts all together for one network. The search that finds program, address and box is in Python and is not trusted.

**The price.** The work is (pieces of the numbers of the program and of the input) × (weights of the network). It is exponential in the numbers of the **program**, and not in the size of the memory. This replaces the "modest theorem", which would give P = NP: here nothing promises that the check says yes.

### The second certificate: the program reads

The first certificate asks the network to keep in a box all that the program does not know, and ordinary networks do not. So it had to be moved, and that is what lost most. The second one turns the arrow round.

- The program **reads** the memory: z ≈ Φ(h). Nothing is asked of what Φ does not read (`Reading`, `every_move`).
- The program is a **linear machine**: z' = A(x) z, answer c(x) z. All that bends is in the reading and in the input. Every machine is one, with enough numbers (`every_machine_is_linear`): what matters is that few are enough.
- The memories are those that the network can reach, covered with cells: cells of the memory if it is small (`reach_sound`), or classes of the last inputs if it is large. With one rough box this works if the network was trained to forget (`window_reading`, `wide_sound`). With a set of its own for each class, a centre, lines and an ellipse, it works also in ordinary networks (`ball_sound`).
- What is proved is of the network that was saved after training, number by number (`original_as_program`).

What is lost: the exchanges that are proved are with memories that the network can have, and not with any point of a box.

## 4. The barriers, one by one

What we had written as "it cannot be done", looked at again.

| Barrier | What is really impossible | The way round | State |
|---|---|---|---|
| To verify a ReLU network is NP-complete | To do it fast for **every** network that somebody gives | Only the memories that it can reach have to be looked at, and they are few | Works in part: READOUT.md |
| A box for the rest does not close in ordinary networks (0 of 36) | Nothing: they keep things that no answer needs | No box for the rest: the program reads, and asks nothing of what it does not read | Done, in networks with 4 numbers of memory |
| The cells grow with the memory: 32 numbers are out of reach | Cells **on the memory** | Classes of the last inputs, that decide the memory if the network forgets, each with its own set | Done in 15 ordinary networks of 16 numbers, of the 48 tried, 13 of them after mending the method; with 32 if trained to forget; ordinary ones of 64 not yet |
| Large models | A proof for every input at a reasonable price, with what is known today | Limits by chance: they follow the number of tests, not the size | Theorem only |
| Operations inside a step "have no single answer" | It is true for functions in general, and for units that fold in the same place or never fold | A fold shows its unit | Theorem only, not used on a network yet |
| Machines that never forget | A **finite** program that agrees again from any memory | Programs with real numbers: `every_intervention` does not ask to forget | A counter with an exact step is an example. Not explored |

## 5. The general theorems

Let the memory and the inputs be compact metric spaces, and the step `F` and the answer continuous.

- **Forgets**: two histories without beginning, with the same inputs, end in the same memory. It is the echo state property.
- `Forgets.window`: then some number `k` of inputs is enough for every memory and every stream. (By compactness: if not, the histories that fail for each `k` have a limit that never forgot.)
- `every_machine_that_forgets`: for every ε there are finite tables `f`, `g` and a reading `r` of the input in finitely many letters, so that the program alone is within ε for every stream; and after **any** change of the memory of one or of the state of the other, they agree again after `k` inputs.
- `only_those`: if such programs exist for every ε, two memories with the same past inputs cannot be told apart by any future.
- `exactly_those` closes the gap between those two: such programs exist for every ε **if and only if** two histories with the same past inputs give the same answers. The memory may keep other things for ever, if no answer shows them.
- `graph_iff_forgets`: a finite graph of classes of recent inputs, each with a set of memories smaller than δ, that no step leaves, exists for every δ **if and only if** the machine forgets. It is the method of `Ball.lean`, without the ellipses.

So what is outside is known too: a machine whose answers depend for ever on how it began (a switch, a counter, a wheel that turns by its own angle). For those no finite program agrees again from any memory. A program with real numbers can.

A transformer with a window of `k` symbols is inside, and there it is plain: the table of all its windows. **That shows what the theorem is worth**: the table can be larger than the universe. It says that nothing in a machine that forgets is beyond a program. The short program is a different question, and only the certificate answers it, one network at a time.

- `tests`: if the program is wrong in a part `p` or more of the cases, `N` cases drawn by chance are all right with probability exp(−pN) at most. For example, with 10,000 tests that are all right, "wrong in 1 of 1,000 or more" has at most .005 % to look like this. A case can be an input **and** a change inside the model. The program must be fixed before the tests are drawn. It says nothing about rare cases, or about inputs of another kind.
- `original_network` joins both: a proved program for the moved network, and tests between the moved one and the original.

## 6. What is not new

"Not found" is not "new". Three searches on 2026-12-27, abstracts and the parts needed.

| Ours | Already known |
|---|---|
| Sets that a step does not leave prove every length | Classical. For networks against automata: Burciaga 2026, [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284), with finite states, boxes and floats |
| Programs taken out of trained networks and proved for every length | Papazov and others, November 2026, [Differentiable Exact Learning](https://arxiv.org/abs/2611.21486): a kind of network made for it, finite states, the proofs checked by people and in part by machines |
| `every_machine_that_forgets` | The echo state property is of Jaeger 2001. That recurrent networks with small weights are near machines with a finite window: Hammer and Tiňo 2003 (cited from memory: the source could not be opened today). Here the weights need not be small, and it is written in Lean |
| `ball_sound`: a set for each class of recent inputs | One quadratic form for each node of a graph of past choices, for switched **linear** systems: [Philippe, Essick, Dullerud and Jungers 2016](https://arxiv.org/abs/1503.06984), and before them Lee and Dullerud 2006 (cited from memory). For recurrent networks and unbounded streams, intervals: [Xie and Alanwar 2026](https://arxiv.org/abs/2611.39810). Not found: the same for ReLU networks with an input, carrying a program, with a checker proved in Lean. The search was short |
| `exactly_those`, `graph_iff_forgets` | Near the theory of fading memory and of finite abstractions ([Moor and Raisch 1999](https://www.rt.tf.fau.de/FGdes/scl1999_moor_raisch.pdf)). The two "if and only if" were not found written so, but nobody of that field would be surprised |
| `verdict`: yes or no, up to a small space | δ-complete procedures: [Gao, Avigad and Clarke 2012](https://arxiv.org/abs/1204.3513), and for "for all" questions [Kong, Solar-Lezama and Gao 2018](https://arxiv.org/abs/1807.08137). They are for bounded questions. Ours turns "every length, every change" into one with the promise `k` |
| `shortest`: go along all the programs by length | An old idea: Solomonoff, Levin, Kolmogorov (cited from memory). That the shortest program of a text cannot be computed does not touch this: here a candidate can always be judged. Not found: a procedure for trained networks, with every length, changes in the memory, "no shorter one", the exact condition to end, and a proof in Lean. The search was short: one of the services was at its limit |
| `tests` | The rule behind exact binomial limits. For interventions in language models, with better limits: Asiaee 2026, [Certified Interventional Fidelity](https://proceedings.mlr.press/v337/asiaee26d.html), on GPT-2 Small |
| `fold`, `operations_seen` | Rolnick and Kording 2020, [Reverse-engineering](https://proceedings.mlr.press/v119/rolnick20a.html); Phuong and Lampert 2020, [Functional and parametric equivalence](https://cvml.ista.ac.at/papers/phuong-iclr2020.pdf); Albertini and Sontag 1993. They go further, to deep networks |
| Networks trained so that a proof is easy | Certified training, and networks that contract by construction. For properties, not for a program |

**What was not found together**, and is what we claim to add: a recurrent network with numbers (not finite states), its program found without the law, and a theorem of a proof assistant that covers every stream **and** every number of interventions; and moving an ordinary network, with only its own answers, until that theorem can be had.

## 7. What it would change outside, if it grows

Consequences, not results. Today it reaches ordinary networks with 4 and with 16 numbers of memory, not all of them, and with 32 if they were trained to forget.

- **Control, medicine, anything that has to be certified.** The proved program can be what runs: a line that a person can read, with a limit for every stream, and not only for the ones that were tested. The network is needed only to find it.
- **Cost.** A program of three lines instead of a network runs in the smallest chip.
- **Science.** A network trained on measures gives a law with an error limit against the network. Whether the law is right in the world is still for the measures to say.
- **Networks that carry their proof.** A weights file with its certificate: who receives it does not have to trust who trained it, and only runs the checker.
- **Trust in large models.** From here comes a limit, not a proof: "this explanation, with these interventions, fails in less than 1 of N". A model that hides something for a rare signal passes those tests. This work does not solve that.
- **What it does not give.** That the network learned the right thing. The proof says that the program *is* the network, with its faults.

## 8. Limits

- ReLU networks with one step of that form, programs of one to three numbers, one input between −1 and 1. In the first way the weights are rounded to 1/80,000 and the rounded network is the one that is proved; in the second they are exact.
- `eps` is what is proved, and it can be large. A certificate that closes with a large ε is worth nothing, and MOVED.md does not count it.
- The changes covered are those of the numbers in their range and of the rest in its box. A memory outside is not covered.
- The theorem is about exact arithmetic, not about floats on a chip.
- The program found is not always the shortest, and its form (a reading of degree 2, polynomials of degree 3 of the input) is given by us.
