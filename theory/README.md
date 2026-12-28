# Theory

What is known without running anything, or with a counterexample. Check the proofs: `cd theory`, `lake exe cache get`, `lake build`.

## The theory in one page

It joins what the three investigations found. Each part says what it is.

| Question | Answer | What it rests on |
|---|---|---|
| **What can be recovered?** | What the futures tell apart: a state, up to a change of names. Not the operations | Known (Myhill-Nerode). It explains the negative results of INV-01: with all the inputs at once and one output, there is nothing else to tell apart |
| **What are the weights for?** | To prove, not to find | Our data: the search does as well without them (INV-02; 21 against 20 of 30 in [HIDDEN_EVAL](../research/INV-03/HIDDEN_EVAL.md)). Samples cannot speak of every length |
| **When is there a proof?** | Exactly when the program is right | Lean, `exists_invariant_iff` |
| **When can it be found?** | When the program is right **with room**. Then cells small enough find it. If it is wrong, a sequence shows it. Only the border is left | Lean, `cells_prove`. The idea is known (see the literature) |
| **How small?** | κ(θ + η) / (1 - l) at most the room, ε - e | Lean, `cells_prove_forgetting`, if one step brings states nearer. **Our networks do not meet this in one step**, so it is a guide and not a promise for them |
| **Can a trained network be turned into a program, with a proof?** | Yes, in small ReLU networks: every stream, and every number of changes inside the memory. In general there is always a finite program if the network forgets, but not a short one | Lean, `decompiled`, `every_machine_that_forgets`; [DECOMPILE.md](DECOMPILE.md) |
| **And if the network was not made for it?** | The program reads its memory and the network is not touched. 16 of 36 new networks with 4 numbers of memory | Lean, `original_as_program`; [READOUT.md](../research/INV-03/READOUT.md) |
| **And if its memory is large?** | A set of memories for each class of recent inputs. 15 ordinary networks of 16 numbers have a full proof (18,705 classes each, by the compiled checker of Lean, and 150 wrong programs or networks rejected), and 2 of 32 that were trained to forget. As a method it was refuted three times by its own criterion (1, 1 and 0 of 16, 5 were asked): 13 of the 15 came after mending it | Lean, `ball_sound`; [BALL.md](../research/INV-03/BALL.md) |
| **Which machines have a finite program?** | Exactly those whose answers are decided by the past inputs | Lean, `exactly_those`, `graph_iff_forgets` |
| **Can a machine find it, always?** | In principle yes, for every network of a wide class (any size; ReLU, tanh, gates, attention over a window): a procedure that ends exactly for those, with a program, its proof, and the proof that no shorter one is right. Too slow to be used | Lean, `every_network`; [DECOMPILE.md](DECOMPILE.md), section 2 |
| **And if the network is made so that its program and its proof come with it?** | A cascade of units with one number each, where every gate stays under a number less than one. One inequality for each unit proves it for every stream and every change of the memory, with one look at each unit: 100,000 units in 7 seconds. Every such cascade is proved by numbers near enough, and every machine whose past decides its answers has one as near as one wants. Quasi-recurrent networks, made by others, have this form | Lean, `sound`, `every_glass`, `loses_nothing`, `cascade`, `cascade_always`, `mix`, `Qrnn.sound` (a letter model of 410,720 numbers, checked in 3 seconds); [INV-04](../research/INV-04/README.md). The proof gives a network with fewer digits, **not** a shorter rule |
| **Does a network that remembers for long need its bound to be trained?** | **No.** An open sigmoid gate also lets in little, and its error is a part of what it lets in. The factor `1/(1 - ρ)` was of our bound and not of the network. The gates can read all the old memory: a GRU has this form, and what can fail there is only the loop between its units. Three letter models of 410,720 numbers, trained as usual: bound 96 before, .09 now, with 6 digits. The loop of a trained GRU does not close (367, and it has to be under 1) | Lean, `gate_near`, `convex`, `gru`, `sound_open`, [Gates.lean](Theory/Gates.lean); [INV-05](../research/INV-05/README.md) |
| **Which trained networks have a copy with few digits, right for ever?** | All those that forget, trained in any way; and all those with a window, as a transformer. How many digits: two rows below | Lean, `every_copy`, `every_windowed` |
| **Can every network be given a short program?** | **No, in no language.** For each `n` there is a network with `n` numbers and no program under `n` bits, and in that family fewer than 1 in 1,024 have one under `n - 10` bits. To be readable is a property of what was learned, and not of the method | Lean, `some_network_is_its_own_program`, `most_need_their_size`, [Counting.lean](Theory/Counting.lean). The argument is known (Kolmogorov) |
| **Is there a checker for every kind of network?** | **Yes**: GRU, LSTM, transformers, and mixtures, with the rounding of the chip. One rule for each operation. In networks trained as usual it says yes, but with more digits than the network has, but for short windows: 17 for a GRU and 8 letters, 35 for a transformer and 16 | Lean, `Any.sound`, `mean_near`, [Any.lean](Theory/Any.lean); [INV-06](../research/INV-06/README.md) |
| **Were those many digits of the network, or of our bound?** | **Of our bound.** It was one number for all texts, and it multiplied sizes without their signs. A copy that reads one text and carries its own guarantee, with signs, needs 5 digits in a GRU and an LSTM (100 letters) and 6 in a transformer (16). It does not use the network, and when it cannot tell it says so. The guarantee is for the text that is read, and not for all at once | Lean, `Live.sound`, [Live.lean](Theory/Live.lean); [INV-07](../research/INV-07/README.md) |
| **How many digits does a copy need, for all texts at once?** | `digits`, a formula with one look at each operation. For streams of up to `T` inputs, any network; for every length, if it forgets | Lean, `Any.upto`, `every_stream`, [Digits.lean](Theory/Digits.lean) |
| **Which part can be read?** | A unit has a formula of `k` terms in its own inputs exactly when what is left without `k` terms weighs little. In three letter models of 512 units: none, with 3 terms. A program with 3 terms in each sentence, taught by the network, says less than a plain table of the same size. A sentence on the last letters that holds for every past does exist at 99 of 100 places (16 letters in the middle, calculated and not in Lean), but most are used only once | Lean, `short_iff`, [Short.lean](Theory/Short.lean); INV-06; [INV-08](../research/INV-08/README.md); [INV-09](../research/INV-09/README.md) |
| **And if a program is not always equal to the network?** | How often, at least, in cases drawn in the same way: the inequality of Hoeffding, known. The size of the network does not appear | Lean, `rate`, [Rate.lean](Theory/Rate.lean); used in [INV-08](../research/INV-08/README.md) |
| **Can the cost of the general case be avoided?** | Not if P ≠ NP: to know if the program `0` is right for a ReLU network decides any formula of logic. A checker that is fast has to be allowed to say no to right programs, as ours | Lean, `Hard.right_iff`, `decides_sat`, [Hard.lean](Theory/Hard.lean). Known (Katz and others 2017), with another reduction |
| **Does one have to trust the compiler of Lean?** | Not for small networks: a trained GRU of 1,704 numbers is checked by the kernel alone, with the network written in the file | Lean, [Trained.lean](Theory/Trained.lean), [Small.lean](Theory/Small.lean) |
| **What does it cost?** | It follows what has to be remembered (variables and output), and not the size of the memory | **Hypothesis**, with one measure for it: 4.9 times more cells when they are half as large, and not 16. SHARP.md, section 18 |

## Theorems (Lean, [Certificates.lean](Theory/Certificates.lean) and [Cells.lean](Theory/Cells.lean))

They assume nothing of the network or of the program: only a pair of states, a step and an error of the output.

| Name | What it says |
|---|---|
| `exists_invariant_iff` | A relation that proves the program exists exactly when the program is right for every sequence |
| `exists_discrepancy_iff` | The same for a function V(h, z) that bounds the error and whose level is kept. So V proves no more than a relation |
| `rounds_safe` | In a proof by rounds of k steps, no state of the relation has a future out of the limit. One such future refutes the relation, whatever its shape |
| `mixed_state` | One shape for all the states holds every state of the program with every rest |
| `worst_least` | The largest error of any future is the smallest V that never grows |
| `cells_sound` | The cells reached from the start are a proof if their outputs are near |
| `cells_prove` | If the program is still right when each step is moved by θ + η, cells of size η with bounds that go θ too far prove it |
| `cells_prove_forgetting` | If one step brings states nearer, how small the cells must be |

In [Rounds.lean](Theory/Rounds.lean), for the wide networks ([WIDE_NIGHT.md](WIDE_NIGHT.md)):

| Name | What it says |
|---|---|
| `begin_then_rounds`, `near_after_steps` | If the first j inputs enter a relation that comes back every k steps, and the outputs are near after each step, the program is right for every length |
| `relu_band` | A ReLU is a line of any slope between 0 and 1, plus something between 0 and its value at one end |
| `product_in_cell` | The product of two inputs in their cells is a straight function, but for (half width)² |

These are known facts of simulation relations and invariant sets, written for our case. They are not new.

Those of [Decompile.lean](Theory/Decompile.lean), [Extract.lean](Theory/Extract.lean), [Shortest.lean](Theory/Shortest.lean), [Exact.lean](Theory/Exact.lean), [General.lean](Theory/General.lean) and [Folds.lean](Theory/Folds.lean) are in [DECOMPILE.md](DECOMPILE.md), with what was known, and those of [Mechanism.lean](Theory/Mechanism.lean) in [MECHANISM.md](MECHANISM.md).

For any kind of network ([UNIVERSAL.md](UNIVERSAL.md)):

| Name | File | What it says |
|---|---|---|
| `table_of_a_network_that_forgets` | [Universal](Theory/Universal.lean) | A network whose answers forget is a finite table, for every length |
| `tube_holds`, `links` | [Universal](Theory/Universal.lean) | Network near table and table near program: network near program |
| `every_network_to_a_length` | [Lengths](Theory/Lengths.lean) | Any network with continuous steps, up to a chosen length, is a finite table. Compactness, not new |
| `a_program_or_few_sequences` | [Sizes](Theory/Sizes.lean) | One program of a closed form is right for every sequence, or finitely many sequences kill them all |
| `nest_holds` | [Nest](Theory/Nest.lean) | If n inputs take a set into itself, and the network is in it in its first n moments, it is in it for ever |
| `ladder` | [Nest](Theory/Nest.lean) | What n inputs do from a proved nest is true of the network at every later moment: a smaller nest, or an output near the table |

What all kinds of network have in common, one certificate for all the smooth ones, and a search with two answers for every network, also those that never forget: [COMMON.md](COMMON.md), sections 12 to 19 ([Noise.lean](Theory/Noise.lean), [TwoAnswers.lean](Theory/TwoAnswers.lean), [Fastest.lean](Theory/Fastest.lean), [Wall.lean](Theory/Wall.lean), [Sampled.lean](Theory/Sampled.lean), [Recent.lean](Theory/Recent.lean), [Cover.lean](Theory/Cover.lean), [Chain.lean](Theory/Chain.lean)).

## Refuted

| Conjecture | How |
|---|---|
| Another shape of the rest (ellipse, polygon, zones) is enough in *variance 0.6* | SHARP.md, section 14 |
| In 1202 and 1205 no single shape can exist | We predicted it, and no state was found that shows it. SHARP.md, section 15 |
| The relu networks whose nests do not close are unstable | All are stable over 600 inputs. UNIVERSAL.md, section 3 |
| In 207 a single shape exists, with that region and that E | A state and 12 inputs. SHARP.md, section 15 |
| An exchange inside the memory that passes in both directions shows that the network uses what is read | Lean, `Decoy.passes` and `Decoy.copy_unused`, [Mechanism.lean](Theory/Mechanism.lean) |
| The operations inside a step can never be recovered | Too strong. For ReLU steps, Lean, `operations_seen` |
| A box for the rest cannot be had in ordinary networks | True for the network as it is (1 of 34 near enough). Moved a little, about half: MOVED.md |
| If the task has a short program, it can always be found and proved at a cost that follows the program | It would give P = NP. On paper, [MECHANISM.md](MECHANISM.md), section 4 |
| The bound of a network that remembers for long has to be trained, and that costs accuracy (INV-04, TEXT.md) | It was the bound: `gate_near`, `convex` |
| Some method will open every trained network as a short program | Lean, `some_network_is_its_own_program` |
| A letter model can be read unit by unit, as formulas of 3 terms in the inputs of each unit | 0 of 512 in three networks, with an exact condition; and terms drawn by chance do as well as chosen ones. INV-06 |

## Open

- What part of the units of a trained network can be changed for a short formula, with the rest left as it is? `convex` lets each gate and drive be **any** function, so a program can be in part readable and all of it proved. It would give a number where today there is a yes or no.
- What can be recovered of the network when two programs are equally near? **Answered in part** in [MECHANISM.md](MECHANISM.md) (2026-12-27): the law yes, within 2ε; the place in the memory only with what is reached and what is felt. The operations inside a step: we had said no. In ReLU steps they can be seen by their folds, up to order, scale and side (`operations_seen`, and `units.py` in MOVED.md).
- Does the cost of a proof follow the variables and not the memory? SHARP.md, section 18, says what would refute it.
- Is there a lower limit of the same kind: do so many pasts that have to be told apart need as many cells?

## Answered by experiment

- Does a relation without a shape reach where the shapes do not? In the 6 networks of *variance 0.6* that had been left, yes: the cells reached from the real start prove the 6, and the shapes proved 2. SHARP.md, section 17. In 20 more, of four laws, it proves 17; the 3 left are of *damped swing* and have almost no room. Section 19. With the inputs in ±0.9 the 3 are proved too: the program was the rule, and the network failed in a corner. Section 20

- Can a network with 16 numbers of memory be proved, with all the inputs? **One, yes:** *lag* seed 0, with the last two inputs as coordinates. How often, and for laws that forget slowly, is open. [WIDE_NIGHT.md](WIDE_NIGHT.md)

- Does one finite search extract and prove programs of new networks? Of those that never forget, **yes for 9 of 16**, asked 8. Of seven kinds, **not enough:** 12 of 70, asked 22. [COMMON.md](COMMON.md), section 13
- Does the proof by links give programs for new networks of four kinds? **Not enough:** 18 of 48, asked 24, and 2 of 12 with real series, asked 4. [UNIVERSAL.md](UNIVERSAL.md), section 5

## Literature read for this

The literature on bounds of recurrent networks is in [WIDE_NIGHT.md](WIDE_NIGHT.md).

| Work | What it gives | What it does not |
|---|---|---|
| Burciaga 2026, [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (preprint) | **The nearest to ours**: from a small recurrent network an automaton, a counterexample if it is wrong, and boxes that prove it for any length | Finite states and letters, the right automaton must be known, 8 hidden units |
| Ye, Zhang, Xu 2026, [Maximal controlled invariant set](https://arxiv.org/abs/2608.07908) (preprint) | Starts from everything allowed and takes away, with boxes and bounds | One system with a control to choose, not a network against a program |
| Nadali and others 2024, [Neural simulation relations](https://arxiv.org/abs/2412.01783) | V learned as a network, between two systems | To move a controller, not to read a program |
| Zhu and others 2019, [Inductive synthesis](https://doi.org/10.1145/3314221.3314638) | Searches a program and its invariant together | The program replaces a controller that keeps a safety condition |
| Jacoby and others 2020, [Invariant inference for RNNs](https://arxiv.org/abs/2004.02462) | Invariants for recurrent networks | Properties, not a program |
| Marzouk, de la Higuera 2020, [Distance between FSM and RNN](https://arxiv.org/abs/2004.00478) | Equality of a ReLU language network and a probabilistic automaton is undecidable in general | It is for their networks, of unlimited size: it says nothing of ours, but "not decided" may be unavoidable in general |
| Collins 2005, [Reachable sets](https://doi.org/10.1016/j.tcs.2005.05.001) | What can be calculated from outside is what small pushes can reach (chain reachable), and no more | General maps. No network, no program |
| Asarin and Bouajjani 2001, [Perturbed machines](https://doi.org/10.1109/lics.2001.932503); Ratschan 2013, [Quasi-decidable](https://doi.org/10.1007/s10703-013-0196-2) | **Systems with room can be decided.** `cells_prove` is this idea for our pair | The same |
| Dellnitz and Hohmann 1997, [Subdivision](https://doi.org/10.1007/s002110050240); Dellnitz and others 2016, [Delay equations](https://arxiv.org/abs/1508.07182) | The work depends on the dimension of the set and not on that of the space. **The hypothesis of cost comes from here** | Attractors found with points, without a proof. Four works on neural networks cite the first one; none is about proving a program, by their titles |

Burciaga already uses one box for each state of the program, for finite states. Ours is that for states that are numbers.

Abstracts and the parts needed were read, not every proof.
