# How far can an answer for every network go? (INV-03)

Asked by the owner on 2026-12-26: answer the question of the project for any kind of network, with what others have done and with something of our own. Development. Branch `inv-03-wide-night`, local.

## 1. What can be true

| Statement | State | Rests on |
|---|---|---|
| For **every** network, always a readable program and a proof | **False.** No correct method certifies all the right pairs | Recurrent networks with fractions as weights do what any computer does (Siegelmann and Sontag; with a memory in a closed box, Schilling and Zimmermann, [2407.04988](https://arxiv.org/abs/2407.04988)); equality with an automaton cannot be decided ([2004.00478](https://arxiv.org/abs/2004.00478)). *Deduction:* the unit that says "it stopped" is 0 and then 1, so a tolerance in the output does not help |
| A program that is wrong by more than the limit is refuted by one sequence | True, always | Lists of inputs can be tried one after another |
| A program that is right **with room** is always proved | True, with cells small enough | Lean, `cells_prove`. **Not ours:** Liu 2017 (*Robust abstractions*), Ratschan 2013, Asarin and Bouajjani 2001 |
| The search over all the programs and all the sizes ends when one of them has room | True | Lean, `search_finds`. A plain consequence of the row above |
| Every network whose answers forget is a finite table, for every length | True | Lean, `table_of_a_network_that_forgets`. Known in substance (Boyd and Chua 1985; Miller and Hardt 2019) |
| Every network that runs in a computer, with finitely many different inputs | Decidable, also the shortest finite program | It is an automaton. The size makes it useless as it is |
| The program found is **short** | Cannot be promised | By counting: most networks have no description shorter than themselves |
| That finite table is always **small** | **False.** A network that keeps its last n inputs needs 2^n states, whoever makes the table | Lean, `table_is_big` ([COMMON.md](COMMON.md), section 14). The argument of Myhill and Nerode |
| From answers alone, for **almost every** stream of a law of inputs, and with a stated doubt | True for every network, of any kind and size, at the same price | Lean, `worst_seen` ([COMMON.md](COMMON.md), section 15). In substance, Wilks 1941 |
| From answers to finitely many sequences alone | Nothing can be proved about every length | Lean, `no_search_from_answers`. The weights are needed for the proof |
| **Every** network with continuous steps, up to a chosen length and to any tolerance, is a finite table. It does not have to forget | True | Lean, `every_network_to_a_length`. Compactness; not a new idea. The size of the table can be enormous |
| For **every** network and every length: one program of a given form, with its numbers in a closed box, is right, **or** finitely many sequences kill all the programs of that form | True | Lean, `a_program_or_few_sequences`. It says what exists. To know which of the two holds can still be impossible |

So the widest honest answer has three outputs: **proved**, **refuted**, **not known**; and the border cannot be removed. (For the exact network. With a noise as small as wanted, *not known* disappears, also for networks that never forget: [COMMON.md](COMMON.md), section 12.)

*What we had written and is wrong:* "for every network with fading memory the certificate exists". It is not enough that the *answers* forget. A network with z' = tanh(2z + p - q), where p and q are always equal, answers only with its last input, and any box around p and q makes z escape. The *memory* has to forget, on the set where it lives.

## 2. What others have done

Seven searches on 2026-12-26, the last two for the nests, by abstracts and highlights only (OpenAlex, arXiv, Exa, Semantic Scholar with limits). "Not found" is not "new".

| Part | Nearest work | What is missing there |
|---|---|---|
| Extraction and proof joined | Burciaga 2026 ([Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284)); Barkhuizen 2026 ([zenodo](https://doi.org/10.5281/zenodo.23972276)); Neural NP4G ([2611.39825](https://arxiv.org/abs/2611.39825)) | Finite states or finite inputs. No tolerance, no program with real numbers |
| Rules from trained recurrent networks | MIPS ([2402.05110](https://arxiv.org/abs/2402.05110)): 32 of 62 tasks | No proof, and it says that it fails when the calculation is continuous |
| The past inputs as the state | Le Corronc, Girard, Gössler 2013 ([doi](https://doi.org/10.1109/cdc.2013.6760375)); Zamani and others ([1602.01358](https://arxiv.org/abs/1602.01358)) | Constant centres, a finite number of modes, no network |
| A proved band first and a polynomial inside it later | Kvasnica, Löfberg, Fikar 2011; RLIBM-32 | Functions without memory |
| To cut only where the units are in doubt | α,β-CROWN and what follows ([2404.07956](https://arxiv.org/abs/2404.07956)); Lin and Hong 2026 ([2606.12490](https://arxiv.org/abs/2606.12490)) | Fixed length, or a property and not a program |
| Sets that keep the products of the inputs | Kochdumper, Schilling, Althoff, Bak 2022 ([2207.02715](https://arxiv.org/abs/2207.02715)), polynomial zonotopes | **The sets of `curved.py` are this idea.** There, for controllers and a chosen time |
| A set that comes back into itself after some steps | k-induction in networks ([2105.11931](https://arxiv.org/abs/2105.11931)); K-step sets, Zhao, Girard, Olaru 2024 ([doi](https://doi.org/10.1016/j.ejcon.2024.101040)); boxes with other axes ([2309.09043](https://arxiv.org/abs/2309.09043)); Bacci and others 2021 ([doi](https://doi.org/10.24963/ijcai.2021/297)) | **The first nest is this idea.** They prove safety; the set does not follow the past inputs, and no program comes out |
| A formula of the last inputs from a trained network | Inaoka and others 2019, NARX by Taylor series ([doi](https://doi.org/10.1002/tee.22920)); NN-Poly 2022 ([doi](https://doi.org/10.3389/frobt.2022.968305)). That one exists when the memory fades: Boyd and Chua 1985; Grigoryeva and Ortega 2019 ([JMLR](https://www.jmlr.org/papers/volume20/19-150/19-150.pdf)) | From the abstracts, no proved distance for a given trained network and every length |

**The hole found:** for an ordinary trained network with real numbers in the inputs and in the memory, to find the program without being told the law *and* to prove it for every length. The parts are known. What may be ours is the way to join them, and the measurement.

## 3. The method

**Coordinates that forget.** The memory of 16 numbers is described by the *variables of a program as they were j steps ago* and by the *last j inputs*. In each cell of them the memory is a straight function plus a small box of rests. After k steps, for every input, it has to be there again.

- With no variables it is the window of [WIDE_NIGHT.md](WIDE_NIGHT.md).
- With variables, a law that forgets slowly does not need a long window.
- The program may come from anywhere. It proposes the coordinates, and it is what is proved. If it is a little wrong, the difference goes to the rests, or the proof fails.
- The place of arrival is known without looking for it, because the variables follow their own law with the *same symbols* as the network.
- Only the combinations that fail are cut, by the input that puts most units in doubt.

**From below.** Programs without memory, y = Σ c·(products of the last inputs), are straight in their numbers c. A few real sequences with weights that cancel all the terms kill *every* program of that form at once (Lean, `few_sequences_kill`; the mathematics is de la Vallée Poussin's). With hitting sets, that gives the least number of terms that any program of the language must have. If a program of that size is proved from above, it is the shortest, and it is shown.

**By links** (`tube.py`, `link`). The proof has two parts, and only the first one looks at the network:

1. *Network and table.* In each cell of the last j inputs (and of the variables, if there are any) the output is a straight function of them, with a proved distance, for every length. That table already runs without the network.
2. *Table and program.* Two functions of the same inputs, one straight and one polynomial. This is only arithmetic.

The two distances are added. One table serves for any number of programs, true or false, and when no short program exists the table is what is left. So there are four answers: **short program proved**, **only a table proved**, **refuted**, **not known**.

**Any kind of step** (`gates.py`). The sets that are followed are the same for relu, tanh, GRU and LSTM: a sum of symbols. Each curve is put between two parallel lines, and each product of two sets adds one symbol.

**Nests** (`nest.py`, `curved.py`; written after the evaluation of section 5 began, so nothing here counts for it). `tube.py` needs a grid of cells, and starts from memories that the network never has. A nest has no grid. It is a thin set around the real memories: a known function of the last 16 inputs (straight, and the products of the last four), plus a small box for what that leaves.

1. *First nest.* n inputs, whatever they are, take the nest into itself, and the real first memory enters it. So the network is in it for ever (Lean, `nest_holds`). Moving on by one input only shifts the known function, so only the box has to shrink.
2. *Ladder.* From a nest that is proved, a smaller one is proved (Lean, `ladder`), with a help: the set that is followed can be cut to the nest at every moment, because the network never leaves it.
3. *Table.* In each piece of the last inputs the output is a function of degree 2 of them, within 0.15, from everywhere in the box. The list of pieces runs without the network.

Four things made it work, each measured:

| Change | Effect |
|---|---|
| The cost is guessed before it is paid: random points go down to their piece, and a piece at depth d counts 2^d (Knuth 1975) | 179 guessed, 166 real. It fails when a few places need very deep cuts (2,000 guessed, more than 312,000 real) |
| Products of two inputs are kept, and are not errors | With straight sets the doubt was 4 to 10 times the real one in relu and tanh, and up to 600 times in GRU and LSTM |
| Each error remembers which input it comes from, so the cut is chosen by what matters at the end | As few pieces as trying eight cuts each time, 5 to 9 times faster |
| The set is cut to the nest only when it is already some times wider | GRU and LSTM: from 1,000,000 pieces guessed to 20,000. Cutting always is worse: what is cut forgets where it comes from |

*Refuted on the way:* that the relu networks whose nests do not close are unstable. All 60 evaluation networks are stable over 600 inputs: a disturbance of 1e-6 dies in every one. Their memories forget only very near to the real ones.

## 4. Development (nothing here is an evaluation)

All these networks were used to build the method.

| What was tried | Result |
|---|---|
| Straight proof of the program, networks of 16 numbers of memory | *lag* 2 of 2, *two back* 3 of 5, *gate* and *average* not closed |
| In the combinations that fail in *two back* 1, the exact largest value (integer program) | 3.5 times under our bound, but still outside in 39 to 69 % of them: there the shape of the cell is wrong, not only the count |
| Better blame for the cuts, smaller boxes by what each unit gets, corners taken away | **Negative.** Little or no gain, and *two back* 0 was lost. Taken out |
| Growth because of the first memory | **Refuted.** It is in the ordinary steps |
| How much of the rests is left after k steps, on real sequences | It separates the networks that close from those that do not. Four GRU keep memory that they never use (after 8 steps still 0.21 to 1.00). That is the case that section 1 leaves out: the memory has to forget, not only the output |
| By links instead of straight | The proved distance is now near the largest one seen: 0.033 against 0.024; before, 4 or 5 times larger |
| Laws that the language cannot write (absolute value, sine, maximum, cube) | The search says "no program" in 16 of 16. It does not invent one |
| Networks that learned real series, with ordinary training | **None forgets**: a difference in the memory grows 1.4 to 9 times. Nothing can be proved |
| The same, when the training asks to forget | The rests go to 0.00 to 0.06 after 8 steps and the error in data never seen does not change much (sea: 0.186 without, 0.186 to 0.195 with) |
| Tables for one chosen length, from the real first memory (`lengths.py`), for 22 evaluation networks that section 5 left as not known | Proved in seconds, with at most a million pieces: up to 6 to 10 inputs for the random laws, 4 or 5 for the real series. Each more input costs 4 to 25 times more pieces, so this way does not reach far |
| The same tables from *any* memory inside its natural limits, to hold after every past | **Negative.** Only some tanh networks; no GRU and no LSTM. From memories that are never real, many networks do not forget (`forgets.py`) |
| The rests of `tube.py` never larger than those limits | **Negative.** The GRU closes, with distances of 4 to 11: useless. Taken out |
| From *real* memories, do the 60 evaluation networks forget? | Yes, all: with the same last 8 inputs the answers are mostly less than 0.15 apart from the middle. Found by trying, not proved. So the tables seem to exist, and it was our starting set that failed. From here come the nests |

## 5. Evaluation: design, written before any of its networks exists

**Question.** Does the method, frozen, take new networks of four kinds, that learned laws nobody chose, to programs that run without them and are proved for every length? And when nobody knows the rule?

**Frozen:** `tube.py`, `gates.py` and `sealed.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number. Nobody can choose it.

- **Part A.** 12 random laws (10 as they come, 2 with an output out of the language), each learned by a relu, a tanh, a GRU and an LSTM network: 48 networks, with ordinary training. At most 400 seconds each, with 16 threads.
- **Part B.** Networks that learned to say the next value of three real series not used before (sunspots, flow of the Nile, inflation), four kinds: 12 networks. The training asks them to forget (weight 30). At most 400 seconds each.

"Verified program": a short program, or a table, with a proved distance to the network of at most 0.15 for every input in [-1, 1] and every length (a table, from its input number j on). Every network counts, also those that learned badly.

| | Asked | Prediction |
|---|---|---|
| Sound | No false program accepted (the opposite output, and one number changed as little as makes it false), and no real sequence out of a proved distance. **One failure and the method is rejected** | none |
| A, verified programs | at least 24 of 48, and at least 4 of 12 in each kind | 34 (relu 10, tanh 10, LSTM 8, GRU 6) |
| A, short programs | at least 16 of the 40 with laws as they come | 22 |
| B, verified programs | at least 4 of 12 | 6, relu the worst |

If a part fails, it is written as failed, and there is no second evaluation with the same laws.

### Result: failed, in both parts

Seed 787581533. The method was not touched.

| | Asked | Predicted | Found |
|---|---|---|---|
| Sound | none broken | none | No false program accepted. No real sequence out of a proved distance |
| A, verified programs | 24 of 48, 4 in each kind | 34 | **18 of 48** (relu 4, tanh 6, GRU 4, LSTM 4): 17 short programs and 1 table. The machine closed before the last two, both of law 11; run later, both are "not known" |
| B, verified programs | 4 of 12 | 6 | **2 of 12** (sunspots tanh, inflation LSTM; both tables) |

All the rest are "not known": the method does not say anything false, but it says too little. Our prediction was almost two times too high: the easy laws of the development had made us trust it.

*What was done with these networks later is development.* The nests of section 3 were made while looking at them. On the same 48 of part A they prove 24 (relu 5, tanh 10, GRU 4, LSTM 5), with the 18 of above among them, and in 10 the whole program is **one formula**. On part B, 2 (sunspots and Nile, tanh). Two of those formulas, against the law that the network learned, which the method is not told:

| Program found and proved for every length | The law |
|---|---|
| y = -0.0097 + 0.55 x0 - 0.449 x0² | 0.55 x0 - 0.45 x0² |
| y = -0.0023 - 0.923 x1 | main term -0.924 x1, and smaller ones |

x0 is the last input, x1 the one before.

## 6. Second evaluation: the nests. Design, written before any of its networks exists

**Question.** Do the nests, frozen, give verified programs for new networks as often as for the ones that were looked at to build them?

**Frozen:** `nest.py`, `curved.py`, `gates.py` and `sealed.py` as in the commit of this design. **Seed:** the first 8 hexadecimal digits of the name of that commit, as a number.

12 new random laws (10 as they come, 2 with an output out of the language), four kinds, 48 networks, ordinary training. `nest.py` with `seconds` 200, 4 threads for each network, and at most 15 minutes each. The law is never given to it. A network that stops with an error or without time counts as not proved.

"Verified program": the written list of pieces, checked again piece by piece by `check`, which does not use how it was found, at 0.15 at most from the network for every input in [-1, 1] and every length, from its input number k on.

| | Asked | Prediction |
|---|---|---|
| Sound | In every proved network: the two false programs rejected (one piece moved by 0.30; the opposite function), and no real sequence farther than the proved distance. **One failure and the method is rejected** | none |
| Verified programs | at least 18 of 48, and at least 2 in each kind | 22 (tanh 9, relu 5, LSTM 4, GRU 4) |
| Programs of one single piece | at least 5 | 8 |

Not asked, and said now: real series are not in it, because there the nests close only tanh. The arithmetic is of 64 bits with a margin for rounding, not a second checker with whole numbers.

### Result: passed, by little

Seed 589842576, commit 2328489. The method was not touched. Networks: `results/nest_eval.json`; what was proved: `results/nest_eval_proofs.jsonl`.

| | Asked | Predicted | Found |
|---|---|---|---|
| Sound | none broken | none | No false program accepted, no real sequence out of a proved distance, no real memory out of its nest |
| Verified programs | 18 of 48, 2 in each kind | 22 | **20** (relu 6, tanh 5, LSTM 5, GRU 4) |
| Programs of one single piece | 5 | 8 | **11** |

The other 28 are "not known", and tanh went much worse than predicted (5, not 9). Not every proved program can be read: four have more than 10,000 pieces, one of them 300,351. In most of the failures the guess was from millions to 1e10 pieces: cutting into pieces does not reach them, and more time would not help.

