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
| From answers to finitely many sequences alone | Nothing can be proved about every length | Lean, `no_search_from_answers`. The weights are needed for the proof |

So the widest honest answer has three outputs: **proved**, **refuted**, **not known**; and the border cannot be removed.

*What we had written and is wrong:* "for every network with fading memory the certificate exists". It is not enough that the *answers* forget. A network with z' = tanh(2z + p - q), where p and q are always equal, answers only with its last input, and any box around p and q makes z escape. The *memory* has to forget, on the set where it lives.

## 2. What others have done

Five searches on 2026-12-26 (OpenAlex, arXiv, Exa, Semantic Scholar with limits). "Not found" is not "new".

| Part | Nearest work | What is missing there |
|---|---|---|
| Extraction and proof joined | Burciaga 2026 ([Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284)); Barkhuizen 2026 ([zenodo](https://doi.org/10.5281/zenodo.23972276)); Neural NP4G ([2611.39825](https://arxiv.org/abs/2611.39825)) | Finite states or finite inputs. No tolerance, no program with real numbers |
| Rules from trained recurrent networks | MIPS ([2402.05110](https://arxiv.org/abs/2402.05110)): 32 of 62 tasks | No proof, and it says that it fails when the calculation is continuous |
| The past inputs as the state | Le Corronc, Girard, Gössler 2013 ([doi](https://doi.org/10.1109/cdc.2013.6760375)); Zamani and others ([1602.01358](https://arxiv.org/abs/1602.01358)) | Constant centres, a finite number of modes, no network |
| A proved band first and a polynomial inside it later | Kvasnica, Löfberg, Fikar 2011; RLIBM-32 | Functions without memory |
| To cut only where the units are in doubt | α,β-CROWN and what follows ([2404.07956](https://arxiv.org/abs/2404.07956)); Lin and Hong 2026 ([2606.12490](https://arxiv.org/abs/2606.12490)) | Fixed length, or a property and not a program |

**The hole found:** for an ordinary trained network with real numbers in the inputs and in the memory, to find the program without being told the law *and* to prove it for every length. The parts are known. What may be ours is the way to join them, and the measurement.

## 3. The method

**Coordinates that forget.** The memory of 16 numbers is described by the *variables of a program as they were j steps ago* and by the *last j inputs*. In each cell of them the memory is a straight function plus a small box of rests. After k steps, for every input, it has to be there again.

- With no variables it is the window of [WIDE_NIGHT.md](WIDE_NIGHT.md).
- With variables, a law that forgets slowly does not need a long window.
- The program may come from anywhere. It proposes the coordinates, and it is what is proved. If it is a little wrong, the difference goes to the rests, or the proof fails.
- The place of arrival is known without looking for it, because the variables follow their own law with the *same symbols* as the network.
- Only the combinations that fail are cut, by the input that puts most units in doubt.

**From below.** Programs without memory, y = Σ c·(products of the last inputs), are straight in their numbers c. A few real sequences with weights that cancel all the terms kill *every* program of that form at once (Lean, `few_sequences_kill`; the mathematics is de la Vallée Poussin's). With hitting sets, that gives the least number of terms that any program of the language must have. If a program of that size is proved from above, it is the shortest, and it is shown.
