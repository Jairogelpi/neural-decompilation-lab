# Handoff: where the work is and what comes next

For a new session that has only this repository. Written on 2026-12-26 and put up to date on 2026-12-28. Everything is in `main`, but for `inv-03-two-numbers`, set aside. The Lean files of `inv-01.07` and of `inv-03-wide-night` build together (2026-12-28, 9,050 jobs, no `sorry`, usual axioms). Read [AGENTS.md](AGENTS.md) first: it says how to reason here and what the project is for, and to begin with the skill `scientific-discovery`.

**The question of the project:** can we extract automatically the mechanisms that a neural network has learned, and turn them into programs that are independent, readable and verified?

## What is known today

| | Result | Where |
|---|---|---|
| Networks with 2 numbers of memory | 23 of 26 proved for every length with inputs in ±1, and the other 3 with inputs in ±0.9. All were used before: exploratory | [SHARP.md](research/INV-03/SHARP.md), sections 17, 19 and 20 |
| How it is proved | From the real start, mark every cell (program, rest of the memory) where a step can go. If nothing is added and no output can go out of the limit, it is proved | [reach.py](research/INV-03/reach.py), [fast.py](research/INV-03/fast.py) |
| Theory | What can be recovered, when a proof exists, how small the cells have to be | [theory/README.md](theory/README.md), Lean in `theory/` |
| Networks with 16 numbers of memory, before BALL.md | **No proof** in this way. One box for each state closes at real pairs in 53 of 55 if 6 or 8 steps are looked at together, and in 4 with one step | [ledger.py](research/INV-03/ledger.py), section 20 |
| **Added 2026-12-27.** Ordinary networks with 4 numbers of memory, moved a little with their own answers | Accepted by the kernel of Lean, near enough and moved little: 18 of 34, and 7 of 18 in the second group (9 were asked). Real series 0 of 6 | [DECOMPILE.md](theory/DECOMPILE.md), [MOVED.md](research/INV-03/MOVED.md) |
| **Added 2026-12-28.** Ordinary networks, **not touched**: a linear program that reads their memory | With 4 numbers of memory: **16 of 36** new ones (12 were asked before, 13 predicted), by the evaluator of Lean. With 16 numbers ([BALL.md](research/INV-03/BALL.md)): three evaluations written before, **1, 1 and 0 of 16** (5 were asked): refuted three times as a method that can be trusted to work. Single networks do have a full proof, 15 of the 48, 13 of them after mending the method. Real series: 0 of 6 | [READOUT.md](research/INV-03/READOUT.md) |
| **Added 2026-12-28.** Is there a program for every network, and can a machine find it? | Yes, in principle, for exactly those whose past inputs decide their answers: a procedure that ends, gives a program with its proof, and proves that no shorter one is right. In Lean, `every_network`. Far too slow to be used | [DECOMPILE.md](theory/DECOMPILE.md), section 2 |
| **Added 2026-12-28.** A network made so that the proof is local: glass networks, and any cascade such as a quasi-recurrent network | Theorems in Lean, and a checker that is compiled from Lean: one look at each unit. Evaluation written before: 6 of 6 series as good as the rivals (but a line is better in 4), 7 of 12 laws (9 asked), 41 of 54 accepted by Lean (43 asked), no wrong program. Not useful by its criterion, not refuted. The 13 with no program have one with 4 to 6 digits (after) | [INV-04](research/INV-04/README.md), [Cascade.lean](theory/Theory/Cascade.lean) |
| **Added 2026-12-28, INV-05.** Networks trained as usual, that remember for long | The bound of 96 was a fault of our bound: an open gate also lets in little. Three letter models of 410,720 numbers: .09 with 6 digits, accepted by Lean, 0 of 24 wrong copies. A GRU has the same form, and its loop does not close (367, it has to be under 1). Every network that forgets, or with a window, has such a copy | [INV-05](research/INV-05/README.md), [Gates.lean](theory/Theory/Gates.lean) |
| **Added 2026-12-28.** Can every network be opened as a short program? | **No, in no language**: it is a theorem. The question is now *which part* of a network has a short program | [Counting.lean](theory/Theory/Counting.lean) |
| **Added 2026-12-28, INV-06.** One checker for GRU, LSTM and transformers, with the rounding of the chip; the number of digits; which unit can be read; why the general case is expensive | All in Lean. **But in networks trained as usual the digits are too many** (transformer 35, GRU of 8 letters 17), a GRU with its loop closed by force loses .41 nats, and **0 of 512 units** can be read as a formula of 3 terms in their own inputs | [INV-06](research/INV-06/README.md) |
| **Added 2026-12-28, INV-07.** Were those many digits of the network, or of our bound? | **Of our bound.** A copy that reads one text and carries its own guarantee needs 5 digits in the GRU and the LSTM (100 letters) and 6 in the transformer (16): 18, 20 and 20 of 20 texts within .1, criterion written before, proved in Lean (`Live.sound`). **The guarantee is for the text that is read**, it is 80 to 240 times the error seen, and it found 0 of 24 copies with a small change, that are not wrong (.0004 at most). Control made again: 23 of 23 copies that are really wrong go out of the guarantee, and the look number by number, that needs the network once, finds all 48 | [INV-07](research/INV-07/README.md) |
| **Added 2026-12-28, INV-08.** Can a letter model be taught to a program with 3 terms in each sentence? | **No: its four criteria fail.** With 6,496 numbers it loses 2.62, and a plain table of the same size 2.28; it is hardly nearer to the network than one that never saw it, and it does not calculate like it (.09, .8 was asked). A control was badly made, here and in INV-07: a copy with another number is not always a wrong program | [INV-08](research/INV-08/README.md) |
| **Added 2026-12-28, INV-09.** Which last letters decide what a letter model says, for every past? | **16 in the middle of 100 places: its criterion is met, exactly at the limit**, with no wrong rule accepted (0 of 1,171). But it is met because of the indentation: where the answer is not a space it is 22. **And the rules are not a program:** 75 of 99 are never used again in two million letters. Classes of letters given by us add .004, .05 was asked. Not in Lean | [INV-09](research/INV-09/README.md) |
| Operations inside a ReLU step | They can be found, up to order, scale and side: all 1,248 units of 52 networks | [MOVED.md](research/INV-03/MOVED.md), section 4 |
| Networks with 16 numbers of memory | **One proved, for every length with inputs in ±1:** *lag* seed 0, with the last two inputs as coordinates, two steps at once. A second program with whole numbers only accepts it. The other 54: no proof tried this way | [WIDE_NIGHT.md](theory/WIDE_NIGHT.md), [window.py](research/INV-03/window.py), [window_check.py](research/INV-03/window_check.py) |
| Any kind of network (relu, tanh, GRU, LSTM), with random laws that nobody tells to the method | **Nests:** a thin set around the real memories, proved for every length, and then the program written as pieces of degree 2 that run without the network. The first method (links) failed its evaluation; the second evaluation, of the nests, is in section 6 | [UNIVERSAL.md](theory/UNIVERSAL.md), [nest.py](research/INV-03/nest.py), [curved.py](research/INV-03/curved.py) |
| What all kinds have in common | How much of the past changes later answers: the same numbers in the network and in the law, in 27 of 27 networks of a test written before | [COMMON.md](theory/COMMON.md), section 9, [past_future.py](research/INV-03/past_future.py) |
| One certificate for any smooth network given as code | 18 of 60 new networks proved with one number of memory, none unsound. **Evaluation not passed:** no differential equation network. Next: programs proved in pieces, attention over all the past with a trained network, relu | [COMMON.md](theory/COMMON.md), sections 7, 8 and 10, [lens.py](research/INV-03/lens.py), [enough.py](research/INV-03/enough.py) |
| Two answers for every network with noise, also those that never forget | **Lean:** a finite program with a proof exists exactly when the network stands some noise; for each noise, a finite search ends with a proof or with a list of inputs. **In practice** ([two.py](research/INV-03/two.py)): 9 of 16 new networks that never forget proved, asked 8. In seven kinds of network 12 of 70, asked 22: **not passed**. None unsound. Missing: programs with two numbers in each mode, and coordinates in which the intervals of the rest shrink | [COMMON.md](theory/COMMON.md), sections 12 and 13 |

The form of the program (two variables, degree 2) is given by us. Causal means between steps, not inside a step. The arithmetic of the proofs is of 64 bits, without error bars, except in *lag* seed 0.

## Next, in this order. None is approved to run in the cloud

**Added 2026-12-28, first of all: what the network keeps for long.** INV-09 shows that a right sentence on the last letters exists for almost each place, and that three in four are never used again. A program needs sentences that are used many times. *Hypothesis:* they speak of a few things that the network keeps in its memory (inside a string, how deep the indentation is), and these have to be found in the network and not given by us. Smallest step: two pasts are the same if the network says the same after both, for the texts that follow; how many different pasts are there, up to an error, in the letter model? Refuted if their number grows as fast as the number of places looked at. It is the state of `exactly_those`, now for text; learning automata from recurrent networks is known, and has to be read first. The proofs of the rules of INV-09 in Lean can wait: they are not a program. Not designed, not approved.

**Also open in INV-05.** (a) Read [Stipanović and others 2020](https://doi.org/10.1007/s10957-020-01776-w) before calling `convex` ours. (b) A GRU trained as usual: its weights between units are the trouble, and not its gates. (c) Done in INV-06: a checker for a transformer and an LSTM. (d) The 12 networks of series of INV-04 with no program had a gate at its limit. *Hypothesis:* digits of `1 - a`, and not digits after the point, are what counts there too. INV-04 did not meet its criterion, and only a new evaluation, with new laws, can change that.

**INV-04.** (i) Done for two layers of letters: `qrnncheck`, [TEXT.md](research/INV-04/TEXT.md). More layers, and words in place of letters, are not. (ii) A finer grid of numbers when a gate is near ρ, decided by the network and not by hand. (iii) Programs that read like the law: units that say the same thing are not copies (they differ in `x` and `x²`), so tying them does not help; the smallest number of units does. (iv) Rivals that are not weak: on the series a line was better than all the networks in 4 of 6.


0. **Added 2026-12-28.** Three things are open, in this order. (a) **Networks with 16 numbers that were not trained to forget**: a set for each class of recent inputs closes in part of them ([BALL.md](research/INV-03/BALL.md)). Half do not close, almost all with laws that remember for longer: finer or more classes, or sets that keep more than an ellipse. With 64 numbers none closed (512 classes). Before any new evaluation: the whole chain, to the last class, on networks already used. Three times a fault of ours was found only after the prediction. (b) **Real series, 0 of 6**: networks trained with only another seed differ, for some stream, by more than what we ask of a program, and a line with two past values is not what they have in common (1 of 6). The next question is what they share **where there are data** ([READOUT.md](research/INV-03/READOUT.md), section 4). (c) Laws that remember two or three things: the bound is 2 to 4 times what is seen.
1. **Networks with 16 numbers of memory: cover all the inputs of 6 or 8 steps.** Theory and small tests, no big run. A box that is made again at each step grows 3 to 5 times; bounds of many steps at once went into the millions ([SHADOW.md](research/INV-03/SHADOW.md), section 9). Something between them is needed: for example, a set that keeps the relations between directions during the steps and becomes a box only at the end. Start with *lag* and *two back*, that close in 2 to 4 steps. It is refuted if the easiest of them does not close with all the inputs.
   **Added with the merge of `inv-03-wide-night`:** **Networks with 16 numbers of memory: does the window serve for more than *lag*?** Next, *two back* seed 0. Then a law that forgets slowly (*average*), where we expect it to break: there the coordinates should be the variables of the program. [WIDE_NIGHT.md](theory/WIDE_NIGHT.md) says what would refute it.
2. **The largest domain, found by the machine.** Section 20 chose ±0.9 by hand. Look for the largest range that can be proved, with the method not touched.
3. **New networks, with the method frozen**, wrong programs near the limit, and three answers: proved, refuted, not decided. It is the only part that can be called an evaluation.
4. A small independent checker of the cells, with error bars ([CHECKER.md](research/INV-03/CHECKER.md)).

**The work of the branch `inv-03-wide-night`, 2026-12-27:** COMMON.md, sections 15 to 19.
- `research/INV-03/ask.py`: a program out of any network only by asking it, for almost every stream (96 of 112 new networks).
- `cover.py` and `loop.py`: the same program proved for **every** stream of any length, with balls around states and a ruler that changes with the state; when it fails, the list of inputs goes back to the fit. Small networks (4 to 9 numbers of state).
- `swap.py`: is the number of the program inside the network, and does it use it?
- `real.py`: networks trained with real measures; the limit is the distance to a twin network.
- Open: the large networks and the transformers for every stream, short programs from real measures, the arithmetic of the proof, programs that are not polynomials, language models.

## Already tried: do not repeat without a new reason

- Real series with a smaller domain (steps no larger than those of the series): it does not help (READOUT.md, section 4).
- To move the network so that the proof closes: it loses more than it gives (MOVED.md, section 3).
- Any memory inside its natural limits as the start of a table, and those limits as a cap of the rests (UNIVERSAL.md, section 4).
- To cut the set to the nest after every step: it forgets where it comes from. Only when it is some times wider (UNIVERSAL.md, section 3).
- Restart the network from the program some steps before (SHADOW.md, section 9), and measure the rest by its futures with one list for all states (section 10).
- To ask for one number of digits for all the texts, with sizes without signs (INV-06): the digits are then of the bound (INV-07).
- A finer bound of the gates to close a GRU: without its gates the loop is already 29 (INV-05).
- To close the loop of a GRU with a price in the loss: it closes and it loses .41 nats (INV-06; one price tried).
- To read a letter model unit by unit in its own inputs (INV-06); to teach it to a program of short sentences, to let the terms change in each letter, or to use shared directions as words (INV-08).
- To make a rule on the last letters shorter one letter at a time, or to give it classes of letters chosen by us: the rules are right and are not used again (INV-09).
- A control where a wrong copy is a copy with one number changed a little: look first that its answers really go out of what is said (INV-08).
- One shape of the rest for all the states: box, ellipse, polygon, zones (SHARP.md, sections 13 to 15).
- Different axes for each state of the program: no better than the same for all (section 20).
- To look for the operations inside one calculation from its answers at whole points: they have no single answer (INV-01.07). In ReLU steps that can be asked anywhere they do: see above.
- Two numbers in each mode, turned coordinates and ever smaller cells for the networks that failed the evaluation of the search: nothing new proved (COMMON.md, section 14; branch `inv-03-two-numbers`, not in `main`).
- Lists of the last k inputs instead of states, to prove every stream: k has to be 7 to 12, and they do not end (`recent.py` and `lists.py`, in commit 680cfaa; COMMON.md, section 16).
- One ruler for all the states: it is seen to forget only in several steps at once, and the pieces of the input multiply (section 16).
- More training, or weights for each age, for the transformers of section 15: what they needed was a mark at the start (section 18).
- A curve instead of a line for the number of the program inside the network: not better (section 17).

## Rules

- Criterion and prediction written **before** each run, and not touched after. A prediction that fails is kept.
- Every proof has a control with a wrong program. One accepted, and the result is thrown away.
- Facts, deductions and hypotheses are kept apart. "Not found" is not "new".
- The repository is public: no private data, keys, or names of cloud projects.
- A run in a paid cloud needs a yes of the owner for that run. A session without that access should prepare the run and stop there.
- Documents in simple English. Answers to the owner in Spanish, short and plain.

## To run

```
pip install numpy==2.5.5 scipy numba pytest z3-solver modal
pytest tests/test_inv03.py -k dead_cells
cd research/INV-03 && python ledger.py wide 0 55
```

`fork` does not exist on Windows, so one test of `test_inv03.py` fails there. On Linux it should pass.
