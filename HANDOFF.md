# Handoff: where the work is and what comes next

For a new session that has only this repository. Written on 2026-12-26, branch `inv-01.07`. Read [AGENTS.md](AGENTS.md) first: it says how to reason here and what the project is for.

**The question of the project:** can we extract automatically the mechanisms that a neural network has learned, and turn them into programs that are independent, readable and verified?

## What is known today

| | Result | Where |
|---|---|---|
| Networks with 2 numbers of memory | 23 of 26 proved for every length with inputs in ±1, and the other 3 with inputs in ±0.9. All were used before: exploratory | [SHARP.md](research/INV-03/SHARP.md), sections 17, 19 and 20 |
| How it is proved | From the real start, mark every cell (program, rest of the memory) where a step can go. If nothing is added and no output can go out of the limit, it is proved | [reach.py](research/INV-03/reach.py), [fast.py](research/INV-03/fast.py) |
| Theory | What can be recovered, when a proof exists, how small the cells have to be | [theory/README.md](theory/README.md), Lean in `theory/` |
| Networks with 16 numbers of memory | **One proved, for every length with inputs in ±1:** *lag* seed 0, with the last two inputs as coordinates, two steps at once. A second program with whole numbers only accepts it. The other 54: no proof tried this way | [WIDE_NIGHT.md](theory/WIDE_NIGHT.md), [window.py](research/INV-03/window.py), [window_check.py](research/INV-03/window_check.py) |
| Any kind of network (relu, tanh, GRU, LSTM), with random laws that nobody tells to the method | **Nests:** a thin set around the real memories, proved for every length, and then the program written as pieces of degree 2 that run without the network. The first method (links) failed its evaluation; the second evaluation, of the nests, is in section 6 | [UNIVERSAL.md](theory/UNIVERSAL.md), [nest.py](research/INV-03/nest.py), [curved.py](research/INV-03/curved.py) |
| What all kinds have in common | How much of the past changes later answers: the same numbers in the network and in the law, in 27 of 27 networks of a test written before | [COMMON.md](theory/COMMON.md), section 9, [past_future.py](research/INV-03/past_future.py) |
| One certificate for any smooth network given as code | 18 of 60 new networks proved with one number of memory, none unsound. **Evaluation not passed:** no differential equation network. Next: programs proved in pieces, attention over all the past with a trained network, relu | [COMMON.md](theory/COMMON.md), sections 7, 8 and 10, [lens.py](research/INV-03/lens.py), [enough.py](research/INV-03/enough.py) |
| Two answers for every network with noise, also those that never forget | **Lean:** a finite program with a proof exists exactly when the network stands some noise; for each noise, a finite search ends with a proof or with a list of inputs. **In practice** ([two.py](research/INV-03/two.py)): 9 of 16 new networks that never forget proved, asked 8. In seven kinds of network 12 of 70, asked 22: **not passed**. None unsound. Missing: programs with two numbers in each mode, and coordinates in which the intervals of the rest shrink | [COMMON.md](theory/COMMON.md), sections 12 and 13 |

The form of the program (two variables, degree 2) is given by us. Causal means between steps, not inside a step. The arithmetic of the proofs is of 64 bits, without error bars, except in *lag* seed 0.

## Next, in this order. None is approved to run in the cloud

1. **Networks with 16 numbers of memory: does the window serve for more than *lag*?** Next, *two back* seed 0. Then a law that forgets slowly (*average*), where we expect it to break: there the coordinates should be the variables of the program. [WIDE_NIGHT.md](theory/WIDE_NIGHT.md) says what would refute it.
2. **The largest domain, found by the machine.** Section 20 chose ±0.9 by hand. Look for the largest range that can be proved, with the method not touched.
3. **New networks, with the method frozen**, wrong programs near the limit, and three answers: proved, refuted, not decided. It is the only part that can be called an evaluation.
4. A small independent checker of the cells, with error bars ([CHECKER.md](research/INV-03/CHECKER.md)).

**Start here since 2026-12-27:** COMMON.md, sections 15 to 19.
- `research/INV-03/ask.py`: a program out of any network only by asking it, for almost every stream (96 of 112 new networks).
- `cover.py` and `loop.py`: the same program proved for **every** stream of any length, with balls around states and a ruler that changes with the state; when it fails, the list of inputs goes back to the fit. Small networks (4 to 9 numbers of state).
- `swap.py`: is the number of the program inside the network, and does it use it?
- `real.py`: networks trained with real measures; the limit is the distance to a twin network.
- Open: the large networks and the transformers for every stream, short programs from real measures, the arithmetic of the proof, programs that are not polynomials, language models.

## Already tried: do not repeat without a new reason

- Any memory inside its natural limits as the start of a table, and those limits as a cap of the rests (UNIVERSAL.md, section 4).
- To cut the set to the nest after every step: it forgets where it comes from. Only when it is some times wider (UNIVERSAL.md, section 3).
- Restart the network from the program some steps before (SHADOW.md, section 9), and measure the rest by its futures with one list for all states (section 10).
- One shape of the rest for all the states: box, ellipse, polygon, zones (SHARP.md, sections 13 to 15).
- Different axes for each state of the program: no better than the same for all (section 20).
- Two numbers in each mode, turned coordinates and ever smaller cells for the networks that failed the evaluation of the search: nothing new proved (COMMON.md, section 14; local branch `inv-03-two-numbers`).
- Lists of the last k inputs instead of states, to prove every stream: k has to be 7 to 12, and they do not end (`recent.py` and `lists.py`, in commit 680cfaa; COMMON.md, section 16).
- One ruler for all the states: it is seen to forget only in several steps at once, and the pieces of the input multiply (section 16).
- More training, or weights for each age, for the transformers of section 15: what they needed was a mark at the start (section 18).
- A curve instead of a line for the number of the program inside the network: not better (section 17).
- To look for the operations inside one calculation: they have no single answer (INV-01.07).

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
