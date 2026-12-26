# Handoff: where the work is and what comes next

For a new session that has only this repository. Written on 2026-12-26, branch `inv-01.07`. Read [AGENTS.md](AGENTS.md) first: it says how to reason here and what the project is for.

**The question of the project:** can we extract automatically the mechanisms that a neural network has learned, and turn them into programs that are independent, readable and verified?

## What is known today

| | Result | Where |
|---|---|---|
| Networks with 2 numbers of memory | 23 of 26 proved for every length with inputs in ±1, and the other 3 with inputs in ±0.9. All were used before: exploratory | [SHARP.md](research/INV-03/SHARP.md), sections 17, 19 and 20 |
| How it is proved | From the real start, mark every cell (program, rest of the memory) where a step can go. If nothing is added and no output can go out of the limit, it is proved | [reach.py](research/INV-03/reach.py), [fast.py](research/INV-03/fast.py) |
| Theory | What can be recovered, when a proof exists, how small the cells have to be | [theory/README.md](theory/README.md), Lean in `theory/` |
| Networks with 16 numbers of memory | **No proof.** One box for each state closes at real pairs in 53 of 55 if 6 or 8 steps are looked at together, and in 4 with one step | [ledger.py](research/INV-03/ledger.py), section 20 |

The form of the program (two variables, degree 2) is given by us. Causal means between steps, not inside a step. The arithmetic of the proof is of 64 bits, without error bars.

## Next, in this order. None is approved to run in the cloud

1. **Networks with 16 numbers of memory: cover all the inputs of 6 or 8 steps.** Theory and small tests, no big run. A box that is made again at each step grows 3 to 5 times; bounds of many steps at once went into the millions ([SHADOW.md](research/INV-03/SHADOW.md), section 9). Something between them is needed: for example, a set that keeps the relations between directions during the steps and becomes a box only at the end. Start with *lag* and *two back*, that close in 2 to 4 steps. It is refuted if the easiest of them does not close with all the inputs.
2. **The largest domain, found by the machine.** Section 20 chose ±0.9 by hand. Look for the largest range that can be proved, with the method not touched.
3. **New networks, with the method frozen**, wrong programs near the limit, and three answers: proved, refuted, not decided. It is the only part that can be called an evaluation.
4. A small independent checker of the cells, with error bars ([CHECKER.md](research/INV-03/CHECKER.md)).

## Already tried: do not repeat without a new reason

- Restart the network from the program some steps before (SHADOW.md, section 9), and measure the rest by its futures with one list for all states (section 10).
- One shape of the rest for all the states: box, ellipse, polygon, zones (SHARP.md, sections 13 to 15).
- Different axes for each state of the program: no better than the same for all (section 20).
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
