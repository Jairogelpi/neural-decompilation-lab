---
name: scientific-discovery
description: The default way to work on any research question of this project - why a method fails, whether something can exist, what to try next, how to read a result. Goes from the question to the abstraction, the literature, new hypotheses, their refutation and a proof, and picks the skill for each obstacle. Settles by theory, literature or a counterexample what does not need a cloud run.
---

# Scientific discovery

`AGENTS.md` says how to reason. This says in what order, with what tools, and when an experiment is allowed. The aim is not only to solve the problem as it was given, but to find the principle that makes it easy, or that shows it is the wrong problem.

## The cycle

1. **State it.** Objects, assumptions, claim. Separate "our method fails" from "it is impossible", and "the network does it" from "our bound does it". Read first what failed before: `HANDOFF.md` ("Already tried"), `theory/README.md` ("Refuted"), `research/INV-03/SHARP.md`.
2. **Abstract and say it again** in three other ways (another field, another quantity, another order of "for all" and "exists"). Which part of the difficulty is of the problem, and which of the way it is written?
3. **Ideas first, alone.** At least three mechanisms, before searching, so that what is published does not fix the view. Then search, and open the ideas again.
4. **Literature.** Follow citations in OpenAlex, then the `scholar` and `arxiv` servers, `search-scholar`, `search-arxiv`, `find-the-technique`. Open the source before citing it. Record its assumptions, and what it does not cover.
5. **Is it new?** For each claim, the nearest work by name and the difference in one sentence. Three answers: known, adapted, not found. "Not found" is not "new". If it is too near, change the idea and not the words.
6. **Try to kill it cheaply.** Ask for the state, input or network that would refute the claim, or a whole family of methods, and search it: numbers, `z3`, `sympy`. A counterexample is replayed with separate code.
7. **Prove what carries weight.** Lean, in `theory/`: search Mathlib first, small lemmas, no `sorry`, `#print axioms` at the end. Check that the formal statement says what the text says.
8. **Attack your own result** with `critical-review`, and `contradiction-check` against what is already written.
9. **Experiment only if** the hypothesis, what would refute it, the criterion and the prediction are written before, and theory cannot decide. A cloud run needs the user's yes.
10. **Record** in `theory/README.md`: theorems, refuted conjectures, literature, open questions; in `HANDOFF.md` what changes for the next session. Never drop a negative result, never call numbers a proof, never change a theorem only to make it provable.

## When to stop and change the view

- **Two attempts at the same obstacle with nothing learned:** do not make a third variant. Go back to step 2 and change what is measured, or the object.
- **Before each new attempt**, read the failures of the same kind and say what is different now. If nothing is, do not run it.
- **After each result:** which part of the main question does it close, and what would still be missing if everything here went well?
- A failure ends with the general reason, not with "it did not work".

## Which skill for which obstacle

One or two at a time, not all.

| Obstacle | Skill |
|---|---|
| Do not know where to begin, or whether to go on | `mathematical-problem-solving` |
| The question may be badly put; two claims may be the same | `reformulation-reductions-and-equivalences` |
| Too many details | `toy-models-and-transference` |
| Is this bound or exponent believable? | `heuristics-scaling-and-calibration` |
| Something must hold for every length or for all time | `monotonicity-formulas-and-conservation-laws` |
| From "it exists" to a uniform number, or back | `compactness-and-contradiction`, `epsilon-of-room-and-limiting-arguments` |
| Constants that depend on one another | `parameter-hierarchies-and-quantifier-management` |
| What is regular and what is noise in a network | `structure-and-randomness`, `increment-and-regularity-arguments`, `entropy-methods` |
| It exists, but how? Most, or all? | `probabilistic-method-and-moments` |
| Off by a constant; a symmetry not used | `symmetry-amplification-and-tensor-power-trick` |
| Sums, scales, algebra | `cauchy-schwarz-duality-and-double-counting`, `dyadic-decomposition-and-induction-on-scales`, `polynomial-method-and-algebraic-auxiliaries` |
| A proof is stuck at one step | `math-research` |
| Check an argument, above all an easy one | `checking-proofs-and-finding-errors`, `critical-review` |
| Lean | `lean4:lean4`, `lean4:prove`, `search-mathlib`, `machine-assisted-mathematics` |
| Many ideas, to be put in order | `scientific-brainstorming` |
| From an observation to rival explanations and predictions | `hypothesis-generation` |
| What is known | `literature-review`, `track-down-reference`, `find-the-technique` |
| Is the evidence good enough for the claim? | `scientific-critical-thinking` |
| Write it for others | `mathematical-writing` |

A search by variation and selection (as AlphaEvolve) is only for a question with an evaluator that cannot be cheated, for example the checkers of `theory/`. It is a run: step 9.

## Limits of the skills that were brought from outside

Their list, versions and licences: `.claude/third-party/SOURCES.md`. This file and `AGENTS.md` win when they say something else. Do not run `proof_loop.py` or `run_referee.py` of `math-research` (they start another agent, `codex`), nor `generate_schematic*.py` of `literature-review` (a paid service). Nothing of this project goes to an outside service without the user's yes.
