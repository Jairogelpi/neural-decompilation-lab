---
name: mathematical-discovery
description: Use for research questions of this project before designing an experiment - why a method fails, whether a proof can exist, what to try next. Settles by theory, literature or a counterexample what does not need a cloud run.
---

# Mathematical discovery

`AGENTS.md` says how to reason. This says in what order, with what tools, and when an experiment is allowed.

1. **State it.** Write the objects, the assumptions and the claim. Separate "our method fails" from "it is impossible". Read the negative results in `research/INV-03/SHARP.md` and `theory/README.md` first.
2. **Literature.** Follow citations in OpenAlex, then the `scholar` and `arxiv` servers, `search-scholar`, `search-arxiv`, `find-the-technique`. Open the source before citing it. Record its assumptions, and what it does not cover.
3. **Try to kill it cheaply.** Ask for the state, input or network that would refute the claim, or a whole family of methods, and search it: numbers, `z3`, `sympy`. A counterexample is replayed with separate code.
4. **Prove what carries weight.** Lean, in `theory/`: search Mathlib first, small lemmas, no `sorry`, `#print axioms` at the end. Check that the formal statement says what the text says.
5. **Attack your own result** with `critical-review`, and `contradiction-check` against what is already written.
6. **Experiment only if** the hypothesis, what would refute it, the criterion and the prediction are written before, and theory cannot decide. A cloud run needs the user's yes.
7. **Record** in `theory/README.md`: theorems, refuted conjectures, literature, open questions. Never drop a negative result, never call numbers a proof, never change a theorem only to make it provable.
