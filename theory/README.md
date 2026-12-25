# Theory

What is known without running anything, or with a counterexample. Check the proofs: `cd theory`, `lake exe cache get`, `lake build`.

## Theorems (Lean, [Certificates.lean](Theory/Certificates.lean))

They assume nothing of the network or of the program: only a pair of states, a step and an error of the output.

| Name | What it says |
|---|---|
| `exists_invariant_iff` | A relation that proves the program exists exactly when the program is right for every sequence |
| `exists_discrepancy_iff` | The same for a function V(h, z) that bounds the error and whose level is kept. So V proves no more than a relation |
| `rounds_safe` | In a proof by rounds of k steps, no state of the relation has a future out of the limit. One such future refutes the relation, whatever its shape |
| `mixed_state` | One shape for all the states holds every state of the program with every rest |
| `worst_least` | The largest error of any future is the smallest V that never grows |

These are known facts of simulation relations and invariant sets, written for our case. They are not new.

## Refuted

| Conjecture | How |
|---|---|
| Another shape of the rest (ellipse, polygon, zones) is enough in *variance 0.6* | SHARP.md, section 14 |
| In 1202 and 1205 no single shape can exist | We predicted it, and no state was found that shows it. SHARP.md, section 15 |
| In 207 a single shape exists, with that region and that E | A state and 12 inputs. SHARP.md, section 15 |

## Open

- Does the largest relation, found by taking away from everything allowed, reach where growing does not? In 1 of 4 networks, yes. In the other 3 everything went away with the grids tried, and it is not known if a finer one is enough. SHARP.md, section 16
- What can be recovered of the network when two programs are equally near?

## Literature read for this

| Work | What it gives | What it does not |
|---|---|---|
| Burciaga 2026, [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (preprint) | **The nearest to ours**: from a small recurrent network an automaton, a counterexample if it is wrong, and boxes that prove it for any length | Finite states and letters, the right automaton must be known, 8 hidden units |
| Ye, Zhang, Xu 2026, [Maximal controlled invariant set](https://arxiv.org/abs/2608.07908) (preprint) | Starts from everything allowed and takes away, with boxes and bounds | One system with a control to choose, not a network against a program |
| Nadali and others 2024, [Neural simulation relations](https://arxiv.org/abs/2412.01783) | V learned as a network, between two systems | To move a controller, not to read a program |
| Zhu and others 2019, [Inductive synthesis](https://doi.org/10.1145/3314221.3314638) | Searches a program and its invariant together | The program replaces a controller that keeps a safety condition |
| Jacoby and others 2020, [Invariant inference for RNNs](https://arxiv.org/abs/2004.02462) | Invariants for recurrent networks | Properties, not a program |
| Marzouk, de la Higuera 2020, [Distance between FSM and RNN](https://arxiv.org/abs/2004.00478) | Equality of a ReLU language network and a probabilistic automaton is undecidable in general | It is for their networks, of unlimited size: it says nothing of ours, but "not decided" may be unavoidable in general |

Abstracts and the parts needed were read, not every proof.
