# NDL-H001 — Adaptive and Reliable Recovery of Neural Interactions

**Status:** Literature audit. Not implemented. Originality not established.

## Version 2 (2026-12-21, current)

Investigate whether relevant neural interactions can be recovered with a reduced number of interventions, while keeping explicit guarantees on recovery errors and detecting when the available evidence is insufficient.

| Problem | Status in the literature |
|---------|--------------------------|
| Detecting neural redundancy | Known |
| Evaluating all interactions | Solved by exhaustive enumeration |
| Fewer evaluations via LASSO / Walsh–Hadamard | Investigated in 2026 (Epistatic Circuits) |
| Adaptive intervention selection | Investigated in 2026 (Active Circuit Discovery, MechRL) |
| Certifying circuits / causal claims | Investigated in 2026 (Certified Circuits, Certified Interventional Fidelity) |
| Interaction recovery with certified error bounds | Candidate gap, not yet shown to be open |

See [the literature review](../papers/NDL-H001_literature.md) and [the synthesis](../papers/NDL-H001_synthesis.md). The synthesis refines the remaining gap to **certified sparse interaction recovery** (support-level guarantees with abstention). That gap is not yet shown to be open.

## Version 1 (superseded) — Limits of single-neuron ablation

### Question

To what extent do single-neuron ablations identify the components a network needs to solve a task?

### Hypothesis

A neuron's individual importance can be insufficient to predict its joint importance, because of interactions and redundancy mechanisms.

This hypothesis is **not novel**. It is used as a first methodological exercise and as a reference for later investigations.

### Experimental design

| Variable | Setting |
|----------|---------|
| Architecture | 2 → 4 → 1 |
| Independent networks per function | 100 (different seeds) |
| Target functions | All 16 two-input Boolean functions |
| Ablation configurations per network | 16 (including the intact network) |
| Total trainings | 1,600 |
| Total configuration evaluations | 25,600 |

Non-converging trainings are recorded and reported, not discarded.

### Methods compared

| ID | Method | Interventions per network |
|----|--------|---------------------------|
| M0 | Single-neuron ablation | 4 |
| M1 | Exhaustive ablation (reference) | 15 + intact |
| M2 | Adaptive ablation (to be designed after the literature review) | — |

### Scalability

Exhaustive ablation needs `N = 2^n` evaluations for `n` neurons. With `n = 4`: 16 configurations (about 16 ms at 1 ms per evaluation, no parallelism). This grows exponentially with `n`.

### Metrics

Fidelity of the identified mechanisms, false positives, false negatives, number of interventions and run time.

### Potential contribution

Not showing that neural redundancy exists (already known), but a strategy that identifies relevant interactions with fewer interventions than existing methods.

### Open design decisions

- **Ablation type**: zero, mean or resampling ablation. Results can differ between them.
- **Trivial functions**: 2 of the 16 functions are constant and 4 depend on a single input. They should be reported separately so they do not inflate the aggregate results.

### Next step

State-of-the-art review: mechanistic interpretability, Shapley interaction indices, circuit discovery and adaptive experimental design.
