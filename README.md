# Neural Decompilation Lab

**From learned intelligence to executable algorithms.**

## Research question

> Can we automatically extract learned computational mechanisms from neural networks and transform them into independent, interpretable and verifiable programs?

Neural Decompilation Lab (NDL) is an independent research initiative exploring the intersection of:

- Mechanistic interpretability
- Causal discovery
- Neural representations
- Symbolic regression
- Program synthesis
- Formal verification
- Neural decompilation

## Research objectives

1. Understand how neural networks represent learned knowledge.
2. Identify computational mechanisms through causal interventions.
3. Extract explicit algorithms from learned representations.
4. Verify functional and causal equivalence.
5. Investigate the computational efficiency of extracted programs.

## Research progress

| ID | Investigation | Category | Status |
|----|---------------|----------|--------|
| [INV-00](research/INV-00/) | Anatomy of a Neural Black Box | Foundations | Completed |
| INV-01 | Geometry of Learned Knowledge | Foundations | Planned |
| INV-02 | Symmetries and Identifiability | Foundations | Planned |
| INV-03 | Mathematics of Causality | Foundations | Planned |
| INV-04 | Mechanism Evaluation | Foundations | Planned |

## First experiment: INV-00

A neural network with 17 trainable parameters was implemented using NumPy and trained to solve XOR.

Individual neuron ablations produced the following results:

| Intervention | Classification accuracy |
|--------------|-------------------------|
| Original network | 100% |
| Neuron 0 disabled | 100% |
| Neuron 1 disabled | 75% |
| Neuron 2 disabled | 50% |
| Neuron 3 disabled | 100% |

These results illustrate the distinction between **functional equivalence** and **mechanistic equivalence**.

They do **not** demonstrate automatic algorithm extraction.

## Hypotheses

| ID | Question | Investigation | Status |
|----|----------|---------------|--------|
| [NDL-H001](research/INV-00/HYPOTHESIS_NDL-H001.md) | Limits of single-neuron ablation | INV-00 | Design |

All investigations follow the [research protocol](docs/RESEARCH_PROTOCOL.md).

## Scientific principles

- Reproducible experiments.
- Explicit mathematical assumptions.
- Comparison against established baselines.
- Separation of observations, hypotheses and conclusions.
- Publication of negative results.
- Transparent limitations.
- No claims of novelty without supporting evidence.

## Long-term vision

Develop methods capable of transforming learned neural computations into explicit executable programs, with measurable functional fidelity, causal consistency and computational efficiency.

## Author

**Jairo Gelpi Moreno**

Independent research in artificial intelligence, data science and software engineering.

## License

[Apache License 2.0](LICENSE).
