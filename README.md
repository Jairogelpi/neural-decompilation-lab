# Neural Decompilation Lab

[![tests](https://github.com/Jairogelpi/neural-decompilation-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/Jairogelpi/neural-decompilation-lab/actions/workflows/tests.yml)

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

| ID | Investigation | Category | Training | Reproducibility | Original research |
|----|---------------|----------|----------|-----------------|-------------------|
| [INV-00](research/INV-00/) | Anatomy of a Neural Black Box | Foundations | Completed | Verified (CI) | None (educational) |
| INV-01 | Neural Interaction Recovery | Foundations | Suspended ([INV-01.04](research/INV-01.04/RESULTS.md) evaluated: 3 predictions confirmed, 2 refuted, 2 inconclusive; [INV-01.05](research/INV-01.05/RESULTS.md) evaluated: 2 confirmed, 2 refuted, 1 inconclusive; [INV-01.07](research/INV-01.07/RESULTS.md) negative, stopped before evaluation) | — | — |
| INV-02 | [Certified Functional Decompilation](research/INV-02/DESIGN.md) | Program extraction | In progress; verifier and [first control](research/INV-02/STEP3.md) passed, evaluation not started | — | Not established |
| INV-03 | [When can a network be decompiled?](research/INV-03/README.md) | Foundations | In development; one evaluation, partial. Recurrent networks: programs [proved for every length](research/INV-03/SHADOW.md) in 4 of 8 development networks (rounding not covered); [hidden variables](research/INV-03/HIDDEN_EVAL.md) evaluated on new laws: partial, 21 of 30, without a proof; [both things together](research/INV-03/WHOLE.md) [evaluated](research/INV-03/WHOLE_EVAL.md) on new laws in small networks without spare memory: partial, 16 of 30 proved, no false proof found; [training on the extremes](research/INV-03/EXTREMES.md) not shown to help, and often our search is what fails | — | Not established |

See [ROADMAP.md](ROADMAP.md).

## First experiment: INV-00

A neural network with 17 trainable parameters was implemented using NumPy and trained to solve XOR.

Individual neuron zero ablations produced the following results ([full results](research/INV-00/RESULTS.md), reproducible with `pytest`):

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
| [NDL-H001](hypotheses/NDL-H001.md) | Adaptive and reliable recovery of neural interactions | INV-01 | Literature audit |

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
