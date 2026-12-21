# Research protocol

## Evaluation criteria

| Goal | Professional value | Required evidence |
|------|--------------------|-------------------|
| Formulate and test hypotheses experimentally | High | Falsifiable hypotheses and controlled experiments |
| Reproduce recent scientific work | High | Code, metrics and comparison with the authors |
| Detect limitations of the state of the art | Very high | Counterexamples and reproducible failures |
| Publish a reproducible experimental improvement | Very high | Comparison with baselines and independent validation |

## Mandatory process

Every investigation follows these steps:

1. **State of the art**: what have the best researchers achieved so far?
2. **Reproduction**: can we obtain the same results?
3. **Limitation detection**: under which conditions do their methods stop working?
4. **Own hypothesis**: which modification could address that limitation?
5. **Experimentation**: does our proposal actually outperform existing alternatives?
6. **Independent validation**: does the improvement hold on unseen problems?
7. **Publication**: code, evidence, results and limitations.

## Before implementing any proposal

Every investigation starts from the state of the art as of December 2026 and is revised as new work appears.

| Requirement | Action |
|-------------|--------|
| Currency | Review recent publications and earlier foundational work. |
| Originality | Search for work that already answers our hypothesis. |
| Source code | Examine relevant public implementations. |
| Reproducibility | Try to reproduce published results. |
| Competitiveness | Compare against the best available methods, not only simple baselines. |
| Efficiency | Measure compute, memory, time and scalability. |
| Mathematical rigor | Understand the equations and their assumptions before implementing. |
| Falsifiability | State in advance which results would refute the hypothesis. |

### Discard rule

If a proposal of ours already exists:

- Solved satisfactorily: drop it as an original contribution.
- Has limitations: investigate how to overcome them.
- Not reproducible: study why.
- A newer, more efficient solution exists: adapt our approach.

## Not a scientific contribution

- An impressive visual interface.
- An AI-generated mathematical document.
- Implementing an algorithm that already exists.
- Good results without comparison against alternatives.
- A novel-sounding idea without a literature check.

These may complement the project, but they are not its main value.
