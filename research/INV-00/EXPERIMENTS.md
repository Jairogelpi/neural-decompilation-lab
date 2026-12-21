# INV-00 · Experiments

| Setting | Value |
|---------|-------|
| Data | The 4 XOR inputs (whole domain; no train/test split) |
| Architecture | 2 → 4 → 1, tanh hidden, sigmoid output |
| Initialization | `numpy.random.default_rng(42)`: `W, V ~ N(0,1)`, biases 0 |
| Training | 5,000 epochs of full-batch gradient descent, lr 0.1, binary cross-entropy |
| Decision rule | $p \ge 0.5 \Rightarrow 1$ |
| Interventions | Zero ablation of each hidden neuron separately (4 interventions) |
| Measures | Accuracy over the 4 inputs; mean $\lvert p_{ablated} - p \rvert$ |
| Symbolic baseline | `int(a != b)`, compared on the 4 inputs |

## Limits of this design

- **A single seed:** results describe this one network, not 2-4-1 networks in general.
- **Single ablations only:** joint effects of neuron pairs or larger sets are not measured (see [NDL-H001](../../hypotheses/NDL-H001.md)).
- **Zero ablation only:** no mean or resampling ablation.
- **Accuracy on 4 points is coarse:** it only takes the values 0, 25, 50, 75 and 100%.
