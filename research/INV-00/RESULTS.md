# INV-00 · Results

All values are produced by `run_experiment.py` (NumPy 2.5.5, Python 3.14). They match the outputs stored in `INV_00.ipynb`, which ran on Colab with NumPy 2.4.6. The tests check this agreement. Full values: `results/inv00_results.json`.

## Trained network

| Input | Target | $p$ |
|-------|--------|-----|
| (0,0) | 0 | 0.00099 |
| (0,1) | 1 | 0.99227 |
| (1,0) | 1 | 0.99489 |
| (1,1) | 0 | 0.00814 |

Accuracy 100%. Cross-entropy at the last epoch is 0.0055, measured before that epoch's parameter update (`final_loss` in the JSON).

Hidden activations (rows: inputs, columns: neurons 0–3):

| Input | h0 | h1 | h2 | h3 |
|-------|----|----|----|----|
| (0,0) | −0.710 | 0.756 | −0.020 | −0.448 |
| (0,1) | −1.000 | −0.988 | −0.910 | −0.994 |
| (1,0) | 0.900 | −0.971 | 0.998 | 0.727 |
| (1,1) | −0.966 | −1.000 | 0.958 | −0.898 |

Output weights $V$ = (3.95, −5.26, −5.37, 1.89).

## Single-neuron zero ablations

| Ablated | Accuracy | Mean $\lvert\Delta p\rvert$ | Misclassified inputs |
|---------|----------|------------------|----------------------|
| none | 100% | — | — |
| neuron 0 | 100% | 0.108 | — |
| neuron 1 | 75% | 0.272 | (0,1): p = 0.416 |
| neuron 2 | 50% | 0.271 | (0,1): p = 0.491; (1,1): p = 0.585 |
| neuron 3 | 100% | 0.014 | — |

The symbolic program `int(a != b)` gives the same label on all 4 inputs.

## Observations

- Neurons 1 and 2 are individually necessary for 100% accuracy in this network. Neurons 0 and 3 are not.
- Neuron 0 changes the probabilities substantially (0.108) without changing any label. Accuracy alone hides this effect.

## Conclusions (limited to this setup)

- The network and `int(a != b)` are **functionally** equivalent on the domain.
- **Mechanistic** equivalence is not established. Single ablations do not say whether neurons 0 and 3 are redundant jointly, or what each neuron computes.
- No algorithm was extracted automatically.
