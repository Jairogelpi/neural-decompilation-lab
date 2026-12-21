# INV-00 · Anatomy of a Neural Black Box

**Category:** Foundations (educational). Not original research.

A 2 → 4 → 1 network (17 parameters) trained with NumPy on XOR, then inspected: weights, hidden activations and single-neuron zero ablations.

| Item | Status |
|------|--------|
| Educational notebook | Completed ([INV_00.ipynb](INV_00.ipynb), in Spanish) |
| Reproducibility | Verified: re-run in a clean environment matches the notebook's stored outputs ([tests](../../tests/test_inv00.py)) |
| Original contribution | None |

## Reproduce

```bash
pip install -r requirements.txt
python research/INV-00/run_experiment.py   # writes results/ and figures/
pytest -q
```

## Files

- [THEORY.md](THEORY.md) — the model and training equations.
- [EXPERIMENTS.md](EXPERIMENTS.md) — the setup and its limits.
- [RESULTS.md](RESULTS.md) — measured values.
- [run_experiment.py](run_experiment.py) — script version of the notebook experiment. The model code is in [src/ndl/xor.py](../../src/ndl/xor.py).
- `results/inv00_results.json` — parameters, predictions, activations and ablations. `results/loss.csv` — loss per epoch.
- `figures/` — loss curve and activation heatmap.
- `presentation/` — pending: the original presentation has not been added yet.
