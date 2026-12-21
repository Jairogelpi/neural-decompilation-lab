# INV-01.03 · Walsh and Möbius Foundations

**Category:** Foundations (educational) + mathematical checks for [the INV-01.02 audit](../../papers/NDL-H001_math_audit.md). Not original research.

Ten short notebooks (in Spanish). Each one derives a result, implements it with the shared code in [src/ndl/walsh.py](../../src/ndl/walsh.py), and checks it against exact enumeration or simulation.

| Lab | Notebook | Topic |
|-----|----------|-------|
| 01.03.01 | [pseudoboolean](INV_01_03_01_pseudoboolean.ipynb) | Mask functions; the INV-00 XOR network as an example |
| 01.03.02 | [mobius](INV_01_03_02_mobius.ipynb) | Möbius transform; AND/OR/XOR; logit vs probability |
| 01.03.03 | [walsh](INV_01_03_03_walsh.ipynb) | Walsh basis; basis-dependent sparsity; zero vs mean ablation |
| 01.03.04 | [fwht](INV_01_03_04_fwht.ipynb) | Fast Walsh–Hadamard transform |
| 01.03.05 | [parseval](INV_01_03_05_parseval.ipynb) | Parseval, level weights W_k; metric-induced interactions |
| 01.03.06 | [stability](INV_01_03_06_stability.ipynb) | Noise stability Stab_ρ = Σ ρ^k W_k |
| 01.03.07 | [tail_estimators](INV_01_03_07_tail_estimators.ipynb) | Three E_{>2} estimators on planted spectra |
| 01.03.08 | [rates](INV_01_03_08_rates.ipynb) | Empirical check of the predicted rates |
| 01.03.09 | [confidence_sequences](INV_01_03_09_confidence_sequences.ipynb) | Betting confidence sequences; three-way decision |
| 01.03.10 | [bogdanov_taschin](INV_01_03_10_bogdanov_taschin.ipynb) | W₁ estimation, random samples and Chebyshev nodes (partial reconstruction, not a reproduction) |

## Reproduce

```bash
pip install -r requirements.txt
python research/INV-01.03/run_notebooks.py   # re-executes the notebooks and stores their printed output
pytest -q                                    # identities (tests/test_walsh.py) + notebook outputs (tests/test_inv0103_notebooks.py)
```

`run_notebooks.py` runs the code cells with `exec`, as `tests/test_inv00.py` does, so no Jupyter is needed. Lines that start with `tiempo` are wall-clock timings and are not compared.

See [EXPERIMENTS.md](EXPERIMENTS.md) for the setup and [RESULTS.md](RESULTS.md) for the measured values.
