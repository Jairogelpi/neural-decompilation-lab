"""INV-00 reproducibility: values must match the outputs stored in the original notebook."""
import importlib.util
import json
from pathlib import Path

import numpy as np

INV00 = Path(__file__).resolve().parents[1] / "research" / "INV-00"
spec = importlib.util.spec_from_file_location("run_experiment", INV00 / "run_experiment.py")
exp = importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
RES, _ = exp.run()

# Printed in INV_00.ipynb (Colab, NumPy 2.4.6), rounded as printed there.
NB_PROBS = [0.00099, 0.99227, 0.99489, 0.00814]
NB_W = [[2.35828033, -3.10015945, 3.44937368, 1.4043814], [-3.50465614, -3.53799223, -1.50950317, -2.38154644]]
NB_ABLATIONS = [(1.0, 0.108), (0.75, 0.272), (0.5, 0.271), (1.0, 0.014)]


def test_matches_notebook():
    assert RES["accuracy"] == 1.0
    np.testing.assert_allclose(RES["probabilities"], NB_PROBS, atol=5e-6)
    np.testing.assert_allclose(RES["params"]["W"], NB_W, atol=5e-9)
    for a, (acc, dp) in zip(RES["ablations"], NB_ABLATIONS):
        assert a["accuracy"] == acc
        assert abs(a["mean_abs_prob_change"] - dp) <= 5e-4


def test_matches_committed_results():
    saved = json.loads((INV00 / "results" / "inv00_results.json").read_text())
    for key in ("probabilities", "hidden_activations"):
        np.testing.assert_allclose(RES[key], saved[key], atol=1e-8)
    assert [a["accuracy"] for a in RES["ablations"]] == [a["accuracy"] for a in saved["ablations"]]
