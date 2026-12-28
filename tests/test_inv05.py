"""INV-05: the bound that does not ask how open the gates are holds, and stays small where the old one says nothing."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1] / "research"
sys.path[:0] = [str(ROOT / "INV-05"), str(ROOT / "INV-04")]
qcert = pytest.importorskip("qcert")
text = pytest.importorskip("text")
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location("inv05_open", ROOT / "INV-05" / "open.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)
K, M = 5, 6


def network(seed, bias):
    g = np.random.default_rng(seed)
    b = lambda: np.r_[g.normal(size=M), g.uniform(0, bias, M)]
    return [(g.normal(size=(2 * M, 2 * K)), b()), (g.normal(size=(2 * M, 2 * M)) * .5, b()), (g.normal(size=(K, 2 * M)), g.normal(size=K))]


@pytest.mark.parametrize("bias", [0, 10, 40])
def test_the_bound_holds_and_does_not_grow_with_open_gates(bias, monkeypatch):
    N = network(bias, bias)
    P = [(W.round(5), b.round(5)) for W, b in N]
    eps = float(gates.bounds(N, P, M, K)[1])
    texts = [np.random.default_rng(s).integers(0, K, 400) for s in range(4)] + [np.full(400, k) for k in range(K)]
    seen = max(abs(qcert.logits(N, x, M, K) - qcert.logits(P, x, M, K)).max() for x in texts)
    assert 0 < seen <= eps < .05
    if bias == 40:
        monkeypatch.setattr(text, "K", K)
        assert text.bound(*[[(torch.tensor(W), torch.tensor(b)) for W, b in Q] for Q in (N, P)]) > 1


def test_no_bound_is_given_for_a_copy_that_is_far():
    N = network(0, 0)
    assert gates.bounds(N, [(W + 1, b) for W, b in N], M, K) is None


def test_the_loop_of_a_gru():
    W = np.zeros((3, 1))
    W[2] = .5                                   # only the new number reads the memory
    assert gates.loop(W, np.zeros(3)) == (.5, .5)
    W[1] = 1.                                   # and now the gate too
    assert gates.loop(W, np.zeros(3)) == (2.5, .5)
