"""INV-04: the exported network says what the trained one says, and no run goes beyond the bound."""
import copy
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1] / "research"
os.environ.setdefault("INV03", str(ROOT / "INV-03"))
sys.path.insert(0, str(ROOT / "INV-04"))
import glass  # noqa: E402


def small(seed):
    torch.manual_seed(seed)
    net = glass.Glass(2, 5)
    net.prune(1)
    return net, glass.export(net)


@pytest.mark.parametrize("seed", range(3))
def test_the_exported_network_is_the_trained_one(seed):
    net, N = small(seed)
    x = np.random.default_rng(seed).uniform(-1, 1, (50, 30))
    assert abs(net(torch.tensor(x, dtype=torch.float32)).detach().numpy() - glass.run(N, x)).max() < 1e-4


@pytest.mark.parametrize("seed", range(3))
def test_the_short_program_stays_within_its_bound_and_is_shorter(seed):
    N = small(seed)[1]
    P = glass.simplify(N, 1.)
    eps = glass.bounds(N, P)[1]
    x = np.random.default_rng(seed).choice([-1., -.5, 0., 1.], (2000, 60))
    assert abs(glass.run(N, x) - glass.run(P, x)).max() <= eps <= 1. and glass.terms(P) < glass.terms(N)


def test_a_wrong_program_has_a_larger_bound():
    N = small(0)[1]
    W = copy.deepcopy(N)
    W["units"][0]["b"][0] += .5
    assert glass.bounds(N, W)[1] > glass.bounds(N, N)[1] == 0


def test_the_bound_of_the_quasi_recurrent_network_holds():
    qrnn = pytest.importorskip("qrnn")
    torch.manual_seed(0)
    net = qrnn.Qrnn(6)
    N = qrnn.numbers(net)
    P = [(W.round(2), b.round(2)) for W, b in N]
    x = np.random.default_rng(0).choice([-1., 1.], (500, 80))
    assert abs(net(torch.tensor(x, dtype=torch.float32)).detach().numpy() - qrnn.run(N, x)).max() < 1e-4
    assert 0 < abs(qrnn.run(N, x) - qrnn.run(P, x)).max() <= qrnn.bound(N, P)
