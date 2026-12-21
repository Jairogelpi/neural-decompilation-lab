"""INV-01.03: identities in src/ndl/walsh.py checked against exact enumeration."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ndl import walsh as w  # noqa: E402

RNG = np.random.default_rng(0)
TABLES = {n: RNG.uniform(-1, 1, 2 ** n) for n in (1, 2, 3, 6, 10)}


def naive_walsh(t):
    n = len(t).bit_length() - 1
    x = w.masks(n)
    return np.array([np.mean(t * (-1) ** x[:, [i for i in range(n) if S >> i & 1]].sum(1)) for S in range(len(t))])


@pytest.mark.parametrize("n", [1, 2, 3, 6])
def test_fwht_matches_definition(n):
    np.testing.assert_allclose(w.fwht(TABLES[n]), naive_walsh(TABLES[n]), atol=1e-12)


@pytest.mark.parametrize("n", [1, 3, 10])
def test_inverses_and_parseval(n):
    t = TABLES[n]
    np.testing.assert_allclose(w.ifwht(w.fwht(t)), t, atol=1e-12)
    np.testing.assert_allclose(w.imobius(w.mobius(t)), t, atol=1e-9)
    assert np.isclose(w.level_weights(w.fwht(t)).sum(), np.mean(t ** 2))


def test_or_example():
    t = [0, 10, 10, 10]  # masks 00, 10 (x_0=1), 01, 11
    np.testing.assert_allclose(w.mobius(t), [0, 10, 10, -10])
    np.testing.assert_allclose(w.fwht(t), [7.5, -2.5, -2.5, -2.5])


def test_mobius_definition():
    t = TABLES[3]
    for S in range(8):
        subsets = [T for T in range(8) if T & ~S == 0]
        assert np.isclose(w.mobius(t)[S], sum((-1) ** (bin(S).count("1") - bin(T).count("1")) * t[T] for T in subsets))


@pytest.mark.parametrize("n", [3, 6])
def test_krawtchouk_kernel_gives_low_weight(n):
    t = TABLES[n]; x = w.masks(n)
    h = (x[:, None, :] != x[None, :, :]).sum(-1)
    lhs = np.mean(t[:, None] * t[None, :] * w.krawtchouk2(h, n))  # exact expectation over independent x, y
    assert np.isclose(lhs, w.level_weights(w.fwht(t))[:3].sum())


@pytest.mark.parametrize("rho", [-0.7, 0.0, 0.3, 1.0])
def test_stability_exact(rho):
    n = 6; t = TABLES[n]; x = w.masks(n)
    d = (x[:, None, :] != x[None, :, :]).sum(-1)
    p = ((1 - rho) / 2) ** d * ((1 + rho) / 2) ** (n - d) / 2 ** n  # P(x, y)
    assert np.isclose(np.sum(p * t[:, None] * t[None, :]), w.stab_exact(w.fwht(t), rho))


def test_finite_difference_bias_formula():
    t = TABLES[10]; c = w.fwht(t); W = w.level_weights(c); rho = 0.2
    g = lambda r: w.stab_exact(c, r)
    est = w.tail_finite_diff(g(-rho), g(0), g(rho), np.mean(t ** 2), rho)
    # Ẽ = E_{>2} − Σ_{k≥3} ρ^{k-1 or k-2} W_k: odd k leak into W̃₁, even k into W̃₂
    leak = sum(rho ** (k - 1 if k % 2 else k - 2) * W[k] for k in range(3, len(W)))
    assert np.isclose(est, W[3:].sum() - leak)


def test_tail_ustat_unbiased():
    n = 6; t = TABLES[n]; rng = np.random.default_rng(2)
    true = w.level_weights(w.fwht(t))[3:].sum()
    reps = []
    for _ in range(3000):
        i = rng.integers(0, 2 ** n, 20)
        reps.append(w.tail_ustat(w.masks(n)[i], t[i]))
    assert abs(np.mean(reps) - true) < 4 * np.std(reps) / np.sqrt(len(reps))


def test_hamming_matches_broadcast():
    x = np.random.default_rng(3).integers(0, 2, (40, 9))
    np.testing.assert_array_equal(w.hamming(x, x), (x[:, None, :] != x[None, :, :]).sum(-1))


def test_correlated_sampling_rate():
    x = np.zeros((200_000, 1), dtype=int)
    for rho in (-0.5, 0.4):
        y = w.correlated(x, rho, np.random.default_rng(1))
        assert abs(np.mean((-1) ** y) - rho) < 0.01
