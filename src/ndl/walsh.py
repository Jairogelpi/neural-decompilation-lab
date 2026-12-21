"""Walsh/Möbius tools for pseudo-Boolean functions on masks x ∈ {0,1}^n (INV-01.03).

Conventions:
- A mask, and a subset S of components, are both encoded as an integer bitmask: bit i set means x_i = 1 (component i kept).
- Walsh characters χ_S(x) = (-1)^{|S ∩ x|}; coefficients f̂(S) = E_x[f(x) χ_S(x)] under uniform masks.
- Möbius coefficients satisfy f(x) = Σ_{S ⊆ x} c_S.
"""
import numpy as np


def masks(n):
    """All 2^n masks as an int array of shape (2^n, n), row i = bits of i."""
    return (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1


def table(f, n):
    """Truth table of f, which takes an (m, n) 0/1 array and returns m values."""
    return np.asarray(f(masks(n)), dtype=float)


def popcount(a):
    return np.array([bin(int(i)).count("1") for i in np.ravel(a)]).reshape(np.shape(a))


def fwht(t):
    """Walsh coefficients f̂(S) for every S (index = bitmask), O(n 2^n)."""
    a = np.array(t, dtype=float)
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], axis=1).reshape(-1)
        h *= 2
    return a / len(a)


def ifwht(c):
    return fwht(c) * len(c)


def mobius(t):
    """Möbius coefficients c_S = Σ_{T ⊆ S} (-1)^{|S|-|T|} f(T)."""
    c = np.array(t, dtype=float)
    n = len(c).bit_length() - 1
    for i in range(n):
        has = (np.arange(len(c)) >> i) & 1 == 1
        c[has] -= c[~has]
    return c


def imobius(c):
    t = np.array(c, dtype=float)
    n = len(t).bit_length() - 1
    for i in range(n):
        has = (np.arange(len(t)) >> i) & 1 == 1
        t[has] += t[~has]
    return t


def level_weights(coef):
    """W_k = Σ_{|S|=k} f̂(S)^2 for k = 0..n."""
    k = popcount(np.arange(len(coef)))
    return np.bincount(k, weights=np.asarray(coef) ** 2, minlength=len(coef).bit_length())


def stab_exact(coef, rho):
    """Stab_ρ = Σ_k ρ^k W_k."""
    w = level_weights(coef)
    return float(np.sum(rho ** np.arange(len(w)) * w))


def correlated(x, rho, rng):
    """y with E[χ_i(x)χ_i(y)] = ρ: each bit flipped independently with probability (1-ρ)/2; ρ ∈ [-1, 1]."""
    return x ^ (rng.random(x.shape) < (1 - rho) / 2)


def hamming(x, y):
    """Pairwise Hamming distances between rows of 0/1 arrays x (m, n) and y (k, n), using O(m·k) memory."""
    x = np.asarray(x, dtype=np.int64); y = np.asarray(y, dtype=np.int64)
    return x @ (1 - y).T + (1 - x) @ y.T


def krawtchouk2(h, n):
    """K₂(z) = Σ_{|S|≤2} χ_S(z) as a function of the Hamming weight h = |z|."""
    s = n - 2 * np.asarray(h, dtype=float)
    return 1 + s + (s ** 2 - n) / 2


# --- estimators of E_{>2} = Σ_{|S|>2} f̂(S)^2 (see papers/NDL-H001_math_audit.md §3) ---

def tail_ustat(x, v):
    """Unbiased U-statistic: mean(v²) − mean_{i≠j} v_i v_j K₂(x_i ⊕ x_j), from i.i.d. uniform samples."""
    x = np.asarray(x); v = np.asarray(v, dtype=float); m, n = x.shape
    k = v[:, None] * v[None, :] * krawtchouk2(hamming(x, x), n)  # O(m²) memory
    w_low = (k.sum() - np.trace(k)) / (m * (m - 1))
    return float(np.mean(v ** 2) - w_low)


def stab_mc(f, n, rho, m, rng, return_sq=False):
    """Monte Carlo estimate of Stab_ρ from m correlated pairs (2m evaluations of f).
    With return_sq, also returns mean f(x)², an estimate of E[v²] from the same evaluations."""
    x = rng.integers(0, 2, (m, n))
    fx = f(x)
    g = float(np.mean(fx * f(correlated(x, rho, rng))))
    return (g, float(np.mean(fx ** 2))) if return_sq else g


def tail_finite_diff(g_minus, g0, g_plus, ev2, rho):
    """Ẽ_{>2} = E[v²] − W₀ − W̃₁ − W̃₂ from Stab at (−ρ, 0, ρ).

    Biased downwards even with exact inputs: Ẽ_{>2} = E_{>2} − Σ_{k≥3} ρ^{k−1 or k−2} W_k ≤ E_{>2}
    (odd k leak into W̃₁, even k into W̃₂). Not a valid upper bound on the omitted energy.
    """
    w1 = (g_plus - g_minus) / (2 * rho)
    w2 = (g_plus + g_minus - 2 * g0) / (2 * rho ** 2)
    return ev2 - g0 - w1 - w2
