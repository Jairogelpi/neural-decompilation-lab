"""INV-01.04 Appendix A and A1.2: exact checks of the proof's steps, and of the code against them."""
import math
import random
import sys
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "INV-01.04"))
import bench as b  # noqa: E402

C, DP, DM = F(1, 2), F(21, 40), F(19, 40)          # clipping constant and d± = (1 ± 0.05)/2


def factors(x, m, lam):
    up = lam if m == 0 else min(lam, C / m)
    down = lam if m == 1 else min(lam, C / (1 - m))
    return 1 + up * (x - m), 1 - down * (x - m)


def bet(past, alpha):
    """λ_i of Appendix A from x_1..x_{i−1} only, as an exact rational."""
    s, q = 0.0, 0.0
    for k, x in enumerate(past, 1):
        q += (float(x) - (0.5 + s) / k) ** 2
        s += float(x)
    i = len(past) + 1
    return F(math.sqrt(2 * math.log(2 / alpha) / ((0.25 + q) / i * i * math.log(i + 1))))


def test_lemma_1_exact():
    rnd = random.Random(580)
    frac = lambda: F(rnd.randint(0, 60), 60)
    for _ in range(20_000):
        x, lam, (m1, m2) = frac(), F(rnd.randint(0, 400), 40), sorted((frac(), frac()))
        (p1, n1), (p2, n2) = factors(x, m1, lam), factors(x, m2, lam)
        assert p1 >= p2 >= 1 - C and 1 - C <= n1 <= n2


def paths(mean, alpha, T=7):
    """Every path of x ∈ {0, 1/2, 1} with E[x] = mean: (probability, [(x_i, λ_i)])."""
    p1 = mean - F(1, 8)
    law = {F(0): 1 - p1 - F(1, 4), F(1, 2): F(1, 4), F(1): p1}
    bets = {}
    for xs in product(law, repeat=T):
        prob, steps = F(1), []
        for i, x in enumerate(xs):
            if xs[:i] not in bets:
                bets[xs[:i]] = bet(xs[:i], alpha)
            prob *= law[x]; steps.append((x, bets[xs[:i]]))
        yield prob, steps


@pytest.mark.parametrize("mean", [DM, F(1, 2), DP])
def test_martingale_ville_and_decisions_by_full_enumeration(mean):
    alpha = 0.8
    level = 1 / F(alpha)
    total = crossed = wrong = F(0)
    for prob, steps in paths(mean, alpha):
        K = {m: [F(1), F(1)] for m in (mean, DP, DM)}
        hit, seen = False, set()
        for x, lam in steps:
            for m, k in K.items():
                up, down = factors(x, m, lam)
                k[0] *= up; k[1] *= down
            hit |= sum(K[mean]) / 2 >= level
            seen |= {name for name, m, side in (("p_dp", DP, 0), ("p_dm", DM, 0), ("m_dp", DP, 1), ("m_dm", DM, 1))
                     if K[m][side] / 2 >= level}
        relevant, negligible = bool(seen & {"p_dp", "m_dm"}), {"m_dp", "p_dm"} <= seen
        bad = relevant if mean == F(1, 2) else relevant or negligible       # at |θ| = δ every label is wrong
        assert hit or not bad                                               # a wrong label implies the Ville event
        total += prob * sum(K[mean]) / 2; crossed += prob * hit; wrong += prob * bad
    assert total == 1                                                       # E[M_T(m*)] = 1, exactly
    assert 0 < crossed <= F(alpha) and wrong <= crossed


def scalar_crossings(y, alpha_p):
    """Independent scalar version of A1.2: first crossing time of each of the four capitals."""
    dp, dm = 0.525, 0.475
    logK, first, s, q = dict.fromkeys(("p_dp", "p_dm", "m_dp", "m_dm"), 0.0), {}, 0.0, 0.0
    for i, x in enumerate(y, 1):
        lam = math.sqrt(2 * math.log(2 / alpha_p) / ((0.25 + q) / i * i * math.log(i + 1)))
        for name, sign, m, cap in (("p_dp", 1, dp, 0.5 / dp), ("p_dm", 1, dm, 0.5 / dm),
                                   ("m_dp", -1, dp, 0.5 / (1 - dp)), ("m_dm", -1, dm, 0.5 / (1 - dm))):
            logK[name] += math.log(1 + sign * min(lam, cap) * (x - m))
            if logK[name] >= math.log(2 / alpha_p):
                first.setdefault(name, i)
        q += (x - (0.5 + s) / i) ** 2
        s += x
    return logK, first


def run_code(X, v, chunk):
    cert = b.TwoPointCert(X.shape[1], 0.05)
    for k in range(0, len(v), chunk):
        cert.update(X[k:k + chunk], v[k:k + chunk])
    return cert


def test_code_matches_scalar_version_and_never_uses_the_future():
    f = b.mode_a(8, b.rng_for(581, 1))
    X = b.masks(b.rng_for(581, 2), 3000, 8); v = f(X)
    cert = run_code(X, v, 700)
    Y = (v[:, None] * cert.chis(X) + 1) / 2
    for j in range(cert.N):
        logK, first = scalar_crossings(Y[:, j], 0.05 / cert.N)
        for name in logK:
            assert cert.crossed[name][j] == first.get(name, -1)
            assert math.isclose(cert.logK[name][j], logK[name], abs_tol=1e-8)
    assert (cert.label > 0).all()
    t0 = 1500
    v2 = v.copy(); v2[t0:] = -1.0                                   # another future, same chunks
    other = run_code(X, v2, 700)
    for name in cert.crossed:
        a, c = cert.crossed[name], other.crossed[name]
        assert np.array_equal(np.where((a > 0) & (a <= t0), a, -1), np.where((c > 0) & (c <= t0), c, -1))
