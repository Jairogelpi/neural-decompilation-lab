"""INV-02: which knowledge of a middle step would help to find a program? See MIDDLE_STEP.md. Only the first check: does a direct fit already solve it?
Usage: modal run research/INV-02/modal_exploratory.py --what middle_step_dev"""
import time
from itertools import combinations_with_replacement
from math import comb

import numpy as np

import verifier as V

NOISE, MARGIN, MOST = .005, .05, 3000                                # error of the answers and largest error allowed, as shares of the range; terms of the fit at most
DEV = [(d, m, n) for d in (3, 6, 10) for m, n in ((3, 3), (5, 5), (8, 8))]     # inputs, operations of u, operations of g


def tree(rng, ops, leaves):
    if not ops:
        return leaves[rng.integers(len(leaves))]
    k = rng.integers(ops)
    return ("+-*"[rng.integers(3)], tree(rng, k, leaves), tree(rng, ops - 1 - k, leaves))


def inside(e, part):
    """How many times `part` is in e, and which inputs are outside it."""
    if e is part:
        return 1, set()
    if e[0] == "x":
        return 0, {e[1]}
    (n, a), (m, b) = inside(e[1], part), inside(e[2], part)
    return n + m, a | b


def expand(e, d):
    """The same function as a sum of products: {powers: coefficient}, exact."""
    if e[0] == "x":
        return {tuple(int(i == e[1]) for i in range(d)): 1}
    p, q, out = expand(e[1], d), expand(e[2], d), {}
    if e[0] == "*":
        for a, u in p.items():
            for b, v in q.items():
                k = tuple(i + j for i, j in zip(a, b))
                out[k] = out.get(k, 0) + u * v
    else:
        out = dict(p)
        for b, v in q.items():
            out[b] = out.get(b, 0) + (v if e[0] == "+" else -v)
    return {k: v for k, v in out.items() if v}


def function(rng, d, m, n):
    """y = g(x, u) with u = e(x), and g uses u together with some input of u. Not constant."""
    while True:
        u = tree(rng, m, [("x", i) for i in range(d)])
        y = tree(rng, n, [("x", i) for i in range(d)] + [u] * d)
        times, outside = inside(y, u)
        if times and (times > 1 or outside & inside(u, None)[1]) and any(map(any, expand(y, d))):
            return u, y


def basis(x, powers, degree):
    """Products of Legendre polynomials."""
    one = np.polynomial.legendre.legvander(x, degree)                 # inputs, variables, degree
    out = np.ones((len(x), len(powers)))
    for i in range(x.shape[1]):
        out *= one[:, i][:, powers[:, i]]
    return out


def fit(ask, d, rng, reach):
    """Least squares with more and more degree, from questions only. Stops when new answers are within half of the margin."""
    for degree in range(1, 60):
        if comb(d + degree, d) > MOST:
            return None
        powers = np.array([np.bincount(c, minlength=d + 1)[:d] for c in combinations_with_replacement(range(d + 1), degree)])
        x = rng.uniform(-1, 1, (4 * len(powers) + 2000, d))
        c = np.linalg.lstsq(basis(x, powers, degree), ask(x), rcond=None)[0]
        z = rng.uniform(-1, 1, (5000, d))
        if abs(basis(z, powers, degree) @ c - ask(z)).max() <= MARGIN * reach / 2 + 3 * NOISE * reach:
            return degree, powers, c


def run(job):
    d, m, n = job
    rng, rows = np.random.default_rng([d, m, n, 609]), []
    for i in range(10):
        u, y = function(rng, d, m, n)
        t = time.perf_counter()
        test = rng.uniform(-1, 1, (100000, d))
        true = V.values(y, test)
        reach = float(np.ptp(true))
        ask = lambda x: V.values(y, x) + NOISE * reach * rng.normal(size=len(x))
        r, terms = fit(ask, d, rng, reach), expand(y, d)
        row = dict(inputs=d, u=m, g=n, i=i, true_degree=max(map(sum, terms)), true_terms=len(terms), solved=False)
        if r:
            degree, powers, c = r
            e = max(float(abs(basis(q, powers, degree) @ c - v).max()) for q, v in zip(np.array_split(test, 50), np.array_split(true, 50))) / reach
            row |= dict(degree=degree, terms=len(powers), error=e, solved=e <= MARGIN)
        rows.append(row | dict(seconds=time.perf_counter() - t))
    return rows


def table(rows):
    for r in rows:
        ok = [q for q in r if q["solved"]]
        print(f"inputs {r[0]['inputs']:2d} u {r[0]['u']} g {r[0]['g']} | solved {len(ok)} of {len(r)} | seconds, longest {max(q['seconds'] for q in r):.1f} | true degree {sorted(q['true_degree'] for q in r)} | true terms {sorted(q['true_terms'] for q in r)} | degree used {sorted(q['degree'] for q in ok)}")
