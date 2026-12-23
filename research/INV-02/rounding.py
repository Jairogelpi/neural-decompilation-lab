"""INV-02: how much of the rounding margin is really used (see ROUNDING.md). Usage: modal run research/INV-02/modal_exploratory.py --what rounding

Without undecided ReLUs and with a program of degree 1, the bound has no looseness: it is the largest error over the box, plus the margin.
That error is computed here in exact arithmetic, at the corner where it is reached."""
from fractions import Fraction as Q

import numpy as np

import verifier as V


def case(rng):
    """A network whose two halves almost cancel (the worst case for rounding), a small box and a program of degree 1."""
    d, m, scale = int(rng.integers(1, 11)), int(rng.integers(2, 33)), 10.0 ** rng.integers(0, 7)
    W1, b1, W2, b2, out = rng.normal(size=(d, m)), rng.normal(size=m), rng.normal(size=(2 * m, m)), rng.normal(size=m), rng.normal(size=(m // 2, 1)) * scale
    W2[m:] = -W2[:m] + rng.normal(size=(m, m)) * 1e-9
    W2[:, m // 2:2 * (m // 2)] = W2[:, :m // 2] * (1 + 1e-12)
    b2[m // 2:2 * (m // 2)] = b2[:m // 2]
    W3 = np.vstack([out, -out, np.zeros((m % 2, 1))])
    net = [(np.hstack([W1, W1 * (1 + 1e-10)]), np.hstack([b1, b1])), (W2 * scale, b2), (W3, rng.normal(size=1))]
    x = rng.uniform(-1, 1, d)
    r = 10.0 ** rng.uniform(-9, -6)
    prog = ("+", ("*", float(rng.normal()), ("x", 0)), ("-", ("x", d - 1), float(rng.normal())))
    return net, prog, x - r, x + r


def exact(net, prog, lo, hi):
    """Largest |N - P| over the box, or None if some ReLU changes side in it. Exact."""
    lo, hi = [Q(float(v)) for v in lo], [Q(float(v)) for v in hi]
    A, c = [[Q(int(i == j)) for j in range(len(lo))] for i in range(len(lo))], [Q(0)] * len(lo)      # value i = c[i] + A[i].x
    ends = lambda a, k: (k + sum(v * (l if v > 0 else h) for v, l, h in zip(a, lo, hi)), k + sum(v * (h if v > 0 else l) for v, l, h in zip(a, lo, hi)))
    for k, (W, b) in enumerate(net):
        W = [[Q(float(v)) for v in row] for row in W]
        A, c = ([[sum(W[i][j] * A[i][q] for i in range(len(W))) for q in range(len(lo))] for j in range(len(b))],
                [Q(float(b[j])) + sum(W[i][j] * c[i] for i in range(len(W))) for j in range(len(b))])
        if k < len(net) - 1:
            for j in range(len(b)):
                l, h = ends(A[j], c[j])
                if l < 0 < h:
                    return None
                if h <= 0:
                    A[j], c[j] = [Q(0)] * len(lo), Q(0)
    zero = [Q(0)] * len(lo)
    p0 = V.run(prog, zero)
    slope = [V.run(prog, [Q(int(i == j)) for j in range(len(lo))]) - p0 for i in range(len(lo))]
    l, h = ends([a - s for a, s in zip(A[0], slope)], c[0] - p0)
    return max(-l, h)


def bound(net, prog, lo, hi, inner):
    n = sum(W.shape[1] for W, _ in net[:-1])
    return float(V.bounds(net, prog, lo[None], hi[None], np.zeros((1, n), np.int8), np.tile(np.array([[-np.inf], [np.inf]]), (1, 1, n)), inner)[0][0])


def run(seed, cases=20):
    rng, unit, share, skipped, below, wrong, lost = np.random.default_rng([seed, 606]), V.U, [], 0, 0, 0, 0
    while len(share) + lost < cases:
        net, prog, lo, hi = case(rng)
        true = exact(net, prog, lo, hi)
        if true is None:
            skipped += 1
            continue
        safe = min(bound(net, prog, lo, hi, i) for i in {i for i, _ in V.PLAN})
        try:
            V.U = 0.0                                               # the same bound without any margin
            raw = min(bound(net, prog, lo, hi, i) for i in {i for i, _ in V.PLAN})
        finally:
            V.U = unit
        wrong += not Q(true) <= safe                                # with the margin: must never happen
        if not np.isfinite([raw, safe]).all():
            lost += 1                                               # without margin a region may look empty (-inf), which is also a wrong answer
            below += raw < true
            continue
        share.append(float((true - Q(raw)) / (Q(safe) - Q(raw))))   # 1 would be a wrong bound; negative: the rounding was on the safe side
        below += Q(raw) < true
    return dict(seed=seed, cases=cases, skipped=skipped, wrong_with_margin=int(wrong), not_finite=lost, wrong_without_margin=int(below), largest_share=max(share), smallest_share=min(share))
