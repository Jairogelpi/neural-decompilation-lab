"""INV-01.07, H4.6: why the evaluation of EXTRACT.md gave 0 of 50. Diagnosis after the result. See EXTRACT.md, section 9.
Usage: modal run research/INV-02/modal_exploratory.py --what extract_why"""
import itertools

import numpy as np

import extract as X
import order as O

JOBS = [(c, i) for c in X.CASES if not c.startswith("trap") for i in (6000, 6001)]


def run(job):
    """Layer 2: the sets that rebuild it, those that do not know the true middle step (they block it), and how linear the rest of the network is."""
    case, i = job
    net, l = X.joined(case, i), 1
    N = X.Net(net)
    n, state = len(N.exprs), X.CASES[case][0]
    ub, ut = state(N.bank), state(N.test)
    rebuilt = lambda b, t, k=X.NEAR: X.rms(N.rest(l, N.h[l][X.neighbours(b, t, k)].mean(1)) - N.y) / N.range
    sets = [(j,) for j in range(n)] + list(itertools.combinations(range(n), 2))
    good = sorted((e, s) for s in sets if not N.final & set(s) and N.error(l, s, 5000, 200, 5) <= 4 * X.CLOSE and (e := N.error(l, s)) <= X.CLOSE)
    knows = lambda s: bool(X.given(N.b[:, list(s)], N.t[:, list(s)], ub, ut).all())
    block = [(e, [X.show(N.exprs[j]) for j in s]) for e, s in good if not knows(s)]
    y, h = N.b[:20000, -1], np.hstack([N.h[l][:20000], np.ones((20000, 1))])
    left = lambda q: float(((q - h @ np.linalg.lstsq(h, q, rcond=None)[0]) ** 2).mean() / q.var())
    # the layer rebuilt from one other input with the same y, instead of the mean of 20
    one = X.neighbours(N.b[:, [n]], N.t[:, [n]], 2)[:, 1]
    spread = N.h[l][one] - N.h[l][X.neighbours(ub, ut, 2)[:, 1]]
    z = N.h[l][:1000]
    shift = X.rms(N.rest(l, z + spread) - N.rest(l, z)) / N.range                    # as the measure of H4: two inputs with the same y, seen from other inputs
    return dict(case=case, i=i, range=N.range, sd=float(y.std()), error_truth=rebuilt(ub, ut), error_y=N.error(l, [n]), y_not_linear=left(y), good=len(good), blocking=len(block), examples=block[:12],
                last=[(e, [X.show(N.exprs[j]) for j in s]) for e, s in good[:4]], shift_same_y=shift, network_error=X.rms(N.y - X.CASES[case][1](ut)[:, 0]) / N.range)
