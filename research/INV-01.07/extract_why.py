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


def by_hand(i):
    """Hand-built networks of `order`: error of the right set, of the best one and of y, for each layer. Why does the relative limit fail here?"""
    import order_limits as L
    truth, attempt = "ABC"[i % 3], 0
    net = O.build("base", i)[0]
    N = X.Net(net)
    a, b, c = (N.exprs.index(("x", j)) for j in range(3))
    names = [X.show(e) for e in N.exprs]
    pick = {k: tuple(names.index(q) for q in v) for k, v in {"A": ("a", "(b * sign(c))"), "B": ("sign(c)", "(a * b)"), "C": ("b", "(a * sign(c))"), "ab, c": ("c", "(a * b)")}.items()}
    clean = X.rms(N.y - O.target(N.test)) / N.range
    return dict(i=i, truth=truth, network_error=clean, layers=[{k: N.error(l, s) for k, s in pick.items()} | dict(y=N.error(l, [len(names)]), near5={k: N.error(l, s, k=5) for k, s in pick.items()}) for l in range(len(net) - 1)])


JOBS2 = [(c, i) for c, seeds in (("aab, aa first", (7000, 7001)), ("ab(a-b), b(a-b) first", range(7000, 7006)), ("trap: (a-b)s", (7000, 7001)), ("trap: ab(b+c)", range(7000, 7004))) for i in seeds]


def second(job):
    """After the second evaluation, layer 2: what is accepted, what does not know the true middle step, and the error when all that the network uses is given: a, b and c."""
    case, i = job
    net, l = X.joined(case, i), 1
    state, last = X.CASES[case]
    N = X.Net(net)
    N.own_error = X.rms(N.y - last(state(N.test))[:, 0]) / N.range
    n, ub, ut = len(N.exprs), state(N.bank), state(N.test)
    rebuilt = lambda b, t: X.rms(N.rest(l, N.h[l][X.neighbours(b, t, X.NEAR)].mean(1)) - N.y) / N.range
    sets = [(j,) for j in range(n)] + list(itertools.combinations(range(n), 2))
    exact = sorted((N.error(l, s), s) for s in sets if not N.final & set(s) and N.error(l, s, 5000, 200, 5) <= 4 * X.CLOSE)
    limit = min(X.CLOSE, max(N.own_error, X.TIMES * exact[0][0])) if exact else None
    good = [(e, s) for e, s in exact if e <= limit]
    show = lambda s: [X.show(N.exprs[j]) for j in s]
    knows = lambda s: bool(X.given(N.b[:, list(s)], N.t[:, list(s)], ub, ut).all())
    share = lambda s: (abs(N.b[X.neighbours(N.b[:, list(s)], N.t[:, list(s)], X.NEAR)][:, :, [0, 1, 2]].mean(1) - N.t[:, :3]) <= X.KNOWN * N.sd[:3]).mean(0).tolist()
    y = N.b[:20000, -1]
    return dict(case=case, i=i, own=N.own_error, limit=limit, error_truth=rebuilt(ub, ut), error_inputs=rebuilt(N.bank, N.test), good=len(good), best=[(e, show(s)) for e, s in good[:3]],
                blocking=[(e, show(s), share(s)) for e, s in good if not knows(s)][:6], full=[(e, show(s), share(s)) for e, s in good if all(N.known(s)[j] for j in N.used)][:3])
