"""INV-02, step 3: methods B, D and E (see STEP3.md). A program is the one of verifier.py: an expression or ("if", conditions, then, else)."""
import time

import numpy as np

import verifier as V

CONSTANTS, MAX_OPS, SCAN = (0.5, 1.0, 2.0), 3, 41


def library(d, ops, rng):
    """Expressions with at most `ops` operations, shortest first, without repeating functions."""
    probe = rng.uniform(-1, 1, (64, d))
    seen, levels = set(), [[]]

    def add(level, e, v):
        key = np.round(v, 9).tobytes()
        if key not in seen:
            seen.add(key)
            level.append((e, v))
    for e in [("x", i) for i in range(d)] + list(CONSTANTS):
        add(levels[0], e, V.values(e, probe) + 0.0)
    for n in range(1, ops + 1):
        levels.append([])
        for k in range(n):
            for a, u in levels[k]:
                for b, w in levels[n - 1 - k]:
                    add(levels[n], ("-", a, b), u - w + 0.0)
                    if k <= n - 1 - k:                             # + and * do not depend on the order
                        add(levels[n], ("+", a, b), u + w + 0.0)
                        add(levels[n], ("*", a, b), u * w + 0.0)
    return [(e, n) for n, level in enumerate(levels) for e, _ in level]


class Fits:
    """Which expression fails at which point, one bit each."""

    def __init__(self, exprs, x, y, eps):
        self.exprs, self.x = exprs, x
        self.bad = np.array([np.packbits(~(abs(V.values(e, x) - y) <= eps)) for e, _ in exprs])

    def first(self, mask):
        """Shortest expression without failures on the points of the mask."""
        ok = np.flatnonzero(~(self.bad & np.packbits(mask)).any(1))
        return int(ok[0]) if len(ok) else None

    def failures(self, q):
        return np.unpackbits(self.bad[q], count=len(self.x)).astype(bool)


def from_failures(f, lo, hi):
    """B and D. For each `else`, the box that holds its failures; the shortest `then` inside. Yields the best program, or nothing."""
    best = None
    for q, (other, n) in enumerate(f.exprs):
        if best and n >= best[0]:
            break
        bad = f.failures(q)
        a, b = f.x[bad].min(0), f.x[bad].max(0)
        if ((f.x >= a) & (f.x <= b)).all():
            continue
        p = f.first(((f.x >= a) & (f.x <= b)).all(1))
        if p is None or (best and n + f.exprs[p][1] >= best[0]):
            continue
        wrong, conds = f.failures(p), []
        a, b = a.copy(), b.copy()
        for i in range(f.x.shape[1]):                              # drop each side of the box if `then` allows it; if not, cut half way to its first failure
            for side, edge, end in ((">", a, lo[i]), ("<=", b, hi[i])):
                kept, edge[i] = edge[i], end
                hit = wrong & ((f.x >= a) & (f.x <= b)).all(1)
                if hit.any():
                    limit = f.x[hit, i].max() if side == ">" else f.x[hit, i].min()
                    edge[i] = kept
                    conds.append((i, side, float((kept + limit) / 2)))
        best = n + f.exprs[p][1], ("if", conds, f.exprs[p][0], other)
    return best and best[1]


def folds(net, lo, hi):
    """Thresholds on single inputs read from the first layer, and the midpoints between neighbours."""
    W, b = net[0]
    i = abs(W).argmax(0)
    w = W[i, np.arange(W.shape[1])]
    use = w != 0
    t = np.divide(-b, w, out=np.zeros_like(b), where=use)
    out = []
    for j in range(len(lo)):
        v = np.unique(t[use & (i == j) & (t > lo[j]) & (t < hi[j])])
        out += [(j, float(u)) for u in np.concatenate([v, (v[1:] + v[:-1]) / 2])]
    return out


def from_folds(candidates):
    def propose(f, lo, hi):
        best = None
        for i, t in candidates:
            above = f.x[:, i] > t
            p, q = f.first(above), f.first(~above)
            if p is not None and q is not None:
                size = f.exprs[p][1] + f.exprs[q][1]
                if best is None or size < best[0]:
                    best = size, ("if", [(i, ">", t)], f.exprs[p][0], f.exprs[q][0])
        return best and best[1]
    return propose


def sample(domain, n, rng):
    """Uniform points of a union of boxes."""
    lo, hi = (np.array([q[s] for q in domain], float) for s in (0, 1))
    size = (hi - lo).prod(1)
    k = rng.choice(len(domain), n, p=size / size.sum())
    return rng.uniform(lo[k], hi[k])


def value(prog, x):
    if not (isinstance(prog, tuple) and prog[0] == "if"):
        return V.values(prog, x)
    on = np.all([x[:, i] > t if op == ">" else x[:, i] <= t for i, op, t in prog[1]], 0)
    return np.where(on, V.values(prog[2], x), V.values(prog[3], x))


def discover(net, domain, eps, method, seed, seconds=120.0):
    """Returns the program (or None), the reason, the certificate and the costs."""
    start, rng = time.perf_counter(), np.random.default_rng([seed, 303])
    history = []                                                   # (seconds, answer, conditions of the program) of every verification
    left = lambda: seconds - (time.perf_counter() - start)
    lo, hi = np.min([q[0] for q in domain], 0).astype(float), np.max([q[1] for q in domain], 0).astype(float)
    ask = lambda x: V.output(net, x)
    x = sample(domain, 500, rng)
    y, asked, rounds, verifying = ask(x), 500, 0, 0.0
    if method == "B":
        X = sample(domain, 100000 - len(x), rng)
        Y = ask(X)
        asked += len(X)
    propose = from_folds(folds(net, lo, hi)) if method == "E" else from_failures
    answer = lambda prog, reason, cert=None: dict(program=prog, reason=reason, certificate=cert, seconds=time.perf_counter() - start, verifying=verifying, asked=asked, rounds=rounds, history=history)

    for ops in range(1, MAX_OPS + 1):
        exprs = library(len(lo), ops, np.random.default_rng(0))
        while left() > 0:
            f = Fits(exprs, x, y, eps)
            q = f.first(np.ones(len(x), bool))
            prog = exprs[q][0] if q is not None else propose(f, lo, hi)
            if prog is None:
                break                                              # nothing of this size fits: longer expressions
            rounds += 1
            if method == "B":
                gap = abs(value(prog, X) - Y)
                worst = np.argsort(-gap)[:20]
                new = X[worst[gap[worst] > eps]]
                if not len(new):
                    t = time.perf_counter()
                    cert = V.verify(net, prog, domain, eps, max(left(), 1.0))
                    verifying += time.perf_counter() - t
                    return answer(prog, cert["status"], cert)
            else:
                t = time.perf_counter()
                cert = V.verify(net, prog, domain, eps, max(left(), 1.0))
                verifying += time.perf_counter() - t
                history.append((time.perf_counter() - t, cert["status"], len(prog[1]) if isinstance(prog, tuple) and prog[0] == "if" else 0))
                if cert["status"] != "counterexample":
                    return answer(prog, cert["status"], cert)
                c = np.array(cert["x"], float)
                new = np.repeat(c[None], SCAN * len(c) + 1, 0)     # the point and a scan of each input through it, inside the domain
                for i in range(len(c)):
                    new[1 + SCAN * i:1 + SCAN * (i + 1), i] = np.linspace(lo[i], hi[i], SCAN)
                new = new[np.any([((new >= q[0]) & (new <= q[1])).all(1) for q in domain], 0)]
            x, y = np.vstack([x, new]), np.concatenate([y, ask(new)])
            asked += len(new)
        if left() <= 0:
            return answer(None, "time")
    return answer(None, "no program of this size")
