"""INV-02: certified bound of |N(x) - P(x)| over a domain, by branch and bound. Three answers: certified, counterexample, undetermined.

Network: list of (W, b) as in INV-01.07 (ReLU hidden layers, linear output, x @ W + b). It is certified as a function of real numbers with the stored weights.
Program: ("if", [(i, ">" or "<=", t), ...], then, else) or an expression: a number, ("x", i), ("+", e, e), ("-", e, e), ("*", e, e).
Domain: list of (lo, hi) boxes.

Bounds: backward linear relaxation of the network with optimised slopes and split constraints (the method of alpha,beta-CROWN), affine forms for the program,
and the maximum of the linear difference over the box.
Rounding: every float operation has an error of at most (terms) * 2^-53 * (sum of absolute values). Those sums are accumulated in `mag` and added to the bound,
multiplied by a constant that is proved to be enough. An error in a coefficient multiplies the true value of its unit, which is inside its bounds,
so the errors add up and do not propagate. Products that underflow have an absolute error instead; TINY covers it, for numbers within LARGEST. Proof: ROUNDING.md.
"""
import time
from fractions import Fraction

import numpy as np

U = 2.0 ** -53
TINY = 1e-100
LARGEST, LAYERS, WIDTH, OPS, DEGREE = 1e12, 10, 10000, 64, 13    # what the proof covers; `check` refuses the rest
PLAN = ((1, .02), (20, .08), (1, .3), (20, .6))    # (optimisation steps for the bounds of the hidden layers, share of the time). Each phase starts from scratch; the short ones avoid waiting for a phase that will not finish


# ---------------------------------------------------------------- programs

def cells(prog, lo, hi):
    """Boxes where the program is a single expression. The part x > t is closed at t, which can only enlarge the bound."""
    if not (isinstance(prog, tuple) and prog[0] == "if"):
        return [(lo, hi, prog)]
    _, conds, then, other = prog
    out = []
    for i, op, t in conds:
        above, below = (np.where(np.arange(len(lo)) == i, np.maximum(lo, t), lo), hi), (lo, np.where(np.arange(len(lo)) == i, np.minimum(hi, t), hi))
        has_above, has_below = hi[i] > t, lo[i] <= t
        (ok, has_ok), (no, has_no) = ((above, has_above), (below, has_below)) if op == ">" else ((below, has_below), (above, has_above))
        if has_no:
            out += cells(other, *no)
        if not has_ok:
            return out
        lo, hi = ok
    return out + cells(then, lo, hi)


def run(prog, x):
    """Value of the program at one point; exact if x holds Fractions."""
    if not isinstance(prog, tuple):
        return Fraction(prog) if isinstance(x[0], Fraction) else prog
    if prog[0] == "if":
        return run(prog[2] if all((x[i] > t) == (op == ">") for i, op, t in prog[1]) else prog[3], x)
    if prog[0] == "x":
        return x[prog[1]]
    a, b = run(prog[1], x), run(prog[2], x)
    return a + b if prog[0] == "+" else a - b if prog[0] == "-" else a * b


def values(expr, x):
    """Values of an expression without `if` at the points x (m, d)."""
    if not isinstance(expr, tuple):
        return np.full(len(x), float(expr))
    if expr[0] == "x":
        return x[:, expr[1]]
    a, b = values(expr[1], x), values(expr[2], x)
    return a + b if expr[0] == "+" else a - b if expr[0] == "-" else a * b


def affine(expr, xc, r):
    """Affine form over boxes: value = c + A.(x - xc) + e with |e| <= rad. Also what each input contributes to rad."""
    n, d = xc.shape
    if not isinstance(expr, tuple):
        return np.full(n, float(expr)), np.zeros((n, d)), np.zeros(n), np.zeros((n, d))
    if expr[0] == "x":
        A = np.zeros((n, d))
        A[:, expr[1]] = 1
        return xc[:, expr[1]].copy(), A, np.zeros(n), np.zeros((n, d))
    (c1, A1, e1, s1), (c2, A2, e2, s2) = affine(expr[1], xc, r), affine(expr[2], xc, r)
    g = 16 * (d + 10) * U
    if expr[0] in "+-":
        k = 1 if expr[0] == "+" else -1
        size = abs(c1) + abs(c2) + ((abs(A1) + abs(A2)) * r).sum(1)
        return c1 + k * c2, A1 + k * A2, (e1 + e2) * (1 + g) + g * size, s1 + s2
    R1, R2 = (abs(A1) * r).sum(1), (abs(A2) * r).sum(1)
    size = (abs(c1) + R1 + e1) * (abs(c2) + R2 + e2)
    rad = R1 * R2 + (abs(c1) + R1) * e2 + (abs(c2) + R2) * e1 + e1 * e2
    return (c1 * c2, c1[:, None] * A2 + c2[:, None] * A1, rad * (1 + g) + g * size,
            s1 * abs(c2)[:, None] + s2 * abs(c1)[:, None] + abs(A1) * r * R2[:, None] + abs(A2) * r * R1[:, None])


# ---------------------------------------------------------------- network

def output(net, x):
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
    return (x @ net[-1][0] + net[-1][1])[:, 0]


def exact_error(net, prog, x):
    """|N(x) - P(x)| in rational arithmetic."""
    x = [Fraction(float(v)) for v in x]
    h = x
    for k, (W, b) in enumerate(net):
        h = [Fraction(float(b[j])) + sum(h[i] * Fraction(float(W[i, j])) for i in np.flatnonzero(W[:, j])) for j in range(W.shape[1])]
        if k < len(net) - 1:
            h = [max(v, Fraction(0)) for v in h]
    return abs(h[0] - run(prog, x))


def upper(net, k, relax, sizes, C, alpha=None, beta=None):
    """Linear upper bound of C.y, with y the values of layer k before its ReLU: coefficients on x, constant, sum of absolute values, and C at each ReLU.

    alpha: slopes in [0, 1] of the lower bound of the undecided units. beta: signed multipliers of the units whose side was fixed by a split.
    Any such values give a valid bound."""
    const, mag, seen = np.zeros(C.shape[:2]), np.zeros(C.shape[:2]), [None] * k
    if beta is not None and len(beta) > k:                       # units of layer k itself with a fixed side
        size = abs(C) + abs(beta[k])
        C = C + beta[k]
    else:
        size = abs(C)
    for j in range(k, -1, -1):
        W, b = net[j]
        const = const + C @ b
        mag += size @ abs(b) + np.einsum("bmn,bn->bm", size @ abs(W).T, sizes[j])
        C = C @ W.T
        if j:
            up, shift, low, mixed, zsize = relax[j - 1]
            seen[j - 1] = C
            pos, neg = np.maximum(C, 0), np.minimum(C, 0)
            add = np.einsum("bmn,bn->bm", pos, shift)
            const = const + add
            low = low[:, None] if alpha is None else np.where(mixed[:, None], alpha[j - 1], low[:, None])
            extra = 0 if beta is None else beta[j - 1]
            mag += add + np.einsum("bmn,bn->bm", abs(C) + abs(extra), zsize)    # beta may cancel C, so its rounding is counted here
            C = pos * up[:, None] + neg * low + extra
            size = abs(C)
    return C, const, mag, seen


def optimise(net, k, relax, sizes, sides, C, box, g, steps, prog=None, tiny=TINY):
    """Certified upper bound of C.y over the box (minus the program, if given), improved by Adam on alpha and beta. Every step gives a valid bound; the best is kept."""
    xc, r, lo, hi, top = box
    c, Ap, rad = prog or (0.0, 0.0, 0.0)
    alpha = [np.repeat(q[2][:, None], C.shape[1], 1) for q in relax]
    beta = [np.zeros_like(a) for a in alpha] + ([np.zeros(C.shape)] if k < len(sides) and sides[k].any() else [])
    m1, m2 = [[np.zeros_like(a) for a in alpha + beta] for _ in range(2)]
    best, mean = np.full(C.shape[:2], np.inf), 0
    for step in range(1, steps + 1):
        A, const, mag, seen = upper(net, k, relax, sizes, C, alpha, beta)
        D = A - Ap
        mag = mag + np.einsum("bmn,bn->bm", abs(A) + abs(Ap), top + r) + abs(c) + rad + tiny
        best = np.minimum(best, np.einsum("bmn,bn->bm", A, xc) + const + c + np.einsum("bmn,bn->bm", abs(D), r) + rad + g * mag)
        x = np.where(D > 0, hi[:, None], lo[:, None])           # where the linear bound is reached; its average tends to the optimum of the relaxation
        if step > steps // 2:
            mean = mean + x / (steps - steps // 2)
        if step == steps or not alpha + beta:
            break
        if step == 1:                                           # the usual 0/1 slopes are kept as one candidate; the search starts from the middle
            for v in alpha:
                v[:] = 0.5
            continue
        h, da, db = x, [], []
        for q, (W, b) in enumerate(net[:k]):                    # the relaxed network at x gives the gradient for alpha and beta
            z = h @ W + b
            up, shift, _, mixed, _ = relax[q]
            neg = seen[q] < 0
            h = np.where(neg, np.where(mixed[:, None], alpha[q], up[:, None]) * z, up[:, None] * z + shift[:, None])
            da.append(np.where(neg & mixed[:, None], seen[q] * z, 0))
            db.append(z * (sides[q] != 0)[:, None])
        if len(beta) > k:
            db.append((h @ net[k][0] + net[k][1]) * (sides[k] != 0)[:, None])
        rate = 0.5 * 0.01 ** (step / steps)
        for q, (v, dv) in enumerate(zip(alpha + beta, da + db)):
            m1[q] += 0.2 * (dv - m1[q])
            m2[q] += 0.1 * (dv * dv - m2[q])
            move = rate * (m1[q] / (1 - 0.8 ** step)) / (np.sqrt(m2[q] / (1 - 0.9 ** step)) + 1e-12)
            if q < k:
                np.clip(v - move, 0, 1, out=v)
            else:
                s = sides[q - k][:, None]
                v -= move * (abs(seen[q - k] if q < 2 * k else C).max(2, keepdims=True) + 1e-3)
                v[:] = np.where(s > 0, np.maximum(v, 0), np.where(s < 0, np.minimum(v, 0), 0))
    return best, A, D, seen, x, mean


def bounds(net, expr, lo, hi, side, known, inner, steps=20):
    """For each region (a box, and a side of the ReLU for some units): certified upper bound of |N - P|, points to try, the best unit and input to split, and the bounds of the units.

    known: bounds (n, 2, units) of a larger region. They stay valid, and a unit already decided there is not computed again."""
    n, d = lo.shape
    xc = (lo + hi) / 2
    r = np.maximum(hi - xc, xc - lo) * (1 + 8 * U)
    top = np.maximum(abs(lo), abs(hi))
    box = xc, r, lo, hi, top
    g = 16 * sum(len(W) + W.shape[1] + 20 for W, _ in net) * U
    cuts = np.cumsum([0] + [W.shape[1] for W, _ in net[:-1]])
    sides = [side[:, a:b] for a, b in zip(cuts, cuts[1:])]
    relax, sizes, pre, empty, known = [], [top], [], np.zeros(n, bool), known.copy()
    for k, (W, b) in enumerate(net[:-1]):
        l, u = known[:, 0, cuts[k]:cuts[k + 1]], known[:, 1, cuts[k]:cuts[k + 1]]     # views: updated in place
        slope = np.zeros((n, W.shape[1], d))
        todo = np.flatnonzero(((l < 0) & (u > 0)).any(0))
        if len(todo):
            E = np.eye(W.shape[1])[todo]
            still = (sizes[k] @ (W != 0) == 0)[:, todo]          # every input of the unit is exactly 0: its value is b. TINY there would make decided units undecided
            ub, A, *_ = optimise(net, k, relax, sizes, sides, np.broadcast_to(np.vstack([E, -E]), (n, 2 * len(E), W.shape[1])), box, g, inner, tiny=np.where(np.hstack([still, still]), 0, TINY))
            value = np.concatenate([b[todo], -b[todo]])          # below it by more than TINY: the splits contradict each other and the region is empty. That must be kept
            ub = np.where(np.hstack([still, still]) & (ub >= value - TINY), np.maximum(ub, value), ub)
            u[:, todo], l[:, todo] = np.minimum(u[:, todo], ub[:, :len(E)]), np.maximum(l[:, todo], -ub[:, len(E):])
            slope[:, todo] = abs(A[:, :len(E)])
        zsize = np.maximum(abs(l), abs(u))
        empty |= ((sides[k] > 0) & (u < 0) | (sides[k] < 0) & (l > 0) | (l > u)).any(1)
        l[:] = np.where(sides[k] > 0, np.maximum(l, 0), l)
        u[:] = np.where(sides[k] < 0, np.minimum(u, 0), u)
        on, mixed = (l >= 0) & (sides[k] >= 0), (l < 0) & (u > 0)
        width = np.where(mixed, u - l, 1)
        up = np.where(on, 1.0, np.where(mixed, u / width, 0))
        shift = np.where(mixed, np.maximum(-l * up, u - u * up) + 8 * U * (abs(l) + abs(u)) + TINY, 0)
        relax.append((up, shift, np.where(on | mixed & (u > -l), 1.0, 0), mixed, zsize))
        sizes.append(np.maximum(u, 0))
        pre.append((slope, width, np.where(mixed, -l * u / width, 0)))
    c, Ap, rad, inp = affine(expr, xc, r)
    sign = np.array([[1.0], [-1.0]])
    best, _, D, seen, x, mean = optimise(net, len(net) - 1, relax, sizes, sides, np.broadcast_to(sign, (n, 2, 1)), box, g, steps,
                                         (-sign.T * c[:, None], sign * Ap[:, None], rad[:, None]))
    row, bad = np.arange(n), best.argmax(1)
    unit = np.hstack([abs(q[row, bad]) * p[2] for q, p in zip(seen, pre)])
    for q, (slope, width, gap) in zip(seen, pre):
        inp = inp + np.einsum("bn,bnd->bd", abs(q[row, bad]) * gap / width, slope) * r
    flat = inp.max(1) <= 0
    inp[flat] = (abs(D[row, bad]) * r + 1e-9 * r)[flat]
    return np.where(empty, -np.inf, best.max(1)), np.vstack([x[row, bad], mean[row, bad]]), unit, inp, known


def climb(f, x, lo, hi, step, rounds=40):
    """Coordinate search for a larger f from the points x, inside the boxes."""
    x, step, y = x.copy(), step.copy(), f(x)
    n, d = x.shape
    moves = np.vstack([np.eye(d), -np.eye(d)])
    for _ in range(rounds):
        z = np.clip(x[:, None] + moves * step[:, None], lo[:, None], hi[:, None])
        v = f(z.reshape(-1, d)).reshape(n, -1)
        i = v.argmax(1)
        better = v[np.arange(n), i] > y
        x[better], y[better] = z[better, i[better]], v[better, i[better]]
        step[~better] /= 2
    return x, y


def cost(expr, d):
    """(operations, degree) of an expression without `if`. Anything else is refused: it would be read as another program."""
    if type(expr) in (int, float, np.float64):
        if not abs(expr) <= LARGEST:
            raise ValueError(f"constant out of range: {expr}")
        return 0, 1
    if isinstance(expr, tuple) and len(expr) == 2 and expr[0] == "x" and isinstance(expr[1], (int, np.integer)) and 0 <= expr[1] < d:
        return 0, 1
    if not (isinstance(expr, tuple) and len(expr) == 3 and expr[0] in ("+", "-", "*")):
        raise ValueError(f"not an expression of the language: {expr!r}")
    (n1, d1), (n2, d2) = cost(expr[1], d), cost(expr[2], d)
    return n1 + n2 + 1, d1 + d2 if expr[0] == "*" else max(d1, d2)


def check(net, prog, domain):
    """Refuses what the proof of ROUNDING.md does not cover, and what is not a network, a program or a domain."""
    def need(ok, what):
        if not ok:
            raise ValueError(f"the verifier needs {what}")

    d = len(net[0][0])
    need(len(net) <= LAYERS, f"at most {LAYERS} layers")
    n = d
    for W, b in net:
        need(all(isinstance(q, np.ndarray) and q.dtype == np.float64 for q in (W, b)), "float64 weights")
        need(W.ndim == 2 and W.shape[0] == n and b.shape == W.shape[1:] and 0 < max(W.shape) <= WIDTH, f"layers that fit together, of width up to {WIDTH}")
        need((abs(W) <= LARGEST).all() and (abs(b) <= LARGEST).all(), f"finite weights up to {LARGEST:g}")
        n = W.shape[1]
    need(n == 1, "one output")
    need(len(domain) > 0, "a domain that is not empty")
    for box in domain:
        lo, hi = map(np.asarray, box)
        need(all(q.shape == (d,) and (q.dtype.kind == "i" or q.dtype == np.float64) and (abs(q) <= LARGEST).all() for q in (lo, hi)) and (lo <= hi).all(), f"boxes (lo, hi) of {d} numbers up to {LARGEST:g} with lo <= hi")

    def walk(p):
        if not (isinstance(p, tuple) and p and p[0] == "if"):
            ops, degree = cost(p, d)
            need(ops <= OPS and degree <= DEGREE, f"expressions of at most {OPS} operations and degree {DEGREE}")
            return
        need(len(p) == 4 and len(p[1]) > 0, "an `if` with conditions and two branches")
        for i, op, t in p[1]:
            need(isinstance(i, (int, np.integer)) and 0 <= i < d and op in (">", "<="), "conditions (input, '>' or '<=', threshold)")
            cost(t, d) if not isinstance(t, tuple) else need(False, "a number as threshold")
        walk(p[2]), walk(p[3])

    walk(prog)


def verify(net, prog, domain, eps, seconds=60.0):
    """Is |N - P| <= eps on the whole domain? certified, counterexample or undetermined."""
    check(net, prog, domain)
    start, regions, bound = time.perf_counter(), 0, np.inf
    for inner, share in PLAN:
        r = search(net, prog, domain, eps, seconds * share, inner)
        regions, bound = regions + r["boxes"], min(bound, r.get("bound", np.inf))
        if r["status"] != "undetermined":
            break
    else:
        r["bound"] = bound
    return {**r, "boxes": regions, "seconds": time.perf_counter() - start}


def search(net, prog, domain, eps, seconds, inner, batch=128):
    """Branch and bound. Splits the region with the worst bound, by a ReLU or by an input, whichever leaves less to prove."""
    start = time.perf_counter()
    units = sum(W.shape[1] for W, _ in net[:-1])
    groups = {}
    for lo, hi in domain:
        for a, b, e in cells(prog, np.asarray(lo, float), np.asarray(hi, float)):
            groups.setdefault(e, []).append((a, b))
    bound, boxes = 0.0, 0

    def answer(status, **more):
        return dict(status=status, boxes=boxes, seconds=time.perf_counter() - start, **more)

    todo = [(e, np.array([a for a, _ in v]), np.array([b for _, b in v])) for e, v in groups.items()]
    for q, (expr, lo, hi) in enumerate(todo):
        gap = lambda x: abs(output(net, x) - values(expr, x))
        side = np.zeros((len(lo), units), np.int8)
        old = np.full(len(lo), np.inf)
        known = np.tile(np.array([[-np.inf], [np.inf]]), (len(lo), 1, units))
        pool = None                                              # regions still open: lo, hi, side, bound, unit to split (-1: none), input to split, bounds of the units
        while True:
            ub, x, unit, inp, known = bounds(net, expr, lo, hi, side, known, inner)
            boxes += len(lo)
            ub = np.minimum(ub, old)
            y = gap(x)
            near = np.argsort(-y)[:4]
            k = near % len(lo)
            near, y = climb(gap, x[near], lo[k], hi[k], (hi[k] - lo[k]) / 4)
            inside = near + 1e-6 * ((lo[k] + hi[k]) / 2 - near)   # on the edge of an `if` the program may take the other branch
            for i in np.argsort(-y):
                for x in (near[i], inside[i]) if y[i] > eps else ():
                    if (true := exact_error(net, prog, x)) > Fraction(eps):
                        return answer("counterexample", x=x.tolist(), error=float(true))
            new = [lo, hi, side, ub, np.where(unit.max(1) > 0, unit.argmax(1), -1), inp.argmax(1), known]
            if pool is not None:                                 # the four children of each region: two by a unit, two by an input
                n = len(ub) // 4
                part = np.maximum(ub, eps).reshape(4, n)
                by_unit = has & (part[0] + part[1] < part[2] + part[3])
                keep = np.concatenate([by_unit, by_unit, ~by_unit, ~by_unit])
                new = [v[keep] for v in new]
            done = new[3] <= eps
            bound = max([bound] + new[3][done].tolist())
            new = [v[~done] for v in new]
            pool = new if pool is None else [np.concatenate([a, b]) for a, b in zip(pool, new)]
            if not len(pool[3]):
                break
            if time.perf_counter() - start > seconds:
                return answer("undetermined", bound=float("inf") if q + 1 < len(todo) else float(max(bound, pool[3].max())))
            pick = np.argsort(-pool[3])[:batch]
            lo, hi, side, old, u, i, known = [v[pick] for v in pool]
            pool = [np.delete(v, pick, 0) for v in pool]
            row, has = np.arange(len(lo)), u >= 0
            on, off = side.copy(), side.copy()
            on[row[has], u[has]], off[row[has], u[has]] = 1, -1
            mid = (lo[row, i] + hi[row, i]) / 2
            left, right = hi.copy(), lo.copy()
            left[row, i], right[row, i] = mid, mid
            lo, hi = np.vstack([lo, lo, lo, right]), np.vstack([hi, hi, left, hi])
            side, old, known = np.vstack([on, off, side, side]), np.tile(old, 4), np.tile(known, (4, 1, 1))
    return answer("certified", bound=bound)
