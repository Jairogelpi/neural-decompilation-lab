"""INV-03 (theory/COMMON.md): the small program inside any smooth network, and its proof by a finite number of runs (enough.py).
What all networks share is not how they are made, but what they have to remember: the part of the memory that changes later answers. It is found by balancing (Moore 1981), from runs. A program of so few numbers is fitted, and proved for every input in [-1, 1] and every length from its input number b on.
Usage: python lens.py '{"nets": "sealed_eval", "first": 0, "last": 1}'"""
import json
import sys
import time

import numpy as np
from scipy.optimize import minimize

import decompile as D
from enough import SAFE, Jet, Near, Tube, cheb, code, enough, length, lengths, nodes, peak, poly, table, value
from gates import full
from kinds import law_step, network

DEGREE = {1: 14, 2: 12, 3: 9, 4: 7, 5: 5}


def exponents(d, degree):
    rows = np.stack(np.meshgrid(*[np.arange(degree + 1)] * d, indexing="ij"), -1).reshape(-1, d)
    rows = rows[rows.sum(1) <= degree]
    return rows[np.argsort(rows.sum(1), kind="stable")]


def fitted(d, degree, z, y, force=1e-6):
    """A polynomial y(z) by least squares that prefers small numbers, more so in high degrees. As a table (rows, exponents of each variable)."""
    rows = exponents(d, degree)
    T = [cheb(np.clip(z[v], -1, 1), degree + 1) for v in range(d)]
    F = np.prod([T[v][rows[:, v]] for v in range(d)], 0)
    n = F.shape[1]
    A = F @ F.T / n + force * np.diag(4. ** np.maximum(rows.sum(1) - 1, 0) * (rows.sum(1) > 0)) + 1e-12 * np.eye(len(rows))
    C = np.zeros((len(y),) + (degree + 1,) * d)
    C[(slice(None),) + tuple(rows.T)] = np.linalg.solve(A, F @ y.T / n).T
    return C


def at(C, z):
    """A table at points z (variables, points)."""
    if C.ndim == 1:
        return np.repeat(C[:, None], np.shape(z)[1], 1)
    out = np.tensordot(C, cheb(z[-1], C.shape[-1]), (C.ndim - 1, 0))          # (rows, .., points)
    for v in range(C.ndim - 3, -1, -1):
        out = np.einsum("...kp,kp->...p", out, cheb(z[v], out.shape[-2]))
    return out


def pushes(rng, *shape):
    return rng.uniform(-1.5, 1.5, shape).clip(-1, 1)


def slope(step, h, x):
    """How the next memory moves with each number of the memory: (points, next, before). Exact to rounding: a step into the complex numbers."""
    return np.stack([step(h + 1e-30j * e[:, None], x).imag / 1e-30 for e in np.eye(len(h))], 1).transpose(2, 0, 1)


def matters(step, first, c, wide=1, many=16000, long=30, ahead=10, slope=slope):
    """Real memories, and the directions of the memory ordered by what they do to the next answers, in the size that the memories really have. Also that size: it does not change if the memory is written in other coordinates."""
    rng, m = np.random.default_rng(0), len(first)
    h = np.repeat(first[:, None], many, 1)
    for t in range(long):
        h = step(h, pushes(rng, wide, many))
    x, g = pushes(rng, ahead, wide, 2000), h[:, :2000]
    J, W = np.repeat(np.eye(m)[None], 2000, 0), 0.
    for t in range(ahead):
        J, g = slope(step, g, x[t]) @ J, step(g, x[t])
        a = np.einsum("oa,nab->nob", np.atleast_2d(c), J)
        W = W + np.einsum("noa,nob->ab", a, a) / 2000
    L = np.linalg.cholesky(np.cov(h) + 1e-10 * np.eye(m))
    w, U = np.linalg.eigh(L.T @ W @ L)
    order = np.argsort(-w)
    return h, np.linalg.solve(L.T, U[:, order]).T, np.sqrt(np.maximum(w[order], 0))


def program(step, h, V, force, wide=1, many=20000, cut=1e-3):
    """z' = law(z, x) for the numbers z = V h, and lift: a memory for each z. Fitted in all the box. None if the program does not stay in its box."""
    rng, d = np.random.default_rng(1), len(V)
    c = (h.max(1) + h.min(1)) / 2
    k, turned = abs(V @ (h - c[:, None])).max(1) * 1.01, d == 1
    for _ in range(20):
        see = lambda h: V @ (h - c[:, None]) / k[:, None]
        lift = fitted(d, DEGREE[d], see(h), h, force)
        z, x = pushes(rng, d, many), pushes(rng, wide, many)
        law = fitted(d + wide, DEGREE[d + wide], np.vstack([z, x]), see(step(at(lift, z), x)))
        law[abs(law) < cut] = 0.                                             # so that it can be read; the proof is of what is left
        if not turned:                                                       # in its own directions each number only forgets, and the box is easier to keep
            turned, A = True, np.array([law[(slice(None),) + tuple(int(v == q) for q in range(d + wide))] for v in range(d)]).T
            w, U = np.linalg.eig(A)
            if abs(w.imag).max() < 1e-6 and np.linalg.cond(U) < 20:
                V = np.linalg.solve(U.real, V / k[:, None])
                k = abs(V @ (h - c[:, None])).max(1) * 1.01
                continue
        top = np.array([lengths(law[i:i + 1], 1e-4, lambda v: abs(v[0]), 12)[0] for i in range(d)])
        if top.max() <= 1:
            return law, lift
        k = k * np.maximum(top * 1.005, 1)
    return None


def trimmed(C, least):
    """Without the last degrees that add up to less than `least`."""
    size = np.linalg.norm(C, axis=0)
    for j in range(size.ndim):
        s = np.cumsum(np.moveaxis(size, j, 0).reshape(size.shape[j], -1).sum(1)[::-1])[::-1]
        n = max(1, int((s > least / size.ndim).sum()))
        C, size = np.moveaxis(np.moveaxis(C, j + 1, 0)[:n], 0, j + 1), np.moveaxis(np.moveaxis(size, j, 0)[:n], 0, j)
    return C


def extend(step, lens, last, least):
    """The lens one input later, as a polynomial. Only a proposal: the proof measures how far it is."""
    M = [min(2 * n + 2, 20) for n in lens.shape[1:]] + [last]
    H = value(lens, [cheb(nodes(n), k) for n, k in zip(M, lens.shape[1:])])
    m = len(H)
    out = step(np.repeat(H.reshape(m, -1), last, 1), np.tile(nodes(last), H[0].size)[None])
    return trimmed(table(out.reshape([m] + M)), least)


def second(step, h, x, B, eps=1e-4):
    """The second slope of a step in the directions B: (points, next, i, j)."""
    m = len(h)
    out = np.zeros((h.shape[1], m, m, m))
    for i in range(m):
        for j in range(m):
            up, down = (step(h + eps * s * B[:, j:j + 1] + 1e-30j * B[:, i:i + 1], x).imag / 1e-30 for s in (1, -1))
            out[:, :, i, j] = ((up - down) / (2 * eps)).T
    return out


def bent(S):
    """At most the length of S[y, y] for |y| = 1, for each point."""
    S = S.reshape(len(S), S.shape[1], -1)
    return np.sqrt(np.linalg.eigvalsh(S @ S.transpose(0, 2, 1))[:, -1].clip(0))


def metric(R, J, S, c):
    """The norm |e| = |L' e| in which the rest ends smallest, for the answer c. From samples of the miss, the slope and the second slope; the proof measures it."""
    m = len(R)
    il = np.tril_indices(m)

    def low(q):
        L = np.zeros((m, m))
        L[il] = q
        L[np.arange(m), np.arange(m)] = np.exp(np.diag(L))
        return L
    soft = lambda v: np.exp(np.log(np.mean((v / v.max()) ** 24)) / 24) * v.max()

    def loss(q, part):
        L = low(q)
        L = L * np.linalg.norm(np.linalg.solve(L, c))                        # so that the answer moves at most |e|
        B = np.linalg.inv(L.T)
        turned = L.T @ J @ B
        a, b = 1.2 * soft(np.linalg.norm(L.T @ R, axis=0)) + 1e-3, 1.05 * soft(np.sqrt(np.linalg.eigvalsh(turned @ turned.transpose(0, 2, 1))[:, -1])) + .015  # what the proof adds to what is seen
        if b > .95:
            return 10 + 20 * b
        k = soft(bent(np.einsum('ea,nabc,bi,cj->neij', L.T, S, B, B, optimize=True))) / 1.7 * part
        room = (1 - b) ** 2 - 4 * k * a
        return np.log(2 * a / (1 - b + np.sqrt(room))) if room > 0 else 3 + np.log1p(-room / (1 - b) ** 2) * .5
    q = np.zeros(len(il[0]))
    for part in (.01, .1, 1, 1):
        q = minimize(loss, q, args=(part,), method="BFGS", options=dict(maxiter=20)).x
    L = low(q)
    return L * np.linalg.norm(np.linalg.solve(L, c)), float(np.exp(loss(q, 1)))


def seen(step, c, law, lens, many=1500):
    """From samples: the miss, the norm in which the rest is small, and how large the rest would be if the samples were all."""
    rng, d, q = np.random.default_rng(2), len(law), lens.ndim
    u = np.where(rng.random((q, many)) < .3, np.sign(pushes(rng, q, many)), pushes(rng, q, many))
    H = at(lens, u[:-1])
    R = step(H, u[-1:]) - at(lens, np.vstack([at(law, u[:d + 1]), u[d + 1:]]))
    return (R, u) + metric(R[:, :400], slope(step, H[:, :150], u[-1:, :150]), second(step, H[:, :40], u[-1:, :40], np.eye(len(c))), c)


def tools(law, said):
    """`largest`, that counts its runs in said, and `play`: the program on quantities."""
    d = len(law)

    def largest(f, M, least, norm, most=5e6, fine=10, each=None, cuts=4):
        """At most the length of the vector f of as many variables as M, in all their box, and the largest one seen at the nodes. With a list of (norm, rows), a bound for each one of those parts of the vector.
        With a list of functions, and of nodes to begin with for each, of their sum: each one has its own nodes, because one may need them in some variables and another in others.
        If more than `most` points are needed, the box is cut in two halves by the variable that needs most, up to `cuts` times. each: called with the variables of each part, when it is done."""
        got, last = once(f, M, least, norm, most, fine, each)
        if cuts == 0 or len(last) > 5 or np.max(got[0]) < np.inf:
            return got
        j = int(np.argmax(last))

        def half(g, side):
            return lambda v: g(v[:j] + [v[j] * .5 + .5 * side] + v[j + 1:])
        sides = []
        for side in (-1., 1.):
            sides.append(largest([half(g, side) for g in f] if isinstance(f, list) else half(f, side), M, least, norm, most, fine, each and half(each, side), cuts - 1))
            if np.max(sides[-1][0]) == np.inf:
                return sides[-1]
        return [max(q) for q in zip(*[s[0] for s in sides])] if isinstance(norm, list) else max(s[0] for s in sides), max(s[1] for s in sides)

    def once(f, M, least, norm, most, fine, each):
        last = [list(M)]

        def at_grid(M, f=f):
            last[0] = list(M)
            F = f([Near.variable(M, j) for j in range(len(M))])
            e = F.e.reshape(-1, len(M))
            return F, np.max([np.linalg.norm(e[p], axis=0) for _, p in norm], 0) if isinstance(norm, list) else np.linalg.norm(e, axis=0)
        if isinstance(f, list):
            found = []
            for g, N in zip(f, M):
                found.append(enough(lambda M: at_grid(M, g), N, .4 * least, most))
                if found[-1] is None:
                    return ([np.inf] * len(norm), np.inf), last[0]
            said["runs"] += sum(q[2] for q in found)
            few = [trimmed(table(q[0].V), .1 * least) for q in found]
            C = np.zeros(np.max([q.shape for q in few], 0))
            for q in few:
                C[tuple(map(slice, q.shape))] += q
            far = sum(q[1] for q in found) + .1 * least * len(f)
            return ([float(peak(C[p], least / 4, q)[0] + far) for q, p in norm], 0.), last[0]
        found = enough(at_grid, M, least, most)
        if found is None:
            return (([np.inf] * len(norm) if isinstance(norm, list) else np.inf), np.inf), last[0]
        F, far, runs = found
        if each:
            each([Near.variable(last[0], j) for j in range(len(M))])
        said["runs"] += runs
        V = F.V.reshape((-1,) + F.V.shape[-len(M):])
        if isinstance(norm, list):
            C = table(V)
            return ([float((peak(C[p], least / 2, q)[0] if len(M) > 3 else lengths(C[p], least / 2, q, fine)[0]) + far) for q, p in norm], 0.), last[0]
        top = peak(table(V), least / 2, norm)[0] if len(M) > 3 else lengths(table(V), least / 2, norm, fine)[0]
        return (float(top + far), float(norm(V.reshape(len(V), -1)).max())), last[0]

    def play(z, x):
        for v in x:
            z = poly(law, z + [v])
            z = [z[i:i + 1] for i in range(d)]
        return z
    return largest, play


def begin(law, lens, region=None):
    """Nodes to begin with, for z and the inputs of the lens. The first numbers of a region also bend the later ones."""
    return [max(min(n + 1, 14), law.shape[j + 1] if j <= len(law) else 0, 12 if region and j < len(law) - 1 else 0) for j, n in enumerate(lens.shape[1:])]


def between(stages, lens, B, put, d):
    """After each stage but the last: the memory, and how it moves with the rest y before the step (memory = lens + B y), as polynomials of all the variables. Only proposals: what they miss is proved."""
    M = [min(n + 3, 14) + (4 if put and j < d - 1 else 0) for j, n in enumerate(lens.shape[1:])] + [14]
    v = [q.ravel() for q in np.meshgrid(*map(nodes, M), indexing="ij")]
    x = v[-1][None]
    h = at(lens, np.vstack(put(v)[:-1] if put else v[:-1]))
    moves, out = np.repeat(B[:, :, None], h.shape[1], 2), []
    for f in stages[:-1]:
        moves = np.stack([f(h + 1e-30j * moves[:, i], x).imag / 1e-30 for i in range(len(B.T))], 1)
        h = f(h, x)
        out.append([trimmed(table(q.reshape([-1] + M)), 1e-4 * np.sqrt(len(h))) for q in (h, moves)])
    return out


def norms(stages, lens, u, L):
    """A norm after each stage in which the later ones do not make a rest much larger, from the last one backwards."""
    h, x, slopes = at(lens, u[:-1])[:, :300], u[-1:, :300], []
    for f in stages:
        slopes.append(slope(f, h, x))
        h = f(h, x)
    out = [L]
    for J in slopes[:0:-1]:
        J, w = out[0].T @ J, np.ones(len(J))
        for _ in range(30):                                                  # the points where it grows most count more
            Q = np.einsum("n,nka,nkb->ab", w / w.sum(), J, J)
            P = np.linalg.cholesky(Q + 1e-3 * np.trace(Q) / len(Q) * np.eye(len(Q)))
            w = w * np.linalg.norm(J @ np.linalg.inv(P.T), 2, (1, 2)) ** 2
        out.insert(0, P)
    return [L] + out


def spectral(rows):
    return lambda v: np.sqrt(np.linalg.eigvalsh(np.einsum("iap,jap->pij", *[v.reshape(rows, -1, v.shape[-1])] * 2))[:, -1].clip(0))


def through(stages, law, lens, u, L, said, region=None, share=.5):
    """`holds` for a step made of stages, as the layers of a deep network. After each stage: memory = P(v) + A(v) y + g, with y the rest before the step, and |g| <= share |y| in the norm of the stage. A, what all the stages before do to y at the same point, is carried whole; only the small g, of what is missed and bent, goes through norms. Each stage is looked at alone, so the bounds are added and not multiplied."""
    d, (largest, play), put, last = len(law), tools(law, said), region.put if region else lambda v: v, len(stages) - 1
    Ls, start = norms(stages, lens, u, L), begin(law, lens, region)
    mids = between(stages, lens, np.linalg.inv(L.T), region and region.put, d)
    m, own = len(L), np.geomspace(1e-4, 1.4, 160)
    g, sure = 0. * own, np.ones(len(own), bool)                              # sure: the sizes of y for which |g| <= share |y| after all the stages so far
    R = step_miss(stages, law, lens, u)
    close = max(1e-3, .35 * length(L.T @ R).max()) / len(stages)
    for name in ("miss", "stretch", "bend"):
        said[name] = []
    for s, f in enumerate(stages):
        T, B, few = Ls[s + 1].T, np.linalg.inv(Ls[s].T), [min(q, 8 if region is None or j else 12) for j, q in enumerate(start)] + [8]
        before = (lambda v: poly(lens, put(v)[:-1])) if s == 0 else lambda v, P=mids[s - 1][0]: poly(P, v)

        def after(v):
            if s < last:
                return poly(mids[s][0], v)
            v = put(v)
            return poly(lens, play(v[:d], v[d:d + 1]) + v[d + 1:])

        def matrix(C, v):
            q = poly(C, v)
            return Near(q.V.reshape((-1, m) + q.V.shape[1:]), q.e.reshape(-1, m, q.q))

        def turns(v):
            """A before the stage, and next to it the directions of g."""
            M = v[0].V.shape[-len(v):]
            return Near.constant(B, M) if s == 0 else beside(matrix(mids[s - 1][1], v), Near.constant(share * B, M))
        n = m if s == 0 else m + len(B)
        own_nodes = start[:d + 1] + list(lens.shape[d + 1:]) if s == last else list(mids[s][0].shape[1:])
        (miss,), _ = largest([lambda v: T @ f(before(v), v[-1]), lambda v: -(T @ after(v))], [start + [10], own_nodes], close, [(length, slice(None))], most=1e7)
        said["miss"].append(round(miss, 5))
        if not np.isfinite(miss):
            return said.update(why="miss")

        def moved(part):
            def go(v):
                """How the stage moves the memory: with y, less what A says after it (part 0), or with g (part 1)."""
                D = turns(v)
                D = Near(D.V[:, :m], D.e[:, :m]) if part == 0 else Near(D.V[:, m:], D.e[:, m:])
                J = f(Jet(before(v), Jet(D)), Jet(v[-1])).d.f
                return T @ (J if part or s == last else J - matrix(mids[s][1], v))
            return go
        turn, a = largest(moved(0), few, .02 if s == last else .008, spectral(len(T)), 5e6)
        grow, _ = largest(moved(1), few, .05, spectral(len(T)), 3e6) if s else (0., 0.)
        said["stretch"].append((round(turn, 4), round(a, 4), round(grow / share, 4)))
        if not np.isfinite(turn + grow):
            return said.update(why="stretch")
        size, left, far = np.sqrt(2 if s else 1) * own, [], []                # |(y, g / share)|

        def second(v):
            M = v[0].V.shape[-len(v):]
            h = Jet(before(v), Jet(turns(v), Jet(Near.constant(np.zeros((len(B), n, n)), M))))
            out = T @ f(Tube(h, np.zeros((len(B), len(own))), size), Tube(Jet(v[-1]), np.zeros((1, len(own))), size))
            left.append(length(out.left))
            return out.j.d.d.f
        bend, a = largest(second, [min(q, 6) for q in few], .15, spectral(len(T)), 6e8 / len(T) / n ** 2, each=lambda v: far.append(left[-1]))
        said["bend"].append((round(bend, 2), round(a, 2)))
        if not np.isfinite(bend):
            return said.update(why="bend")
        g = (miss + turn * own + grow / share * g + bend / 2 * (own ** 2 + (g / share) ** 2) + np.max(far, 0)) * SAFE
        if s < last:
            sure &= g <= share * own
    room = own[sure & (g <= own)]
    if not len(room):
        return said.update(why="rest")
    said["rest"] = round(float(room[0]), 4), round(float(room[-1]), 4)
    return float(room[0]), float(room[-1])


def beside(a, b):
    return Near(np.concatenate([np.broadcast_to(q.V, q.V.shape) for q in (a, b)], 1), np.concatenate([a.e, b.e], 1))


def step_miss(stages, law, lens, u):
    """At samples: how far the lens is from the step."""
    d, h = len(law), at(lens, u[:-1])
    for f in stages:
        h = f(h, u[-1:])
    return h - at(lens, np.vstack([at(law, u[:d + 1]), u[d + 1:]]))


def holds(step, law, lens, u, L, said, region=None, low=None):
    """The smallest and the largest rest that stay for ever: |rest| <= r now gives |rest| <= r after one more input. None if there is none, and said tells why.
    low: the lens of one input less. The slopes are then looked at around it, with one variable less, and how far it is from the lens is proved too (near)."""
    d, m, (largest, play), put = len(law), len(L), tools(law, said), region.put if region else lambda v: v
    B = np.linalg.inv(L.T)                                                   # memory = lens + B y, |y| = |e|
    if not region.stays(law) if region else max(lengths(law[i:i + 1], 1e-4, lambda v: abs(v[0]), 12)[0] for i in range(d)) > 1 + 1e-9:
        return said.update(why="the program leaves its box")
    if hasattr(step, "stages"):
        return through(step.stages, law, lens, u, L, said, region)

    def missed(v):
        v = put(v)
        return L.T @ (step(poly(lens, v[:-1]), v[-1]) - poly(lens, play(v[:d], v[d:d + 1]) + v[d + 1:]))
    start, near = begin(law, lens, region), 0.
    R = step_miss([step], law, lens, u)
    miss, a = largest(missed, start + [10], max(1e-3, (.1 if region is None else .25) * length(L.T @ R).max()), length)
    said["miss"] = round(miss, 5), round(a, 5)
    if not miss < 1:
        return said.update(why="miss")
    if low is not None:
        def apart(v):
            v = put(v)
            return L.T @ (poly(lens, v) - poly(low, play(v[:d], v[d:d + 1]) + v[d + 1:]))
        near = largest(apart, start, max(2e-3, .1 * miss), length)[0]
        said["near"] = round(near, 4)
        if not near < 1:
            return said.update(why="near")
    centre = lens if low is None else low
    few = [min(q, 8 if region is None or j else 12) for j, q in enumerate(begin(law, centre, region))] + [6]

    def slope1(v):
        """How L' memory moves with the rest, in the norm."""
        v = put(v)
        h, M = poly(centre, v[:-1]), v[-1].V.shape[-len(v):]
        some = [L.T @ step(Jet(h, Jet(Near.constant(B[:, i:i + 2], M))), Jet(v[-1])).d.f for i in range(0, m, 2)]    # two directions at a time
        return Near(np.concatenate([q.V for q in some], 1), np.concatenate([q.e for q in some], 1))
    stretch, a = largest(slope1, few, .02, spectral(m), 4e5 if region is None else 1.5e6, 12)
    said["stretch"] = round(stretch, 4), round(a, 4)
    if not stretch < 1:
        return said.update(why="stretch")
    own = np.geomspace(max(miss, 1e-4), 1.4, 120)
    rests, left, third = np.r_[near, own + near], [], 0.                     # of two memories, at near and at near + own from the same point

    def later(order):
        def f(v):
            """The second slope (and the third), and what is left after them for each size of the rest."""
            v = put(v)
            M, still = v[-1].V.shape[-len(v):], None
            for k in range(order, 1, -1):
                still = Jet(Near.constant(np.zeros((m,) * (k + 1)), M), still)
            h = Jet(poly(centre, v[:-1]), Jet(Near.constant(B, M), still))
            out = L.T @ step(Tube(h, np.zeros((m, len(rests))), rests), Tube(Jet(v[-1]), np.zeros((1, len(rests))), rests))
            left.append(length(out.left))
            return out.j.d.d.f if order == 2 else out.j.d.d.d.f
        return f
    for order in (2, 3) if m < 6 and not near else (2,):
        far = []
        top, a = largest(later(order), [min(q, 5) for q in few], .3 if order == 2 else 3., spectral(m), (3e7 if region is None else 1.5e8) / m ** (order + 1), 5, each=lambda v: far.append(left[-1]))
        said["bend" if order == 2 else "third"] = round(top, 2), round(a, 2)
        if not np.isfinite(top):
            return said.update(why="bend")
        bend, third = (top, 0.) if order == 2 else (bend, top)
        room = own[(miss + stretch * own + bend / 2 * own * (own + 2 * near) + third / 6 * own ** 3 + np.max(far, 0)[1:] + (np.max(far, 0)[0] if near else 0.)) * SAFE <= own]
        if len(room):
            break
    if not len(room):
        return said.update(why="rest")
    said["rest"] = round(float(room[0]), 4), round(float(room[-1]), 4)
    return float(room[0]), float(room[-1])


def linked(step, c, law, lens, u, links, said, region=None, low=None):
    """`holds` with two chains of norms |F v|, one from the answer and one from the shape of the set where the rest is. Each norm is at least the one before after one step, but for a number that is proved, and both chains end in a norm that shrinks. So what one miss does to the answer 0, 1, 2 .. steps later is bounded for each one, and added; what is bent counts as one more miss.
    Gives all the norms in one matrix, the part of each one, and `finish`: from the sizes of the first rest in them, the bound of the answer for ever."""
    d, (largest, play), put = len(law), tools(law, said), region.put if region else lambda v: v
    if not region.stays(law) if region else max(lengths(law[i:i + 1], 1e-4, lambda v: abs(v[0]), 12)[0] for i in range(d)) > 1 + 1e-9:
        return said.update(why="the program leaves its box")
    answer, tube = links                                                     # the last of both is the same
    R0 = step_miss([step], law, lens, u)
    unit = length(tube[0] @ R0).max() / abs(c @ R0).max()                    # the first norm is |c v|, written as large as the others
    answer = [unit * c[None]] + answer[1:]
    all_, parts, a = np.vstack(answer + tube[:-1]), [], 0
    for F in answer + tube[:-1]:
        parts.append(slice(a, a + len(F)))
        a += len(F)
    sizes, k, m = [(length, p) for p in parts], len(answer), len(lens)
    chains = list(range(k)), list(range(k, len(parts))) + [k - 1]
    shape = tube[0]
    B, start = np.linalg.inv(shape), begin(law, lens, region)

    def goes(v):
        v = put(v)
        return all_ @ step(poly(lens, v[:-1]), v[-1])

    def said_by_program(v):
        v = put(v)
        return -(all_ @ poly(lens, play(v[:d], v[d:d + 1]) + v[d + 1:]))
    R = [round(float(length(all_[p] @ R0).max()), 4) for p in parts]
    miss, _ = largest([goes, said_by_program], [start + [10], start[:d + 1] + list(lens.shape[d + 1:])], max(1e-3, .15 * min(R)), sizes, most=4e6)
    said["miss"] = np.round(miss, 4).tolist(), R
    if not max(miss) < 1:
        return said.update(why="miss")
    near, centre = 0., lens
    if low is not None:
        centre = low

        def shorter(v):
            v = put(v)
            return -(shape @ poly(low, play(v[:d], v[d:d + 1]) + v[d + 1:]))
        near = largest([lambda v: shape @ poly(lens, put(v)), shorter], [start, start], max(2e-3, .15 * miss[k]), [(length, slice(None))])[0][0]
        said["near"] = round(near, 4)
    few = [min(q, 8 if region is None or j else 12) for j, q in enumerate(begin(law, centre, region))] + [6]
    pairs = [(a, b) for q in chains for a, b in zip(q, q[1:])] + [(k - 1, k - 1)]
    turns = [shape @ np.linalg.inv(all_[parts[b]]) for _, b in pairs]        # from the directions of B to those of each norm
    ends = np.cumsum([0] + [len(all_[parts[a]]) * m for a, _ in pairs])

    def slopes(v):
        """How the next memory moves with the rest, once for all the pairs of norms."""
        v = put(v)
        h, M = poly(centre, v[:-1]), v[-1].V.shape[-len(v):]
        some = [step(Jet(h, Jet(Near.constant(B[:, i:i + 2], M))), Jet(v[-1])).d.f for i in range(0, m, 2)]
        V, e, out = np.concatenate([q.V for q in some], 1), np.concatenate([q.e for q in some], 1), []
        for (a, _), T in zip(pairs, turns):
            out.append([np.moveaxis(np.tensordot(np.tensordot(F, W, (1, 0)), G, (1, 0)), -1, 1).reshape((-1,) + W.shape[2:]) for F, W, G in ((all_[parts[a]], V, T), (abs(all_[parts[a]]), e, abs(T)))])
        return Near(np.concatenate([q[0] for q in out]), np.concatenate([q[1] for q in out]))
    J = slope(step, at(centre, u[:centre.ndim - 1])[:, :300], u[-1:, :300])
    size = min(np.linalg.norm(all_[parts[a]] @ J @ np.linalg.inv(all_[parts[b]]), 2, (1, 2)).max() for a, b in pairs)
    grow = dict(zip(pairs, largest(slopes, few, .03 * size, [(spectral(len(all_[parts[a]])), slice(*ends[i:i + 2])) for i, (a, _) in enumerate(pairs)], 3e6, 12)[0]))
    shrink = grow.pop((k - 1, k - 1))
    said["stretch"] = [round(q, 3) for q in grow.values()], round(shrink, 4)
    if not (shrink < 1 and max(grow.values()) < np.inf):
        return said.update(why="stretch")
    own = np.geomspace(max(miss[k], 1e-4), 1.4, 160)                         # sizes of the rest in the shape of the set
    rests, left, some = np.r_[near, own + near], [], np.r_[0, np.arange(8, 161, 8)]

    def curved(order, zones=False):
        size = rests[some][:, None] if zones else rests
        none = np.zeros(size.shape)

        def f(v):
            v = put(v)
            M, still = v[-1].V.shape[-len(v):], None
            for q in range(order, 1, -1):
                still = Jet(Near.constant(np.zeros((m,) * (q + 1)), M), still)
            h = Jet(poly(centre, v[:-1]), Jet(Near.constant(B, M), still))
            out = all_ @ step(Tube(h, np.zeros((m,) + none.shape), size), Tube(Jet(v[-1]), none[None], size))
            left.append([length(out.left[p]) for p in parts])
            return out.j.d.d.f if order == 2 else out.j.d.d.d.f
        return f
    tops = {2: np.zeros(len(parts)), 3: np.zeros(len(parts))}
    S = second(step, at(centre, u[:centre.ndim - 1])[:, :60], u[-1:, :60], B)
    size = max(np.linalg.norm(np.einsum("ea,nabc->nebc", all_[p], S).reshape(len(S), p.stop - p.start, -1), 2, (1, 2)).max() for p in parts)

    def added(chain, enters):
        """The effect of all the misses, and of the first rest, on the first norm of a chain, after any number of steps."""
        done, by, top = 0., 1., 0.
        for j, after in zip(chain, chain[1:]):
            top = np.maximum(top, done + by * enters[j])
            done, by = done + by * more[j], by * grow[j, after]
        return np.maximum(top, done + by * np.maximum(more[chain[-1]] / (1 - shrink), enters[chain[-1]])) * SAFE

    def finish(enters):
        fits = added(chains[1], enters) <= own
        return (float(added(chains[0], enters)[fits][0]) / unit, float(own[fits][0])) if fits.any() else (np.inf, np.inf)
    for order in (2, 3) if m < 7 else (2,):                                  # what the second slope does not say is added without signs: if that is too much, the third one too
        n = m ** order
        for loose in (.12, .4) if order == 2 else (3.,):                     # nearer, if it fits
            far, zone = [], []

            def each(v):
                far.append(left[-1])
                curved(order, True)(v)                                       # the same for each small part of the box: much less
                zone.append([q.max(-1)[np.searchsorted(some, np.arange(161))] for q in left[-1]])
            top, _ = largest(curved(order), [min(q, 5) for q in few], max(loose * size, .05), [(spectral(p.stop - p.start), slice(p.start * n, p.stop * n)) for p in parts], (6e8 if order == 2 else 1e9) / n / len(all_), 5, each, 0 if loose < .4 else 3)
            if max(top) < np.inf:
                break
        said["bend" if order == 2 else "third"] = np.round(top, 2).tolist()
        if not max(top) < np.inf:
            return said.update(why="bend")
        tops[order] = np.array(top)
        far = np.min([np.max(far, 0), np.max(zone, 0)], 0)                   # with the third slope: |D3[n + e, ..] - D3[n, ..]| / 6
        more = [np.array(miss[j] + tops[2][j] / 2 * own * (own + 2 * near) + tops[3][j] / 6 * (rests[1:] ** 3 + near ** 3) + far[j][1:] + (far[j][0] if near else 0.)) for j in range(len(parts))]
        if finish([0.] * len(parts))[0] < np.inf:
            break
    said["rest"] = np.round(finish([0.] * len(parts)), 4).tolist()
    if said["rest"][0] == np.inf:
        said["left"] = [round(float(far[k][1 + int(np.searchsorted(own, q))]), 4) for q in (.05, .1, .2) if q > own[0]]
        more = [q - far[j][1:] - (far[j][0] if near else 0.) for j, q in enumerate(more)]
        return said.update(why="rest", without_left=np.round(finish([0.] * len(parts)), 4).tolist())     # not a bound: only to know what fails
    return all_, sizes, k, finish


def certificate(step, first, c, off, law, chain, u, L, out=None, region=None, links=None):
    """Everything that is proved, for one program and its lenses of 0 .. b inputs. One input at a time; its size is 1."""
    said, d, b, lens = dict(runs=0), len(law), len(chain) - 1, chain[-1]
    (largest, play), start, each, put = tools(law, said), begin(law, lens, region), lambda v: abs(v[0]), region.put if region else lambda v: v
    low = chain[-2] if region and d + b > 4 else None
    room = linked(step, c, law, lens, u, links, said, region, low) if links else holds(step, law, lens, u, L, said, region, low)
    if room is None:
        return said
    if links:
        F, sizes, k, finish = room
    else:
        F, sizes, k, finish = L.T, [(length, slice(None))], 0, lambda enters: (max(enters[0], room[0]), room[0]) if enters[0] <= room[1] else (np.inf, np.inf)
    # the answer: one formula of z and the input, near c . lens in all the box
    z1 = u[:d]
    for t in range(b - 1):
        z1 = at(law, np.vstack([z1, u[d + t:d + t + 1]]))
    if out is None:
        out = fitted(d + 1, DEGREE[d + 1], np.vstack([z1, u[d + b - 1:d + b]]), (c @ at(lens, u[:-1]) + off)[None], 1e-7)
        out[abs(out) < 1e-3] = 0.
        out = trimmed(out, 1e-9)
    answer = lambda h: c[None] @ h + off

    gap, last, rng = 0., out, np.random.default_rng(4)
    if b == 1:
        gap = largest([lambda v: answer(poly(lens, put(v))), lambda v: -poly(out, put(v))], [start, start], .004, [(each, slice(None))])[0][0]
    for t in range(b - 1):                                                   # one use of the program at a time: `last` is the answer as a polynomial of the numbers t inputs before
        if t == b - 2:
            new, nodes_ = None, start
        else:
            n = d + t + 2
            v = np.vstack([region.points(rng, 20000) if region else pushes(rng, d, 20000), pushes(rng, t + 2, 20000)])
            new, nodes_ = fitted(n, {3: 8, 4: 6}.get(n, 5), v, at(last, np.vstack([at(law, v[:d + 1]), v[d + 1:]])), 1e-9), start[:d + 1] + [last.shape[-1]] * (t + 1)
        one = (lambda v: answer(poly(lens, put(v)))) if new is None else lambda v, new=new: poly(new, put(v))

        def other(v, last=last):
            v = put(v)
            return -poly(last, play(v[:d], v[d:d + 1]) + v[d + 1:])
        gap += largest([one, other], [nodes_, nodes_], .004, [(each, slice(None))])[0][0]
        last = new
    said["gap"] = round(gap, 4)
    # the start: from the real first memory, after T inputs the memory is in the set
    rng = np.random.default_rng(3)
    Z = region.points(rng, 400) if region else np.linspace(-1, 1, 201)[None] if d == 1 else rng.uniform(-1, 1, (d, 400))

    def real(v):
        h = Near.constant(first[:, None][:, 0], v[0].V.shape[-len(v):])
        for x in v:
            h = step(h, x)
        return h

    for T in range(b, b + 3):
        x = pushes(rng, T, 200)
        H = np.repeat(first[:, None], 200, 1)
        for t in range(T):
            H = step(H, x[t:t + 1])

        def ends(z):
            z = np.repeat(z[:, None], 200, 1)
            for t in range(T - b):
                z = at(law, np.vstack([z, x[t:t + 1]]))
            e = F @ (H - at(lens, np.vstack([z, x[T - b:]])))
            return [float(q(e[p]).max()) for q, p in sizes]
        z0 = min(Z.T, key=lambda z: ends(z)[k])
        here = lambda v: [Near.constant(z0[i:i + 1], v[0].V.shape[-len(v):]) for i in range(d)]
        enters = largest(lambda v: F @ (real(v) - poly(lens, play(here(v), v[:T - b]) + v[T - b:])), [8] * T, .003, sizes)[0] if finish(ends(z0))[0] < np.inf else [np.inf] * len(sizes)
        said["enters"] = T, round(ends(z0)[k], 4), round(enters[k], 4)
        rest = finish(enters)[0]
        if rest < np.inf:
            said["first"] = [round(largest(lambda v: answer(real(v)) - poly(out, play(here(v), v[:-1]) + v[-1:]), [8] * t, .003, each)[0], 3) for t in range(1, T + 1)]
            return said | dict(proof=round(gap + rest, 4), z0=z0[:, None], out=out, L=L, chain=chain, links=links)
    return said | dict(why="start")


def extract(step, first, c, off, limit=.15, sizes=((1, 1), (1, 2), (1, 3), (1, 4), (2, 1), (2, 2), (2, 3), (3, 1), (3, 2)), forces=(1e-5, 1e-3, 1e-2, 1e-1), tries=4, say=lambda *q: None):
    """Program and proof, from the step of a network alone. Few numbers first; of each size, the smoothness that promises most."""
    h, V, much = matters(step, first, c)
    V, plans, t0 = V[much > 1e-6], [], time.time()
    say("matters", np.round(much[:5], 4).tolist())
    for d in sorted({d for d, _ in sizes if d <= len(V)}):
        for force in forces:
            p = program(step, h, V[:d], force)
            if p is None:
                continue
            chain = [p[1]]
            for b in range(1, max(b for e, b in sizes if e == d) + 1):
                chain = chain + [extend(step, chain[-1], 22, 2e-4)]
                if max(chain[-1].shape[1:]) >= 20:                           # it grows too much in the corners: no finite number of runs of a usual size would do
                    break
                R, u, L, hope = seen(step, c, p[0], chain[-1])
                if hope < limit:
                    plans.append((d, b, hope, force, p[0], chain, u, L))
        say("d", d, "plans", [(q[1], q[3], round(q[2], 4)) for q in plans if q[0] == d], round(time.time() - t0), "s")
        done = 0
        for q in sorted((q for q in plans if q[0] == d), key=lambda q: (q[1] + 2 * (q[2] > limit / 4), q[2])):         # fewer inputs are cheaper, but not without room
            said = certificate(step, first, c, off, q[4], *q[5:])
            said = dict(d=d, b=q[1], force=q[3], hope=round(q[2], 4)) | said
            say({k: v for k, v in said.items() if k not in ("L", "chain", "out", "z0")}, round(time.time() - t0), "s")
            if said.get("proof", 1) <= limit:
                return said | dict(law=q[4], u=q[6])
            done += 1
            if done == tries:
                break
    return None


def text(p):
    """The program in words, with the terms of Chebyshev written as powers."""
    def words(C):
        for j in range(C.ndim):                                              # T_k to powers, one variable at a time
            T = np.array([np.polynomial.chebyshev.cheb2poly(row) for row in np.eye(C.shape[j])], dtype=object)
            T = np.array([np.pad(np.asarray(row, float), (0, C.shape[j] - len(row))) for row in T])
            C = np.moveaxis(np.tensordot(C, T, (j, 0)), -1, j)
        names = [chr(ord("a") + i) for i in range(C.ndim - 1)] + ["x"]
        put = lambda k: "".join("*" + n + (f"^{q}" if q > 1 else "") for n, q in zip(names, k) if q)
        return " ".join(f"{C[k]:+.4g}{put(k)}" for k in sorted(zip(*np.nonzero(abs(C) > 5e-5)), key=sum))
    names = "abc"[:p["d"]]
    return "; ".join([f"start {n} = {v:.4g}" for n, v in zip(names, p["z0"].ravel())] + [f"answer = {words(p['out'][0])}"] + [f"next {n} = {words(p['law'][i])}" for i, n in enumerate(names)])


def distances(step, first, c, off, law, out, z0, many=20000, long=60):
    """The largest distance between network and program after each input, on real sequences: a third of the inputs at the ends."""
    rng = np.random.default_rng(77)
    h, z, far = np.repeat(first[:, None], many, 1), np.repeat(z0, many, 1), []
    for t in range(long):
        x = pushes(rng, 1, many)
        x[:, ::3] = np.sign(x[:, ::3])
        h, zx = step(h, x), np.vstack([z, x])
        far.append(float(abs(c @ h + off - at(out, zx)[0]).max()))
        z = at(law, zx)
    return far


def attacked(step, first, c, off, p, limit=.15):
    """Tries to break a proof: real sequences, and three changed programs given to the same certificate. What it claims of a changed program has to be true of it too: (seen, claimed)."""
    T, d = p["enters"][0], p["d"]
    far = distances(step, first, c, off, p["law"], p["out"], p["z0"])
    moved, less = p["out"].copy(), p["law"].copy()
    moved[(0,) * moved.ndim] += .3
    k = (slice(None),) + (0,) * d + (1,)
    less[k] -= .3 * np.sign(less[k])                                         # the input moves the memory of the program less
    changed = []
    for law, out in ((p["law"], moved), (p["law"], -p["out"]), (less, p["out"])):
        q = certificate(step, first, c, off, law, p["chain"], p["u"], p["L"], out, p.get("region"), p.get("links"))
        seen = max(distances(step, first, c, off, law, out, q.get("z0", p["z0"]))[q["enters"][0] - 1 if "proof" in q else T:])
        changed.append((round(seen, 4), round(float(q.get("proof", np.inf)), 4)))
    return dict(seen=round(max(far[T - 1:]), 4), seen_first=[round(q, 4) for q in far[:T]], changed=changed,
                sound=bool(max(far[T - 1:]) <= p["proof"] + 1e-4 and all(a <= b + 1e-3 for a, b in zip(far, p["first"])) and all(a <= b + 1e-4 for a, b in changed)))


def ordinary(step, h, x):
    """`slope` for relu, which has no complex step."""
    return np.stack([(step(h + 1e-6 * e[:, None], x) - step(h - 1e-6 * e[:, None], x)) / 2e-6 for e in np.eye(len(h))], 1).transpose(2, 0, 1)


def opened(r):
    """step, first memory, c, off of any network of the results; and if it is smooth."""
    if isinstance(r["net"], dict):
        return network(r), True
    net = full(tuple(np.array(q) if isinstance(q, list) else q for q in r["net"]))
    W, X, b, V, c = net[0], net[1][:, None], net[2][:, None], net[3], net[4][:, None]
    relu = lambda h, x: V @ np.maximum(W @ h + X @ x + b, 0) + c
    return (code(net) if net[8] else relu, net[7], net[5], net[6]), net[8] > 0


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    for r in json.loads((D.RESULTS / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        net, smooth = opened(r)
        name, t0 = f"{r['kind']} {r['seed'][1:]}", time.time()
        row = dict(kind=r["kind"], seed=r["seed"], learned=r["error"], matters=np.round(matters(*net[:3], slope=slope if smooth else ordinary)[2][:4], 5).tolist())
        if not r["rule"].get("odd") and "series" not in r["rule"]:           # for the comparison only: the extraction never sees it
            row["law"] = np.round(matters(*law_step(r["rule"]))[2][:4], 5).tolist()
        if smooth:
            p = extract(*net, say=lambda *q: print(name, *q, flush=True))
            row |= dict(proof=None if p is None else p["proof"], seconds=round(time.time() - t0))
            if p is not None:
                row |= dict(d=p["d"], b=p["b"], runs=p["runs"], program=text(p), terms=int((p["law"] != 0).sum() + (p["out"] != 0).sum())) | attacked(*net, p)
                row["first"], row["numbers"] = p["first"], dict(z0=p["z0"].tolist(), law=p["law"].tolist(), out=p["out"].tolist())
        print(json.dumps(row), flush=True)
