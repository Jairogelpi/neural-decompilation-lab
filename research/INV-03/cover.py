"""INV-03 (theory/COMMON.md, section 16): every stream, from balls around states that the network really reaches.
The network and the printed program are one machine (Both). Lists of inputs grow without end, but most lists end near a state already seen: so what is counted is states and not lists.
A ball has its centre at a state that the machine nearly reaches, and its own radius, in one fixed norm. Proved for each ball and each piece of the input: the ball goes inside a ball that is already there (or a new one, with its centre where this one goes), and the two answers are within the limit. When no ball is left to look at, all streams of all lengths are proved (Lean, Cover.lean).
Each step begins again from a centre, so doubts do not add up. Directions in which the states move less than a radius cost nothing, whatever the size of the memory.
The norm is the one that needs fewest balls: it makes the volume of the real states, counted in balls, as small as it can be.
Usage: python cover.py '{"nets": "ask_eval", "first": 0, "last": 1}'    (cloud only)"""
import copy
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numba
import numpy as np
from scipy.spatial import cKDTree

import enough as E
import two


class Jet(two.Range):
    """Quantities near many centres at once: value, first and second derivative in the directions of the ball (scaled, so |d| <= 1) and of the input (the last one, |x| <= 1), and `e`, how far the rest can be. The rest falls with the cube of the radius, and what cancels in the first two orders does cancel here.
    At a corner (relu, and the limits of the program) what moves is a part, between 0 and 1, of what comes in: `sides` says 0 or 1 for each, and what is in between is an average of these."""
    sides, crossed, named = None, [], 0

    def __init__(self, v, g, H, e, s=None):
        self.v, self.g, self.H, self.e = v, g, H, e
        self.s = np.zeros((len(v), 0, v.shape[-1])) if s is None else s      # rests with a name: the same one in two places can cancel, as in h + f(h)

    def __getitem__(self, k):
        return Jet(self.v[k], self.g[k], self.H[k], self.e[k], self.s[k])

    def join(q):
        m = max(r.s.shape[1] for r in q)
        return Jet(*[np.concatenate(p) for p in zip(*[(r.v, r.g, r.H, r.e, r.wide(m)) for r in q])])

    def wide(self, m):
        return np.concatenate([self.s, np.zeros((len(self.s), m - self.s.shape[1], self.s.shape[2]))], 1)

    def rest(self):
        return self.e + abs(self.s).sum(1)

    def sizes(self):
        """The most that the first order moves it, and the second."""
        g, H = self.g, self.H
        square = lambda v, axis: np.sqrt((v * v).sum(axis))
        return square(g[:, :-1], 1) + abs(g[:, -1]), square(H[:, :-1, :-1], (1, 2)) / 2 + square(H[:, :-1, -1], 1) + abs(H[:, -1, -1]) / 2

    def __rmatmul__(self, W):
        t = lambda M, v: np.tensordot(M, v, (1, 0))
        s = t(W, self.s)
        if self.e.any():                                                     # what comes in gets a name here
            s = np.concatenate([Jet(self.v, 0, 0, 0, s).wide(Jet.named), np.asarray(W)[:, :, None] * self.e], 1)
            Jet.named += len(self.e)
        return Jet(t(W, self.v), t(W, self.g), t(W, self.H), np.zeros((len(W), self.e.shape[1])), s)

    def turned(self, M):
        """One matrix for each centre."""
        t = lambda v: np.einsum("nab,b...n->a...n", M, v)
        return Jet(t(self.v), t(self.g), t(self.H), 0 * self.v, t(self.s))

    def __neg__(self):
        return Jet(-self.v, -self.g, -self.H, self.e, -self.s)

    def __add__(self, o):
        if isinstance(o, Jet):
            m = max(self.s.shape[1], o.s.shape[1])
            return Jet(self.v + o.v, self.g + o.g, self.H + o.H, self.e + o.e, self.wide(m) + o.wide(m))
        v = self.v + o
        return Jet(v, *(np.broadcast_to(q, (len(v), *q.shape[1:])) for q in (self.g, self.H, self.e, self.s)))
    __radd__ = __add__

    def __mul__(self, o):
        if not isinstance(o, Jet):
            o = np.asarray(o, float)
            up = lambda k: o.reshape(o.shape[0], *[1] * k, *o.shape[1:]) if o.ndim > 1 else o
            return Jet(self.v * o, self.g * up(1), self.H * up(2), self.e * abs(o), self.s * up(1))
        a, b, (L, K), (M, Q) = self, o, self.sizes(), o.sizes()
        one, both = lambda q: q[:, None], lambda q: q[:, None, None]
        cross, m, A, B = a.g[:, :, None] * b.g[:, None], max(a.s.shape[1], b.s.shape[1]), a.rest(), b.rest()
        return Jet(a.v * b.v, one(a.v) * b.g + one(b.v) * a.g, both(a.v) * b.H + both(b.v) * a.H + cross + cross.swapaxes(1, 2),
                   abs(a.v) * b.e + abs(b.v) * a.e + L * Q + K * M + K * Q + A * (M + Q + B) + B * (L + K), one(a.v) * b.wide(m) + one(b.v) * a.wide(m))
    __rmul__ = __mul__

    def bent(self, f, f1, f2, f3):
        """A smooth curve, from its value and derivatives in the middle and the most that the third can be around it."""
        L, K = self.sizes()
        M = L + K + self.rest()
        return Jet(f, f1[:, None] * self.g, f1[:, None, None] * self.H + f2[:, None, None] * self.g[:, :, None] * self.g[:, None], abs(f1) * self.e + abs(f2) / 2 * (M * M - L * L) + f3 * M ** 3 / 6, f1[:, None] * self.s)

    def corner(self, value, inside, outside):
        """`inside`: all of it where the slope is 1; `outside`: all where it is 0."""
        f, cross = value(self.v), ~(inside | outside)
        L = np.where(cross, self.far(), 0)
        small = cross & ((-L).argsort(0, kind="stable").argsort(0) >= 6)       # with many corners at once, the ones that matter least are half of what comes in, more or less the other half
        cross = cross & ~small
        Jet.crossed.append(cross)
        side = 1. * inside + .5 * (cross | small)
        if Jet.sides is not None:
            side, Jet.sides = np.where(cross, Jet.sides[:len(f)], side), Jet.sides[len(f):]
        return Jet(f, side[:, None] * self.g, side[:, None, None] * self.H, side * self.e + small * L / 2, side[:, None] * self.s)

    def far(self):
        L, K = self.sizes()
        return L + K + self.rest()

    def curve(self, name):
        v = self.v
        if name == "softmax":
            q = self + (-v.max(0))
            p = np.exp(q.v)
            p = q.bent(p, p, p, p * np.exp(q.far()))
            total = np.ones((1, len(v))) @ p
            s, low = total.v, total.v - total.far()
            low = np.where(low > 0, low, np.nan)
            return p * total.bent(1 / s, -1 / s ** 2, 2 / s ** 3, 6 / low ** 4)
        if name == "relu":
            far = self.far()
            return self.corner(lambda q: np.maximum(q, 0), v - far >= 0, v + far <= 0)
        far, inside = self.far(), lambda q: (v - far < q) & (v + far > q)
        if name == "tanh":
            f, third = np.tanh(v), lambda q: abs(2 * (1 - q * q) * (1 - 3 * q * q))
            d, top = 1 - f * f, np.arctanh(np.sqrt(2 / 3))
            return self.bent(f, d, -2 * f * d, np.where(inside(0), 2., np.maximum(np.maximum(third(np.tanh(v - far)), third(np.tanh(v + far))), 2 / 3 * (inside(top) | inside(-top)))))
        logistic, third = lambda q: 1 / (1 + np.exp(-q)), lambda d: abs(d * (1 - 6 * d))
        f, slope, top = logistic(v), lambda q: logistic(q) * logistic(-q), np.log(5 + 24 ** .5)
        d = f * (1 - f)
        return self.bent(f, d, d * (1 - 2 * f), np.where(inside(0), .125, np.maximum(np.maximum(third(slope(v - far)), third(slope(v + far))), 1 / 24 * (inside(top) | inside(-top)))))


def clip(v, top=1.5):
    if not isinstance(v, Jet):
        return np.clip(v, -top, top)
    far = v.far()
    return v.corner(lambda q: np.clip(q, -top, top), abs(v.v) + far <= top, abs(v.v) - far >= top)


def read(lines):
    """The program from its text: start, answer, next numbers; without the numbers that never reach the answer. One mode, one word."""
    z0 = {m: float(v) for m, v in re.findall(r"([abc]) = ([-+.\de]+)", lines[0])}
    body = lines[1].split(": ", 1)[1].rsplit("; mode", 1)[0]
    rows = {k.replace("next ", ""): v for k, v in (q.split(" = ") for q in body.split("; "))}

    def formula(s):
        out = []
        for a, rest in re.findall(r"([-+][\d.]+(?:e[-+]?\d+)?)((?: [abcx](?:\^\d)?)*)", s):
            out.append((float(a), {n: int(e or 1) for n, e in re.findall(r"([abcx])(?:\^(\d))?", rest)}))
        return out
    rows = {k: formula(v) for k, v in rows.items()}
    used = {n for _, e in rows["answer"] for n in e} - {"x"}
    while True:
        more = used | {n for u in used for _, e in rows[u] for n in e} - {"x"}
        if more == used:
            break
        used = more
    names = sorted(used)
    return names, np.array([z0[n] for n in names]), rows["answer"], [rows[n] for n in names]


class Both:
    """The network and the program as one machine. State: the memory and then the numbers of the program."""

    def __init__(self, r, lines):
        self.net, first, self.c, self.off, _ = two.opened(r)
        self.names, z0, self.answer, self.next = read(lines)
        self.m, self.start = len(first), np.concatenate([first, z0])

    def formula(self, F, z, x):
        named, total = dict(zip(self.names, [z[i:i + 1] for i in range(len(self.names))])) | {"x": x}, None
        for a, e in F:
            t = None
            for n, k in e.items():
                for _ in range(k):
                    t = named[n] if t is None else t * named[n]
            t = a if t is None else a * t
            total = t if total is None else total + t
        return total

    def step(self, s, x):
        w = np.zeros(1, int)
        h = self.net(s[:self.m], x if isinstance(x, Jet) else x[0], w)
        return E.join(h, *[clip(self.formula(F, s[self.m:], x) + 0. * x) for F in self.next])

    def apart(self, s, x):
        h = self.net(s[:self.m], x if isinstance(x, Jet) else x[0], np.zeros(1, int))
        return self.c[None] @ h + self.off - self.formula(self.answer, s[self.m:], x)


def spoiled(both, limit=.15):
    """A wrong program, near the right one: the largest coefficient of its answer changed little by little, until a state that the network really reaches shows more than the limit."""
    wrong, (S, x), k, grow = copy.copy(both), real(both), max(range(len(both.answer)), key=lambda i: abs(both.answer[i][0])), .05
    while abs(wrong.apart(S, x[None])).max() < 1.05 * limit:
        wrong.answer, grow = [(a * (1 + grow) if i == k else a, e) for i, (a, e) in enumerate(both.answer)], grow * 1.2
    return wrong


top_of = lambda M: np.sqrt(np.maximum(np.linalg.eigvalsh(M @ M.swapaxes(1, 2))[:, -1], 0))


def safe(q):
    """Room for the rounding, and what is not a number is no bound."""
    return np.where(np.isfinite(q), q, np.inf) * (1 + 1e-9) + 1e-12


def fixed(U):
    """The most that the second order and the rest can move U, without the input."""
    H, n = U.H.transpose(3, 0, 1, 2), U.g.shape[1] - 1
    return top_of(H[:, :, :n, :n].reshape(len(H), len(U.v), -1)) / 2 + np.minimum(np.linalg.norm(U.rest(), axis=0), np.sqrt((U.s ** 2).sum(0)).sum(0))


def reach(U):
    """The most that U can move, in length: without and with the input."""
    G, H, n = U.g.transpose(2, 0, 1), U.H.transpose(3, 0, 1, 2), U.g.shape[1] - 1
    return top_of(G[:, :, :n]) + fixed(U), np.linalg.norm(G[:, :, n], axis=1) + top_of(H[:, :, :n, n]) + np.linalg.norm(H[:, :, n, n], axis=1) / 2


def finer(U, k, x, w):
    """The same, for the part of the input at x and half as wide as w, both in units of the piece k: the two orders that are known say it, and the network is not run again. Also where its middle goes."""
    G, H, n = U.g.transpose(2, 0, 1), U.H.transpose(3, 0, 1, 2), U.g.shape[1] - 1
    same, both, twice = fixed(U), top_of(H[:, :, :n, n]), np.linalg.norm(H[:, :, n, n], axis=1)
    X, X2, x1 = G[k, :, n], H[k, :, n, n], x[:, None]
    return along(U, k, x), safe(top_of(G[k, :, :n] + H[k, :, :n, n] * x[:, None, None]) + same[k]), safe(np.linalg.norm(X + X2 * x1, axis=1) * w + both[k] * w + twice[k] * w * w / 2)


def along(U, k, x):
    return (U.v[:, k] + U.g[:, -1, k] * x + U.H[:, -1, -1, k] * x ** 2 / 2).T


def real(both, many=1500, long=60, seed=0):
    rng = np.random.default_rng(seed)
    x = np.where(rng.random((long, many)) < .3, rng.choice([-1., 1.], (long, many)), rng.uniform(-1, 1, (long, many)))
    S, keep, out = np.repeat(both.start[:, None], many, 1), rng.integers(0, long, many), np.zeros((len(both.start), many))
    for t in range(long):
        out[:, keep == t] = S[:, keep == t]
        S = both.step(S, x[t:t + 1])
    return out, x[0]


class Ruler:
    """How distances are measured near each state s: |P(s) d|, with P(s) = (1 + sum of B_k tanh((s_k - middle_k) / 2 width_k)) P. A ruler that is the same everywhere needs many steps to see that the machine forgets; one that changes with the state sees it in one step.
    It learns the P and B that need fewest balls, from real states and from points inside balls around them. Torch, only to propose: the proof takes it as it is."""

    def __init__(self, both, margin):
        self.b, self.margin, (self.S, self.x) = both, margin, real(both)
        self.C, self.middle, self.width = np.cov(self.S), self.S.mean(1), self.S.std(1) + 1e-2 * self.S.std(1).max()
        self.P, self.B, self.rng, self.g = np.diag(1 / self.width), np.zeros((len(self.S),) * 3), np.random.default_rng(5), None
        self.more = self.S[:, :0], self.x[:0]

    def __call__(self, s):
        """s: one state in each row."""
        return (np.eye(len(self.P)) + np.tensordot(np.tanh((s - self.middle) / self.width / 2), self.B, 1)) @ self.P

    def around(self, S, x, t, wide=1.):
        d = self.rng.normal(size=S.shape)
        d *= t * self.rng.random(S.shape[1]) ** .3 / np.linalg.norm(d, axis=0)
        return S + np.linalg.solve(self(S.T), d.T[:, :, None])[:, :, 0].T, np.clip(x + wide * self.rng.uniform(-1, 1, len(x)), -1, 1)

    def learn(self, part=.5, rounds=1200, power=40):
        import torch
        torch.set_num_threads(1)
        n, e, T = len(self.S), 1e-6, lambda v: torch.tensor(np.asarray(v))
        C, one = T(self.C + 1e-12 * np.eye(n)), torch.eye(n, dtype=torch.double)
        P, B, best = T(self.P).requires_grad_(), T(self.B).requires_grad_(), (np.inf, None)
        o = torch.optim.Adam([P, B], 1e-2)
        down = torch.optim.lr_scheduler.CosineAnnealingLR(o, rounds, 1e-3)
        at = lambda s: (one + torch.tensordot(torch.tanh((s - T(self.middle)) / T(self.width) / 2), B, 1)) @ P
        for i in range(rounds):
            if i % 100 == 0:
                best, self.P, self.B = (np.inf, None), P.detach().numpy().copy(), B.detach().numpy().copy()
                S, x = self.around(self.S, self.x, part * self.margin / self.g if self.g else 0., 2.)
                S, x = np.hstack([self.S, S, self.more[0]]), np.concatenate([self.x, x, self.more[1]])[None]
                slope = lambda f: np.stack([(f(S + e * np.eye(n)[:, [j]]) - f(S - e * np.eye(n)[:, [j]])) / 2 / e for j in range(n)], 1)
                J, G, s0, s1 = T(slope(lambda s: self.b.step(s, x)).transpose(2, 0, 1)), T(slope(lambda s: self.b.apart(s, x))[0].T), T(S.T), T(self.b.step(S, x).T)
                aside = T(self.rng.normal(size=S.T.shape))
                aside = aside / aside.norm(dim=1, keepdim=True)
            here = at(s0)
            Q = torch.linalg.inv(here)
            there, g = at(s1), (G[:, None] @ Q)[:, 0].norm(dim=1).max()
            back = torch.linalg.inv(there)
            other = at(s1 + .3 * part * self.margin / g.detach() * (back @ aside[:, :, None])[:, :, 0]) @ back - one        # the ball where it goes has its centre at one side, with another ruler
            s = torch.linalg.matrix_norm(there @ J @ Q, 2) * (1 + torch.sqrt((other ** 2).sum((1, 2)) + 1e-12))
            A, self.g = (s ** power).mean().pow(1 / power), float(g.detach())
            size = lambda a: torch.logdet(one + here @ C @ here.transpose(1, 2) / ((1 - a) / 2 * part * self.margin / g) ** 2).mean() / 2
            if float(A.detach()) < .98:
                now = float(size(A).detach())
                if now < best[0]:
                    best = now, P.detach().numpy().copy(), B.detach().numpy().copy(), float(s.detach().max()), self.g
            loss = size(A) if float(A.detach()) < .95 else 100 * A.log()
            o.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([P, B], 1.)
            o.step()
            down.step()
        if best[1] is None:
            return None
        _, self.P, self.B, top, self.g = best
        return dict(shrinks=round(top, 3), expected=round(best[0] / np.log(10), 1), t=float(part * self.margin / self.g))

    def failed(self, S, x, t):
        S, x = self.around(np.repeat(S[:, None], 60, 1), np.full(60, x), t, .02)
        self.more = np.hstack([self.more[0], S]), np.concatenate([self.more[1], x])


def look(both, ruler, c, r, a, h):
    """The balls with centres c (one in each row) and radii r, and a piece of the input: the answers' distance at the centre and in all of it, where the centre goes, the ruler there, and how far the rest can be from there, without and with the input."""
    N, n = c.shape
    g, gx = np.zeros((n, n + 1, N)), np.zeros((1, n + 1, N))
    g[:, :n], gx[:, n] = np.linalg.inv(ruler(c)).transpose(1, 2, 0) * r, h
    S, X = [Jet(v, q, np.zeros((len(v), n + 1, n + 1, N)), np.zeros((len(v), N))) for v, q in ((c.T, g), (a[None], gx))]
    Jet.named, d = 0, both.apart(S, X)
    Jet.named, Jet.crossed = 0, []
    U = np.eye(n) @ both.step(S, X)
    there = ruler(U.v.T)
    V = U.turned(there)
    still, moved = reach(V)
    cross = np.concatenate(Jet.crossed) if Jet.crossed else np.zeros((0, N), bool)
    order, many = cross.cumsum(0) - 1, cross.sum(0)
    for few in range(1, many.max(initial=0) + 1):
        k = np.where(many == few)[0]
        if len(k):
            part, still[k], moved[k] = lambda R: Jet(R.v[:, k], R.g[:, :, k], R.H[:, :, :, k], R.e[:, k]), 0., 0.
            for bits in itertools.product((0., 1.), repeat=few):                        # each side of the corners that this ball crosses
                Jet.sides, Jet.named = np.array(bits)[np.maximum(order[:, k], 0)], 0
                q, w = reach((np.eye(n) @ both.step(part(S), part(X))).turned(there[k]))
                still[k], moved[k] = np.maximum(still[k], q), np.maximum(moved[k], w)
            Jet.sides = None
    return abs(d.v[0]), safe(abs(d.v[0]) + d.far()[0]), U, there, safe(still), safe(moved), V, many > 0


def larger(A, B):
    """How many times longer a distance can be with the ruler A than with the ruler whose inverse is B."""
    M = A @ B
    return safe(np.minimum(np.sqrt((M ** 2).sum((1, 2))), 1 + np.sqrt(((M - np.eye(M.shape[1])) ** 2).sum((1, 2)))))


length = lambda A, d: safe(np.sqrt(((A @ d[:, :, None])[:, :, 0] ** 2).sum(1)))


def roomiest(both, ruler, t, limit=.15, pieces=32, many=256):
    """The radius that leaves most room between a ball and where it goes, in nearly all of the real states: the number of balls is a power of that room. A larger ball bends more, a smaller one has less to give."""
    S, x = real(both, many, seed=9)
    best, a = (0., t), (np.floor((x + 1) / 2 * pieces).clip(0, pieces - 1) + .5) * 2 / pieces - 1
    for r in 2 * t * .85 ** np.arange(28):
        _, far, _, _, still, *_ = look(both, ruler, S.T, r, a, np.full(many, 1 / pieces))
        best = max(best, (np.quantile(np.where(far > limit, -1., r - still), .05), r))
    return float(best[1])


@numba.njit(cache=True)
def settled(y, need, top, R, back):
    """New balls for the images that have none. The centre of each one: the farthest image whose ball still holds the first that is left."""
    m, n = y.shape
    to, new, left = np.full(m, -1), [], np.arange(m)

    def inside(k, q):
        d, far, one = 0., 0., 0.
        for u in range(n):
            v = 0.
            for w in range(n):
                v += R[q, u, w] * (y[k, w] - y[q, w])
            d += v * v
        d = np.sqrt(d) * (1 + 1e-9) + 1e-12
        if d + .5 * need[k] >= top[q]:
            return False
        for u in range(n):
            for w in range(n):
                v = 0.
                for z in range(n):
                    v += R[q, u, z] * back[k, z, w]
                far += v * v
                one += (v - (u == w)) ** 2
        return d + (min(np.sqrt(far), 1 + np.sqrt(one)) * (1 + 1e-9) + 1e-12) * need[k] <= top[q]
    while len(left):
        first = left[0]
        q, best = first, 0.
        for k in left[1:]:
            gap = 0.
            for u in range(n):
                v = 0.
                for w in range(n):
                    v += R[first, u, w] * (y[k, w] - y[first, w])
                gap += v * v
            if best < gap <= top[first] ** 2 and inside(first, k):
                q, best = k, gap
        rest = 0
        for k in left:
            if k == q or inside(k, q):
                to[k] = len(new)
            else:
                left[rest] = k
                rest += 1
        new.append(q)
        left = left[:rest]
    return np.array(new), to


def cover(both, ruler, t, limit=.15, seconds=300., batch=1024, most=8_000_000, pieces=32):
    """Balls of at most radius t, each one with the ruler of its centre. One that fails is made smaller, and what went into it looks for another place."""
    t0, n, flat = time.time(), len(both.start), ruler(ruler.middle[None])[0].T    # flat: one ruler for all, only to find neighbours
    centres, radius, count, waiting, looks, worst = np.zeros((4096, n)), np.full(4096, float(t)), 1, 0, 0, 0.
    centres[0], broken, came = both.start, np.full(4096, np.inf), np.full((4096, 2), -1.)     # broken: the radius with which it failed. came: from which ball, and with which input
    trees, a0 = [(cKDTree(centres[:1] @ flat), 0)], (np.arange(pieces) + .5) * 2 / pieces - 1
    todo, went, fallen, lost = [], [], set(), None                           # went: (ball, piece of the input) and the ball where it goes
    said = lambda ok, why="", **k: dict(proved=ok, why=why, balls=count, left=count - waiting + sum(len(q[0]) for q in todo) // pieces, looks=looks, distance=round(worst, 5), smaller=int((radius[:count] < .99 * t).sum()), least=round(float(radius[:count].min()), 5), seconds=round(time.time() - t0, 1)) | k

    def most_there(y):
        """The largest radius with hope: a ball that has a failed one inside fails too."""
        top = np.full(len(y), float(t))
        for q in range(0 if lost is None else min(4, lost[0].n)):
            j = lost[1][lost[0].query(y @ flat, k=[q + 1])[1][:, 0]]
            top = np.minimum(top, .98 * (length(ruler(centres[j]), y - centres[j]) + broken[j]))
        return top

    while True:
        if not todo and waiting < count:
            new = np.arange(waiting, min(count, waiting + batch // pieces))
            waiting = new[-1] + 1
            todo.append((np.repeat(new, pieces), np.tile(a0, len(new)), np.full(len(new) * pieces, 1 / pieces)))
        if not todo:
            if not fallen:
                return said(True)
            G = [np.concatenate(q) for q in zip(*went)]
            again = np.isin(G[3], np.fromiter(fallen, int))
            went, fallen = [tuple(q[~again] for q in G)], set()
            G = [q[again] for q in G[:3]]
            todo = [tuple(q[j:j + batch] for q in G) for j in range(0, len(G[0]), batch)]
            if not todo:
                return said(True)
        i, a, h = todo.pop()
        looks += len(i)
        at, far, U, there, still, moved, V, corners = look(both, ruler, centres[i], radius[i], a, h)
        if at.max() > limit:
            j, inputs = i[at.argmax()], [a[at.argmax()]]
            while j > 0:
                j, x = int(came[j, 0]), came[j, 1]
                inputs.append(x)
            state, real_one = both.start[:, None], 0.                        # the list of inputs that came here, now with exact steps: is it a real failure?
            for x in inputs[::-1]:
                real_one, state = max(real_one, float(abs(both.apart(state, np.array([[x]]))).max())), both.step(state, np.array([[x]]))
            return said(False, "answers", at=round(float(at.max()), 4), replayed=round(real_one, 4), inputs=[round(float(x), 6) for x in inputs[::-1]], where=(centres[i[at.argmax()]], a[at.argmax()]))
        y = U.v.T
        top = most_there(y)
        room = np.maximum(top - still, 0)
        parts = np.where(corners | (far > limit) | (room <= .03 * top), 1, np.clip(np.ceil(moved / (.1 * room + 1e-300)), 1, 64)).astype(int)
        k, whole, piece, wide, sent = np.where(parts > 1)[0], parts == 1, np.arange(len(i)), h, (i, a, h)
        if len(k):                                                           # a wide piece goes along a line: it is cut there, and the network is not run again
            k = np.repeat(k, parts[k])
            j = np.concatenate([np.arange(q) for q in parts[parts > 1]])
            w = 1 / parts[k]
            x = (2 * j + 1) * w - 1
            _, less, more = finer(V, k, x, w)
            piece, i, far, y, still, moved, corners, wide = [np.concatenate([q[whole], p]) for q, p in ((piece, k), (i, i[k]), (far, far[k]), (y, along(U, k, x)), (still, less), (moved, more), (corners, corners[k]), (h, h[k]))]
            a, h = np.concatenate([a[whole], a[k] + h[k] * x]), np.concatenate([h[whole], h[k] * w])
            top = most_there(y)
        rulers = ruler(y)                                                    # from here on, each image is measured with the ruler of its own middle
        grows = larger(rulers, np.linalg.inv(there)[piece])
        still, moved = still * grows, moved * grows
        need = still + moved
        cut = (moved > .6 * (top - still)) | (far > limit)
        fails = (still >= .97 * top) & (corners | (wide < 1 / 24)) | (far > limit) & (h < 1 / 64) | cut & (h < 1e-4)
        fails &= ~np.isin(piece, piece[cut & ~fails])
        cut = np.isin(piece, piece[cut & ~fails])                            # if a part of a piece is not enough, the piece is cut in two and looked at again
        if cut.any():
            i2, a2, h2 = [q[np.unique(piece[cut])] for q in sent]
            todo.append((np.repeat(i2, 2), (a2[:, None] + h2[:, None] * np.array([-.5, .5])).ravel(), np.repeat(h2 / 2, 2)))
        if fails.any():                                                      # the ball is too large for this place
            who, first = np.unique(i[fails], return_index=True)
            part = np.where(far > limit, .7, np.clip(.9 * top / still, .3, .9))[fails]
            less = np.ones(count)
            np.minimum.at(less, i[fails], part)
            broken[who] = radius[who]
            radius[who] *= less[who]
            if radius[who].min() < 1e-3 * t:
                j = who[radius[who].argmin()]
                return said(False, "does not shrink", where=(centres[j], a[i == j][0]))
            fallen |= set(who.tolist())
            todo.append((i[fails], a[fails], h[fails]))
            k = np.where(np.isfinite(broken[:count]))[0]
            lost = cKDTree(centres[k] @ flat), k
        ok = np.where(~cut & ~fails)[0]
        if len(ok):
            worst = max(worst, float(far[ok].max()))
            back = np.linalg.inv(rulers[ok])
            y, need, top, i, a, h, to = y[ok], need[ok], top[ok], i[ok], a[ok], h[ok], np.full(len(ok), -1)

            def inside(k, j, r):
                """Do the images k go inside the balls with centres j and radii r?"""
                A = ruler(j)
                d, fits = length(A, y[k] - j), np.zeros(len(k), bool)
                q = np.where(d + .5 * need[k] < r)[0]
                fits[q] = d[q] + larger(A[q], back[k[q]]) * need[k[q]] <= r[q]
                return fits
            for tree, low in trees:
                k = np.where(to < 0)[0]
                if len(k):
                    near = low + tree.query(y[k] @ flat, k=min(6, tree.n))[1].reshape(len(k), -1)
                    for j in near.T:
                        q = np.where(to[k] < 0)[0]
                        fits = inside(k[q], centres[j[q]], radius[j[q]])
                        to[k[q[fits]]] = j[q[fits]]
            old, k = count, np.where(to < 0)[0]
            if len(k):
                new, where = settled(y[k], need[k], top[k], rulers[ok][k], back[k])
                new = k[new]
                while count + len(new) > len(centres):
                    centres, radius, broken = np.vstack([centres, np.zeros_like(centres)]), np.append(radius, np.full(len(radius), float(t))), np.append(broken, np.full(len(broken), np.inf))
                    came = np.vstack([came, came])
                j = np.arange(count, count + len(new))
                centres[j], radius[j], came[j] = y[new], top[new], np.stack([i[new], a[new]], 1)
                to[k], count = where + old, count + len(new)
            went.append((i, a, h, to))
            if count > old:                                                   # trees of growing size: each centre is moved to a new one only a few times
                low = old
                while trees and trees[-1][0].n < 2 * (count - low):
                    low = trees.pop()[1]
                trees.append((cKDTree(centres[low:count] @ flat), low))
        if time.time() - t0 > seconds or count > most:
            return said(False, "time")


def decide(both, margin, parts=(.5, .25), seconds=600., all_seconds=1200., say=lambda now: None):
    """Proved for every stream, or a list of inputs with which the program really fails, or not known in this time."""
    t0, ruler, rounds = time.time(), Ruler(both, margin), 1200
    for part in parts:
        for power in (40, 20, 10, 5):                                        # if it stretches in some places: that it shrinks in most of them
            shape = ruler.learn(part, rounds, power)
            if shape:
                break
        rounds = 400
        if shape is None:
            now = dict(part=part, proved=False, why="no ruler in which it shrinks")
        else:
            shape["t"] = roomiest(both, ruler, shape["t"])
            now = dict(part=part, power=power) | shape | cover(both, ruler, shape["t"], seconds=seconds)
            if not now["proved"] and "where" in now:
                ruler.failed(*now.pop("where"), shape["t"])
        if now["proved"]:                                                     # the same balls must refuse a wrong program
            bad = cover(spoiled(both), ruler, shape["t"], seconds=seconds)
            now |= dict(wrong_refused=not bad["proved"], wrong_why=bad["why"], wrong_at=bad.get("replayed"))
        now["all_seconds"] = round(time.time() - t0)
        say(now)
        if now["proved"] or now.get("replayed", 0) > .15 or now["all_seconds"] > all_seconds:
            break
    return now


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    found = {(r["kind"], tuple(r["seed"]), r["modes"]): r for r in json.loads((where / f"{job.get('found', 'ask_eval_found')}.json").read_text(encoding="utf8"))}
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        f = found[r["kind"], tuple(r["seed"]), 1]
        both = Both(r, f["program"])
        said = dict(kind=r["kind"], law=r["seed"][1], state=len(both.start), sampled=f["worst"])
        decide(both, max(.15 - f["worst"], .02), job.get("parts", [.5, .25]), job.get("seconds", 600), job.get("all_seconds", 1200), lambda now: print(json.dumps(said | now, default=float), flush=True))
