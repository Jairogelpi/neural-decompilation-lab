"""INV-03 (CHECKER.md, ROUNDING.md): does a recurrent network follow a program for sequences of any length, as a computer runs them?
It imports nothing of the project. Three answers: accepted, refuted (with a point in fractions), don't know. The numbers [n] are the steps of ROUNDING.md.

A certificate is a dict:
  W, b, V, c, r, o, u    network: h' = relu((h, x) W + b) V + c, output h r + o, first memory u. x in [-1, 1].
  terms, law             program: each term is a tuple of variables (0..d-1 the state z, d the input); law has a column for each state and the last for the output.
                         A coefficient means the decimal that Python prints. The program starts at z = 0.
  Q                      None, or the matrix of the coordinates of the proof: s = z Q
  nodes, on              the region of s: edges of the grid for each coordinate, and which cells belong to it
  E_terms, E             memory = E(s) + rest
  M, size                the box of the rest: |(rest M)_j| <= size_j
  k, eps, eta            steps of the induction, distance allowed between the outputs, largest error of a run in each number at each step
"""
import multiprocessing
import time
from fractions import Fraction

import numpy as np

U = 2.0 ** -53
TINY = 1e-290
BATCH = 256


def up(v, n):
    """[1] Above the exact value of an expression without subtractions that was calculated as v with at most n roundings one after another."""
    return v * (1 + (n + 2) * 2.0 ** -52) + TINY


def gamma(n):
    """[2] Above n u / (1 - n u), for n up to 100,000 (sizes are limited to 10,000)."""
    return (n + 1) * U


class Form:
    """[3] Quantities c + sum_j G_j e_j + t, with every |e_j| <= 1 and |t| <= s. c and G are taken as exact; all the rounding goes to s."""

    def __init__(self, c, G, s):
        self.c, self.G, self.s = c, G, s

    def __getitem__(self, i):
        return Form(self.c[:, i], self.G[:, :, i], self.s[:, i])

    def rows(self, n):
        more = n - self.G.shape[1]
        return self.G if not more else np.concatenate([self.G, np.zeros((len(self.c), more, self.c.shape[1]))], 1)

    def reach(self):
        """Size of the part G, and the whole size. Both from above."""
        g = up(abs(self.G).sum(1), self.G.shape[1])
        return g, up(abs(self.c) + g + self.s, 2)


def join(*forms):
    n = max(f.G.shape[1] for f in forms)
    return Form(np.concatenate([f.c for f in forms], 1), np.concatenate([f.rows(n) for f in forms], 2), np.concatenate([f.s for f in forms], 1))


def linear(f, W, b=0., bar=None):
    """[4] f W + b. `bar`: how far the true W can be from the stored one."""
    n, A, (g, whole) = len(W), abs(W), f.reach()
    s = f.s @ A + gamma(n + 2) * ((abs(f.c) + g) @ A + abs(b))
    if bar is not None:
        s = s + whole @ bar
    return Form(f.c @ W + b, f.G @ W, up(s, n + 8))


def add(f, g, sign=1):
    """[5]"""
    n = max(f.G.shape[1], g.G.shape[1])
    out = Form(f.c + sign * g.c, f.rows(n) + sign * g.rows(n), 0.)
    out.s = up(f.s + g.s + gamma(1) * (abs(out.c) + abs(out.G).sum(1)), n + 5)
    return out


def product(f, g):
    """[6] Column by column."""
    n = max(f.G.shape[1], g.G.shape[1])
    F, G, (R, _), (S, _) = f.rows(n), g.rows(n), f.reach(), g.reach()
    a, b = abs(f.c), abs(g.c)
    s = R * S + (a + R) * g.s + (b + S) * f.s + f.s * g.s + gamma(4) * (a * b + a * S + b * R)
    return Form(f.c * g.c, f.c[:, None] * G + g.c[:, None] * F, up(s, 12))


def polynomial(f, terms, law, bar=None):
    """[7] The terms one by one, and then their mix."""
    out, B, n = [], len(f.c), f.G.shape[1]
    for t in terms:
        m = Form(np.ones((B, 1)), np.zeros((B, n, 1)), np.zeros((B, 1)))
        for place, i in enumerate(t):
            m = product(m, f[[i]]) if place else f[[i]]
        out.append(m)
    return linear(join(*out), law, 0., bar)


class Symbols:
    """Which input each e_j comes from. Only to choose where to cut: a mistake here cannot make a proof false."""

    def __init__(self, B, q):
        self.cause = np.tile(np.eye(q), (B, 1, 1))

    def new(self, f, columns):
        w = abs(f.G[:, :, columns]).transpose(0, 2, 1) @ self.cause[:, :f.G.shape[1]]
        self.cause = np.concatenate([self.cause, w / (w.sum(2, keepdims=True) + 1e-300)], 1)

    def loose(self, f):
        """[8] The loose part t of each quantity becomes an e of its own, that later steps can follow."""
        B, n = f.c.shape
        G = np.concatenate([f.rows(self.cause.shape[1]), f.s[:, :, None] * np.eye(n)], 1)
        self.new(f, np.arange(n))
        return Form(f.c, G, np.zeros((B, n)))

    def relu(self, f):
        """[9] relu(a) = L a + m + m e, for any L in [0, 1] and m at least half of max(-L low, (1 - L) high)."""
        whole = up(f.reach()[0] + f.s, 1)
        slip = 4 * U * (abs(f.c) + whole) + TINY
        low, high = f.c - whole - slip, f.c + whole + slip
        mixed = ~((low >= 0) | (high <= 0))                           # with a NaN it is mixed, and the NaN stays
        L = np.where(mixed, np.clip(high / np.where(mixed, high - low, 1), 0, 1), low >= 0)
        m = np.where(mixed, up(np.maximum(-L * low, (1 - L) * high) / 2, 4), 0)
        keep, G = np.flatnonzero(mixed.any(0)), L[:, None] * f.rows(self.cause.shape[1])
        s = L * f.s + gamma(3) * (L * abs(f.c) + m + abs(G).sum(1))
        self.new(f, keep)
        return Form(L * f.c + m, np.concatenate([G, m[:, keep, None] * np.eye(f.c.shape[1])[keep]], 1), up(s, G.shape[1] + 6))


def inverse(M):
    """[10] A calculated inverse X and how far the true one can be from it."""
    X, n = np.linalg.inv(M), len(M)
    R = up(abs(np.eye(n) - M @ X) + gamma(n + 2) * (abs(M) @ abs(X) + np.eye(n)), n + 6)
    rho = float(up(R.sum(1), n).max())
    if not rho < .01:
        raise ValueError("the matrix has no safe inverse")
    return X, np.tile(up(abs(X).sum(1, keepdims=True) * rho * 1.02, n + 4), (1, n))


class Certificate:
    def __init__(self, given):
        for name in ("W", "b", "V", "c", "r", "u", "law", "E", "M", "size"):
            a = np.array(given[name], float)
            if not (np.isfinite(a).all() and abs(a).max() <= 1e12 and max(a.shape) <= 10000):
                raise ValueError(name)
            setattr(self, name, a)
        self.o, self.eps, self.eta, self.k = float(given["o"]), float(given["eps"]), float(given["eta"]), int(given["k"])
        self.terms, self.E_terms = ([tuple(int(i) for i in t) for t in given[a]] for a in ("terms", "E_terms"))
        self.nodes, self.on = [np.array(a, float) for a in given["nodes"]], np.array(given["on"], bool)
        self.d, self.n, m = len(self.nodes), len(self.u), len(self.b)
        d, n = self.d, self.n
        right = [self.W.shape == (n + 1, m), self.V.shape == (m, n), self.c.shape == self.r.shape == self.size.shape == (n,), self.M.shape == (n, n), self.law.shape == (len(self.terms), d + 1),
                 self.E.shape == (len(self.E_terms), n), self.on.shape == tuple(len(a) - 1 for a in self.nodes), all((np.diff(a) > 0).all() and abs(a).max() <= 1e12 for a in self.nodes),
                 all(0 <= i <= d for t in self.terms for i in t), all(0 <= i < d for t in self.E_terms for i in t), max(map(len, self.terms + self.E_terms)) <= 4, len(self.terms) + len(self.E_terms) <= 1000,
                 (self.size > 0).all(), 1 <= self.k <= 1000, 0 < self.eps < 1e12, 0 <= self.eta < 1, abs(self.o) <= 1e12, self.on.any()]
        if not all(right):
            raise ValueError(f"the certificate is badly made: {right}")
        self.Q = None if given["Q"] is None else np.array(given["Q"], float)
        if self.Q is not None:
            if self.Q.shape != (d, d) or not np.isfinite(self.Q).all() or abs(self.Q).max() > 1e12:
                raise ValueError("Q")
            self.P, self.P_bar = inverse(self.Q)
        self.law_bar = up(U * abs(self.law), 1)                       # [11] the decimal is at most half a step away from the stored number
        X, bar = inverse(self.M)
        self.N, self.N_bar = self.size[:, None] * X, up(self.size[:, None] * bar + U * abs(self.size[:, None] * X), 3)
        self.limits = np.append(self.size, self.eps * (1 - 2.0 ** -52))
        i = np.argwhere(self.on)
        self.low, self.high = (np.column_stack([a[i[:, j] + side] for j, a in enumerate(self.nodes)]) for side in (0, 1))

    def step(self, z, x):
        """One step of the program as it is run."""
        new = polynomial(join(z, x), self.terms, self.law, self.law_bar)
        new.s = up(new.s + self.eta, 1)
        return new

    def conditions(self, low, high, steps, start):
        """[12] The rest after `steps` steps in the coordinates of its box, and the difference of the outputs. Inputs: s, the x, and the rest (from the start, only the x)."""
        B, q = low.shape
        c = (low + high) / 2
        r = up(np.maximum(high - c, c - low), 1)
        sym, given = Symbols(B, q), Form(c, r[:, :, None] * np.eye(q), np.zeros((B, q)))
        if start:
            z, first = Form(np.zeros((B, self.d)), np.zeros((B, q, self.d)), np.zeros((B, self.d))), 0
            h = Form(np.tile(self.u, (B, 1)), np.zeros((B, q, self.n)), np.zeros((B, self.n)))
        else:
            first = self.d
            s, rest = given[np.arange(self.d)], given[np.arange(q - self.n, q)]
            z = s if self.Q is None else linear(s, self.P, 0., self.P_bar)
            h = add(sym.loose(polynomial(s, self.E_terms, self.E)), linear(rest, self.N, 0., self.N_bar))
        for t in range(steps):
            x = given[[first + t]]
            new = sym.loose(self.step(z, x))
            z = new[np.arange(self.d)]
            h = linear(sym.relu(linear(join(h, x), self.W, self.b)), self.V, self.c)
            h.s = up(h.s + self.eta, 1)
        s = z if self.Q is None else linear(z, self.Q)
        rest = linear(add(h, polynomial(s, self.E_terms, self.E), -1), self.M)
        gap = add(linear(h, self.r[:, None], self.o), new[[self.d]], -1)
        gap.s = up(gap.s + self.eta, 1)
        return join(rest, gap), sym

    def exact(self, point, steps, start):
        """The same at one point, in fractions and without errors of the run."""
        F = lambda a: [Fraction(float(v)) for v in a]
        dec = lambda v: Fraction(repr(float(v)))
        times = lambda a, M: [sum((x * Fraction(float(M[i, j])) for i, x in enumerate(a)), Fraction(0)) for j in range(M.shape[1])]

        def value(v, terms, law, read):
            mono = []
            for t in terms:
                m = Fraction(1)
                for i in t:
                    m *= v[i]
                mono.append(m)
            return [sum((m * read(law[i, j]) for i, m in enumerate(mono)), Fraction(0)) for j in range(law.shape[1])]
        p = F(point)
        if start:
            z, h, xs = [Fraction(0)] * self.d, F(self.u), p
        else:
            s, xs, w = p[:self.d], p[self.d:self.d + steps], p[self.d + steps:]
            z = s if self.Q is None else solve(self.Q, s)
            d = solve(self.M, [a * b for a, b in zip(w, F(self.size))])
            h = [a + b for a, b in zip(value(s, self.E_terms, self.E, lambda v: Fraction(float(v))), d)]
        for x in xs:
            new = value([*z, x], self.terms, self.law, dec)
            z = new[:self.d]
            a = [max(v + b, Fraction(0)) for v, b in zip(times([*h, x], self.W), F(self.b))]
            h = [v + b for v, b in zip(times(a, self.V), F(self.c))]
        s = z if self.Q is None else times(z, self.Q)
        rest = times([a - b for a, b in zip(h, value(s, self.E_terms, self.E, lambda v: Fraction(float(v))))], self.M)
        return [*rest, times(h, self.r[:, None])[0] + Fraction(self.o) - new[self.d]]

    def search(self, low, high, steps, start, end):
        """[13] Every part of the regions satisfies the conditions, or a point that does not, or neither."""
        root, seen = np.maximum(high.max(0) - low.min(0), 1e-300), 0
        while len(low):
            a, b, low, high = low[-BATCH:], high[-BATCH:], low[:-BATCH], high[:-BATCH]
            f, sym = self.conditions(a, b, steps, start)
            seen += len(a)
            share = f.reach()[1] / self.limits
            bad = ~(f.reach()[1] <= self.limits).all(1)
            sure = np.nan_to_num((abs(f.c) - f.s - abs(f.G[:, a.shape[1]:]).sum(1)) / self.limits)
            if bad.any() and sure.max() > 1 + 1e-9:                    # it seems false: only fractions can say so
                i = sure.max(1).argmax()
                point = np.clip((a[i] + b[i]) / 2, a[i], b[i])
                if any(abs(v) > Fraction(float(l)) for v, l in zip(self.exact(point, steps, start), self.limits)):
                    return dict(answer="refuted", at=point.tolist(), steps=steps, start=start, regions=seen)
            if time.time() > end:
                return dict(answer="don't know", why="time over", regions=seen, share=float(np.nan_to_num(share, nan=1e9).max()))
            a, b, row = a[bad], b[bad], np.arange(int(bad.sum()))
            if not len(a):
                continue
            worst = np.nan_to_num(share[bad], nan=1e300).argmax(1)
            weight = abs(f.G[bad][row, :, worst])[:, a.shape[1]:]
            score = np.einsum("br,brq->bq", weight, sym.cause[bad][:, a.shape[1]:f.G.shape[1]])
            score = np.nan_to_num(score / (score.sum(1, keepdims=True) + 1e-300)) + .2 * (b - a) / root
            j = score.argmax(1)
            cut = (a + b)[row, j] / 2                                  # the same number is the end of one half and the beginning of the other
            if ((cut <= a[row, j]) | (cut >= b[row, j])).any():
                return dict(answer="don't know", why="nothing left to cut", regions=seen)
            a, b = np.concatenate([a, a]), np.concatenate([b, b])
            b[row, j], a[row + len(row), j] = cut, cut
            low, high = np.concatenate([low, a]), np.concatenate([high, b])
        return dict(answer="accepted", regions=seen)

    def region(self, pieces=32, depth=5):
        """[14] The start is in the region, and a step of the program from any point of it, as it is run, falls in it."""
        if not ((self.low <= 0) & (self.high >= 0)).all(1).any():
            return False
        x = np.linspace(-1, 1, pieces + 1)
        N = len(self.low)
        a = np.column_stack([np.repeat(self.low, pieces, 0), np.tile(x[:-1], N)])
        b = np.column_stack([np.repeat(self.high, pieces, 0), np.tile(x[1:], N)])
        for _ in range(depth):
            left = []
            for i in range(0, len(a), 4096):
                low, high = a[i:i + 4096], b[i:i + 4096]
                c = (low + high) / 2
                given = Form(c, up(np.maximum(high - c, c - low), 1)[:, :, None] * np.eye(self.d + 1), np.zeros(c.shape))
                s = given[np.arange(self.d)]
                z = s if self.Q is None else linear(s, self.P, 0., self.P_bar)
                new = self.step(z, given[[self.d]])[np.arange(self.d)]
                new = new if self.Q is None else linear(new, self.Q)
                r = up(new.reach()[0] + new.s, 1)
                slip = 4 * U * (abs(new.c) + r) + TINY
                first = np.column_stack([np.searchsorted(e, v, "right") - 1 for e, v in zip(self.nodes, (new.c - r - slip).T)])
                last = np.column_stack([np.searchsorted(e, v, "left") - 1 for e, v in zip(self.nodes, (new.c + r + slip).T)])
                good = np.isfinite(r).all(1) & (first >= 0).all(1) & (last < np.array(self.on.shape)).all(1)
                boxes, which = np.unique(np.hstack([first, last]), axis=0, return_inverse=True)
                full = np.array([(v >= 0).all() and bool(self.on[tuple(slice(p, q + 1) for p, q in zip(v[:self.d], v[self.d:]))].all()) for v in boxes])
                left.append(np.flatnonzero(~(good & full[which.ravel()])) + i)
            left = np.concatenate(left)
            if not len(left):
                return True
            if len(left) > 100000:
                return False
            a, b = a[left], b[left]
            for j in range(self.d + 1):                                # what is not sure is cut in two in every direction
                cut = (a[:, j] + b[:, j]) / 2
                a, b = np.concatenate([a, a]), np.concatenate([b, b])
                b[:len(cut), j], a[len(cut):, j] = cut, cut
        return False

    def run_error(self):
        """[15] Above the error of one step of a run, for each number, with sums in any order: memory, output, variables and output of the program."""
        s = Form(np.zeros((1, self.d)), np.maximum(abs(self.low), abs(self.high)).max(0)[None, :, None] * np.eye(self.d), np.zeros((1, self.d)))
        z = (s if self.Q is None else linear(s, self.P, 0., self.P_bar)).reach()[1][0]
        h = polynomial(s, self.E_terms, self.E).reach()[1][0]
        h = np.maximum(up(h + (abs(self.N) + self.N_bar).sum(0), self.n + 2), abs(self.u))
        n, m = self.n, len(self.b)
        inside = up(np.append(h, 1.) @ abs(self.W) + abs(self.b), n + 3)
        e = up(gamma(n + 3) * inside, 2)
        memory = up((inside + e) @ abs(self.V) * gamma(m + 2) + e @ abs(self.V) + gamma(m + 2) * abs(self.c), m + 6)
        output = up(gamma(n + 2) * (h @ abs(self.r) + abs(self.o)), n + 4)
        mono = np.array([np.prod([[*z, 1.][i] for i in t]) if t else 1. for t in self.terms])
        program = up(gamma(len(self.terms) + 8) * (mono @ abs(self.law)), len(self.terms) + 8)
        return float(max(memory.max(), output, program.max(), 1e-200))   # far above what an underflow inside these products can hide


def solve(M, right):
    """y with y M = right, in fractions."""
    n = len(M)
    a = [[Fraction(float(M[i, j])) for i in range(n)] + [right[j]] for j in range(n)]
    for i in range(n):
        p = next(j for j in range(i, n) if a[j][i] != 0)
        a[i], a[p] = a[p], a[i]
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(n):
            if j != i:
                a[j] = [v - a[j][i] * w for v, w in zip(a[j], a[i])]
    return [row[-1] for row in a]


WORK = None


def share_of_work(cells):
    cert, end = WORK
    side = np.ones((len(cells), cert.k + cert.n))
    return cert.search(np.hstack([cert.low[cells], -side]), np.hstack([cert.high[cells], side]), cert.k, False, end)


def check(given, seconds=600., cores=1):
    """Everything together. `accepted` only if each of the parts is."""
    global WORK
    t0 = time.time()
    with np.errstate(all="ignore"):                                   # an infinite or a NaN never passes a comparison
        try:
            cert = Certificate(given)
        except ValueError as error:                                   # also a matrix without inverse
            return dict(answer="don't know", why=f"not a valid certificate: {error}")
        out = dict(run_error=cert.run_error())
        if not out["run_error"] <= cert.eta:
            return out | dict(answer="don't know", why="a run can make a larger error than eta")
        if not cert.region():
            return out | dict(answer="don't know", why="the region is not known to be closed")
        for t in range(1, cert.k + 1):
            a = cert.search(-np.ones((1, t)), np.ones((1, t)), t, True, t0 + seconds)
            if a["answer"] != "accepted":
                return out | a | dict(where="start")
        WORK, parts, done = (cert, t0 + seconds), np.array_split(np.random.default_rng(0).permutation(len(cert.low)), min(len(cert.low), 8 * cores)), []
        if cores == 1:
            for p in parts:
                done.append(share_of_work(p))
                if done[-1]["answer"] != "accepted":
                    break
        else:
            with multiprocessing.get_context("fork").Pool(cores) as pool:
                for a in pool.imap_unordered(share_of_work, parts):
                    done.append(a)
                    if a["answer"] != "accepted":
                        break
    regions = sum(a["regions"] for a in done)
    if done[-1]["answer"] != "accepted":
        return out | done[-1] | dict(regions=regions, where="induction")
    if len(done) != len(parts):
        return out | dict(answer="don't know", why="parts missing")
    return out | dict(answer="accepted", regions=regions, seconds=time.time() - t0)
