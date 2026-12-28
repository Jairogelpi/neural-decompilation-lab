"""INV-03 (theory/UNIVERSAL.md): the shortest program inside the certificate of decompile.py, and the proof that no shorter one exists in its language.
Language: sums of products of the last inputs, y = sum of c * x[t - a] * x[t - b] * ...; its size is the number of terms.
From above: the bands of the certificate, for all inputs and lengths. From below: a few real sequences kill all the programs without some terms, whatever their numbers (Lean, few_sequences_kill).
The two meet by hitting sets: a program has to hold one term of each killed family."""
import itertools
import json
import math
import sys
import time
from fractions import Fraction

import numba as nb
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

import decompile as D

EPS = .15


def language(ages, degree):
    return [t for d in range(degree + 1) for t in itertools.combinations_with_replacement(range(ages + 1), d)]


def words(terms, c):
    name = lambda t: "*".join("x(t)" if a == 0 else f"x(t-{a})" for a in t) or "1"
    return " + ".join(f"{v:g}" + ("" if not t else " " + name(t)) for t, v in zip(terms, c)) or "0"


def values(terms, w):
    """w: the last inputs, the newest first."""
    return np.column_stack([np.prod(w[:, list(t)], 1) if t else np.ones(len(w)) for t in terms]) if terms else np.zeros((len(w), 0))


# ---------------------------------------------------------------- from above

@nb.njit(cache=True, parallel=True)
def bands(jobs, base, first, y0, D0, slack, table, degree, c):
    """The largest distance between program and network in each combination and step. table: the ages of each term, -1 for none."""
    T, out = len(base), np.zeros((len(jobs), len(base)))
    half = 1. / base
    for job in nb.prange(len(jobs)):
        cell = D.digits(jobs[job], base)
        mid = (2 * cell + 1) / base - 1
        for t in range(first, T):
            y, L, more = y0[job, t], D0[job, t].copy(), slack[job, t]
            for q in range(len(c)):
                p, far, known = 1., 1., True
                for a in table[q]:
                    if a > t:
                        known = False                                    # before the start the inputs are zero
                    elif a >= 0:
                        p, far = p * mid[t - a], far * (abs(mid[t - a]) + half[t - a])
                if not known:
                    continue
                y -= c[q] * p
                lines = 0.
                for i in range(degree):
                    a = table[q, i]
                    if a < 0:
                        continue
                    g = half[t - a]
                    for o in range(degree):
                        if o != i and table[q, o] >= 0:
                            g *= mid[t - table[q, o]]
                    L[t - a] -= c[q] * g
                    lines += abs(g)
                more += abs(c[q]) * (max(0., far - abs(p) - lines) + 1e-12)
            out[job, t] = abs(y) + np.abs(L).sum() + more + 1e-12
    return out


def bound(cert, terms, c):
    """For all inputs and every length: how far program and network can be. Also where."""
    degree = max([len(t) for t in terms] + [1])
    table = np.array([list(t) + [-1] * (degree - len(t)) for t in terms], int).reshape(len(terms), degree)
    c, j = np.array(c, float), cert["j"]
    late = bands(np.arange(len(cert["band"][0])), cert["base"], j, *cert["band"], table, degree, c)[:, j:]
    soon = bands(np.arange(len(cert["band0"][0])), cert["first"], 0, *cert["band0"], table, degree, c)
    return max(float(late.max()), float(soon.max())), late


# ---------------------------------------------------------------- from below

class Seen:
    """Answers of the network to real sequences from its start. Short numbers, so that they can be calculated again with fractions."""
    def __init__(self, net, ages, rng, runs=60000):
        self.net, self.ages, x = net, ages, []
        long = ages + 3
        x = np.round(D.inputs((runs, long), rng) * 64) / 64
        y = D.answers(net, x)
        keep = rng.integers(0, long, runs)                                # the step that is looked at; short lengths too
        pad = np.concatenate([np.zeros((runs, ages)), x], 1)
        self.w = np.array([pad[i, t:t + ages + 1][::-1] for i, t in enumerate(keep)])
        self.y, self.x, self.t = y[np.arange(runs), keep], x, keep

    def best(self, terms, all_values):
        """The numbers of these terms with the least largest error over the sequences, and the sequences that force it."""
        F, n = all_values[:, terms], len(terms)
        use = np.arange(0, len(F), len(F) // 300)
        for _ in range(60):
            A = np.block([[F[use], -np.ones((len(use), 1))], [-F[use], -np.ones((len(use), 1))]])
            s = linprog(np.r_[np.zeros(n), 1.], A, np.r_[self.y[use], -self.y[use]], bounds=[(-50, 50)] * n + [(0, None)], method="highs")
            if s.status:
                raise RuntimeError(s.message)
            e = abs(self.y - F @ s.x[:n])
            if s.x[n] > EPS or e.max() <= s.x[n] + 1e-6:
                break
            use = np.union1d(use, np.argpartition(-e, 40)[:40])
        m = -s.ineqlin.marginals
        weight = m[:len(use)] - m[len(use):]
        return s.x[:n], float(s.x[n]), float(e.max()), [(int(i), float(v)) for i, v in zip(use, weight) if abs(v) > 1e-9]


def shortest(net, cert, ages, degree, rng, seconds=900., say=None):
    t0, terms = time.perf_counter(), language(ages, degree)
    seen, N = Seen(net, ages, rng), len(terms)
    F, killed, tried = values(terms, seen.w), [], {}

    def least(s):
        if s not in tried:
            tried[s] = seen.best(sorted(s), F)
        return tried[s]
    whole = frozenset(range(N))
    c, low, err, _ = least(whole)
    if low > EPS:
        return dict(found=False, why="no program of this language, of any size", language=N, least_error=low, killed=[dict(without=[], error=low)])
    over = lambda s: least(s)[1] > EPS
    grow = lambda s: _grow(s, whole, over, rng)
    for m in range(N):                                                    # which terms has every program to hold?
        if over(whole - {m}):
            killed.append(frozenset({m}))
    if say:
        say(f"  {N} terms, needed by every program: {[terms[next(iter(k))] for k in killed]}, {time.perf_counter() - t0:.0f}s")
    while time.perf_counter() - t0 < seconds:
        if killed:
            A = np.array([[m in k for m in range(N)] for k in killed], float)
            r = milp(np.ones(N) + 1e-3 * np.array([len(t) for t in terms]), constraints=LinearConstraint(A, 1, np.inf), integrality=np.ones(N), bounds=Bounds(0, 1))
            s = frozenset(np.flatnonzero(r.x > .5).tolist())
        else:
            s = frozenset()
        if say:
            say(f"  at least {len(s)} terms; trying {[terms[m] for m in sorted(s)]}: error {least(s)[1]:.4f}")
        if not over(s):
            break
        killed.append(whole - grow(s))
    else:
        return dict(found=False, why="time", at_least=len(s), language=N)
    c, low, err, _ = least(s)
    names, nice, sure = [terms[m] for m in sorted(s)], None, None
    for places in range(5):                                               # the roundest numbers that are proved
        q = np.round(c, places)
        b = bound(cert, names, q)[0]
        if b <= EPS:
            nice, sure = q, b
            break
    b = bound(cert, names, c)[0]
    return dict(found=True, proved=sure is not None, program=words(names, nice if sure is not None else c), terms=len(s), bound=sure if sure is not None else b, least_error_seen=low,
                language=N, only_this_form=all(len(k) == 1 for k in killed) and len(killed) == len(s), killed=[dict(one_of=[terms[m] for m in sorted(k)][:12], size=len(k), error=least(whole - k)[1]) for k in killed],
                seconds=round(time.perf_counter() - t0, 1)), dict(terms=names, c=nice if sure is not None else c, whole=whole, sets=killed, least=least, names=terms, seen=seen)


def _grow(s, whole, over, rng):
    """The widest set of terms, with s inside, that is still not enough: it kills more."""
    s = set(s)
    for m in rng.permutation(sorted(whole - s)):
        if over(frozenset(s | {int(m)})):
            s.add(int(m))
    return frozenset(s)


# ---------------------------------------------------------------- the killed families again, with fractions

def exact_answer(net, x):
    W, X, b, V, c0, r0, d0, u = [[[Fraction(float(v)) for v in row] for row in np.atleast_2d(m)] for m in net]
    h, dot = u[0], lambda p, q: sum(map(lambda f, g: f * g, p, q))
    for v in x:
        z = [max(dot(W[i], h) + X[0][i] * Fraction(float(v)) + b[0][i], Fraction(0)) for i in range(len(W))]
        h = [dot(V[i], z) + c0[0][i] for i in range(len(V))]
    return dot(r0[0], h) + d0[0][0]


def null(rows):
    """A vector w, not zero, with w @ rows = 0, with fractions. rows: one more than its columns."""
    M = [list(q) for q in zip(*rows)]                                     # one equation for each term
    n, lead, at = len(rows), [], 0
    for col in range(n):
        p = next((i for i in range(at, len(M)) if M[i][col] != 0), None)
        if p is None:
            continue
        M[at], M[p] = M[p], M[at]
        M[at] = [v / M[at][col] for v in M[at]]
        for i in range(len(M)):
            if i != at and M[i][col] != 0:
                M[i] = [v - M[i][col] * o for v, o in zip(M[i], M[at])]
        lead.append(col)
        at += 1
    free = [q for q in range(n) if q not in lead]
    return M, lead, free


def exact_kill(net, seen, terms, points):
    """sum w f = 0 for every term and sum w y > eps sum |w|: then no numbers are good for these terms. Everything with fractions."""
    ids = [i for i, _ in points]
    f = [[math.prod((Fraction(float(seen.w[i, a])) for a in t), start=Fraction(1)) for t in terms] for i in ids]
    M, lead, free = null(f)
    if not free:
        return None
    w = [Fraction(0)] * len(ids)
    for q in free:
        w[q] = Fraction(points[q][1]).limit_denominator(10 ** 9)
    for row, col in zip(M, lead):
        w[col] = -sum(row[q] * w[q] for q in free)
    assert all(sum(w[i] * f[i][q] for i in range(len(ids))) == 0 for q in range(len(terms)))
    y = [exact_answer(net, seen.x[i, :seen.t[i] + 1]) for i in ids]
    left, right = abs(sum(a * b for a, b in zip(w, y))), sum(map(abs, w))
    return dict(error=float(left / right), kills=left > Fraction(3, 20) * right, sequences=[seen.x[i, :seen.t[i] + 1].tolist() for i in ids]) if right else None


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        job = json.loads(arg)
        net, rng = D.load(job["file"], job["task"], job["seed"]), np.random.default_rng(0)
        out, cert = D.certify(net, job["cells"], job["k"], rng)
        print(json.dumps(out), flush=True)
        got = shortest(net, cert, job.get("ages", 3), job.get("degree", 3), rng, say=print)
        got, more = got if isinstance(got, tuple) else (got, None)
        print(json.dumps(got), flush=True)
        if more:
            for k in more["sets"]:
                left = [m for m in sorted(more["whole"] - k)]
                print("  killed with fractions:", exact_kill(net, more["seen"], [more["names"][m] for m in left], more["least"](more["whole"] - k)[3]), flush=True)
