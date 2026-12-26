"""INV-03 (theory/WIDE_NIGHT.md, test 2): a second reading of a certificate of window.py, only with whole numbers. Nothing is rounded, and nothing is shared with window.py.
Usage: python window_check.py results/window_lag_0.json
A pair (M, s) is the matrix of whole numbers M times 2^-s.

What is checked, for each cell of the j last inputs and each cell of the k next ones: from every memory a + A e + B diag(r) s of the first cell,
(1) at each step the output is within 0.15 of the program; (2) after k steps the memory is in the set of the cell of arrival. And the same for the first j steps from the real start."""
import copy
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

UNIT, SLOPE = 30, 20
SOURCE = {"lag": "hidden_train.json", "two back": "hidden_eval_train.json"}


def whole(M):
    """Exactly the 64-bit numbers of M, as whole numbers times 2^-s."""
    f = [Fraction(float(v)) for v in np.ravel(M)]
    s = max(v.denominator.bit_length() - 1 for v in f)
    return np.array([int(v * 2 ** s) for v in f], dtype=object).reshape(np.shape(M)), s


def add(*pairs):
    s = max(q for _, q in pairs)
    return sum(M * (1 << (s - q)) for M, q in pairs), s


def dot(P, Q):
    return P[0].dot(Q[0]), P[1] + Q[1]


def total(M):
    return abs(M).sum(1) if M.shape[1] else np.zeros(len(M), object)


class Check:
    def __init__(self, certificate, net):
        c = certificate["result"]
        self.j, self.k, self.n, self.back, self.q = c["j"], c["k"], c["n"], c["back"], whole(c["q"])
        self.W, self.X, self.b, self.V = whole(np.array(net["W"])[:-1].T), whole(np.array(net["W"])[-1]), whole(net["b"]), whole(np.array(net["V"]).T)
        self.c, self.r, self.d, self.u = whole(net["c"]), whole(net["r"]), whole(net["d"]), whole(net["u"])
        self.a, self.A, self.B, self.size = (np.array(certificate[name], dtype=object) for name in ("a", "A", "B", "r"))
        n, m = self.n, len(self.B)
        self.place = n.bit_length() - 1                                 # the middle of a cell is a whole number times 2^-place, and its half width is 1 of them
        self.middle = [2 * i + 1 - n for i in range(n)]
        assert n == 1 << self.place and self.middle[0] - 1 == -n and self.middle[-1] + 1 == n and all(p + 1 == q - 1 for p, q in zip(self.middle, self.middle[1:]))   # the cells cover [-1, 1]
        assert self.a.shape == (n ** self.j, m) and self.A.shape == (n ** self.j, m, self.j) and self.size.shape == (n ** self.j, m) and (self.size > 0).all()
        # C is nearly the inverse of B. |B^-1 v| <= |C v| + lost max|v|, from B^-1 = C + (1 - C B) B^-1
        self.C = np.array([[int(round(v * 2 ** 40)) for v in row] for row in np.linalg.inv(self.B.astype(float) / 2 ** UNIT)], dtype=object)
        gap = Fraction(int(total(np.eye(m, dtype=int).astype(object) * (1 << (40 + UNIT)) - self.C.dot(self.B)).max()), 1 << (40 + UNIT))
        assert gap < 1
        lost = Fraction(int(total(self.C).max()), 1 << 40) * gap / (1 - gap)
        self.lost = -((-lost.numerator << 60) // lost.denominator)       # in units of 2^-60, up

    def steps(self, h, G, cells, first):
        """h + G e, all e in [-1, 1], through the inputs of the cells from number `first` on. The column i < len(cells) of G is the place of input i in its cell."""
        worst = Fraction(0)
        for t in range(first, len(cells)):
            here = np.zeros((1, G[0].shape[1]), dtype=object); here[0, t] = 1
            v = add(dot(self.W, h), (self.X[0] * self.middle[cells[t]], self.X[1] + self.place), self.b)
            P = add(dot(self.W, G), (self.X[0][:, None] * here, self.X[1] + self.place))
            (vM, s), PM = v, P[0]
            if P[1] < s:
                PM = PM * (1 << (s - P[1]))
            elif P[1] > s:
                vM, s = vM * (1 << (P[1] - s)), P[1]
            wide = total(PM)
            low, high = vM - wide, vM + wide
            z, Z, extra, one = np.zeros(len(vM), object), np.zeros_like(PM), [], 1 << SLOPE
            for i in range(len(vM)):                                     # all in units of 2^-(s + SLOPE + 1)
                if low[i] >= 0:
                    z[i], Z[i] = vM[i] * 2 * one, PM[i] * (2 * one)
                elif high[i] > 0:                                        # 0 <= relu(v) - g v <= top, for any g in [0, 1]: it is convex and zero at 0
                    g = int(high[i] * one // (high[i] - low[i]))
                    top = max(-g * low[i], (one - g) * high[i])
                    z[i], Z[i] = vM[i] * 2 * g + top, PM[i] * (2 * g)
                    column = np.zeros(len(vM), object); column[i] = top
                    extra.append(column)
            Z = np.column_stack([Z, *extra]) if extra else Z
            h, G = add(dot(self.V, (z, s + SLOPE + 1)), self.c), dot(self.V, (Z, s + SLOPE + 1))
            # the output minus q x(t) x(t - back), where x = (middle + e) 2^-place
            y, D = add(dot((self.r[0][None], self.r[1]), h), self.d), dot((self.r[0][None], self.r[1]), G)
            rest, old = 0, t - self.back
            if old >= 0:
                q, sq = int(self.q[0]), self.q[1] + 2 * self.place
                p1, p0 = self.middle[cells[t]], self.middle[cells[old]]
                y = add(y, (np.array([-q * p1 * p0], object), sq))
                less = np.zeros((1, D[0].shape[1]), object)
                less[0, t] -= q * p0
                less[0, old] -= q * p1
                D, rest = add(D, (less, sq)), Fraction(abs(q), 1 << sq)
            worst = max(worst, Fraction(int(abs(y[0][0])), 1 << y[1]) + Fraction(int(total(D[0])[0]), 1 << D[1]) + rest)
        return h, G, worst

    def arrives(self, h, G, cells):
        """How large the rest is, as a part of the one allowed."""
        j, T = self.j, len(cells)
        to = int(np.ravel_multi_index(cells[T - j:], (self.n,) * j))
        less = np.zeros((len(self.B), G[0].shape[1]), object)
        less[:, T - j:T] = self.A[to]
        v, D = add(h, (-self.a[to], UNIT)), add(G, (-less, UNIT))
        largest = Fraction(int(abs(v[0]).max()), 1 << v[1]) + Fraction(int(total(D[0]).max()), 1 << D[1])
        more = largest * Fraction(self.lost, 1 << 60)
        one, all_ = dot((self.C, 40), v), dot((self.C, 40), D)
        one, all_ = abs(one[0]), total(all_[0]) if one[1] == all_[1] else None
        if all_ is None:
            p, q = dot((self.C, 40), v), dot((self.C, 40), D)
            one, all_, s = (abs(p[0]) * (1 << max(0, q[1] - p[1]))), total(q[0]) * (1 << max(0, p[1] - q[1])), max(p[1], q[1])
        else:
            s = 40 + v[1]
        return max((Fraction(int(f + g), 1 << s) + more) * Fraction(1 << UNIT, int(size)) for f, g, size in zip(one, all_, self.size[to]))

    def block(self, cells):
        old = int(np.ravel_multi_index(cells[:self.j], (self.n,) * self.j))
        G = np.column_stack([self.A[old] * (1 << UNIT), np.zeros((len(self.B), self.k), object), self.B * self.size[old]])
        h, G, worst = self.steps((self.a[old], UNIT), (G, 2 * UNIT), cells, self.j)
        return self.arrives(h, G, cells), worst

    def start(self, cells):
        h, G, worst = self.steps(self.u, (np.zeros((len(self.B), self.j), object), 0), cells, 0)
        return self.arrives(h, G, cells), worst


def work(kind, first):
    """The largest of each number, with all the combinations that begin with the cell `first`."""
    global CHECK
    T, best = CHECK.j + CHECK.k if kind == "block" else CHECK.j, (Fraction(0), Fraction(0))
    count = 0
    for more in itertools.product(range(CHECK.n), repeat=T - len(first)):
        got = getattr(CHECK, kind)(first + more)
        best, count = tuple(map(max, best, got)), count + 1
    return best, count


def read(certificate, net):
    global CHECK
    CHECK = Check(certificate, net)
    n, j, k = CHECK.n, CHECK.j, CHECK.k
    zero = abs(sum(Fraction(f) * Fraction(g) for f, g in zip(net["r"], net["u"])) + Fraction(net["d"][0]))
    jobs = [("start", (i,)) for i in range(n)] + [("block", c) for c in itertools.product(range(n), repeat=min(3, j + k - 1))]
    with ProcessPoolExecutor(os.cpu_count()) as pool:                    # by fork: each one has the certificate
        rows = list(pool.map(work, *zip(*jobs), chunksize=4))
    count = {kind: sum(c for (q, _), (_, c) in zip(jobs, rows) if q == kind) for kind in ("start", "block")}
    assert count == dict(start=n ** j, block=n ** (j + k))
    rest, out = (max(b[i] for b, _ in rows) for i in (0, 1))
    limit = Fraction(3, 20)
    return dict(accepted=bool(rest <= 1 and out <= limit and zero <= limit), rest=float(rest), output=float(out / limit), output_before_any_input=float(zero / limit), **count)


if __name__ == "__main__":
    import multiprocessing
    import time
    multiprocessing.set_start_method("fork")
    path = Path(sys.argv[1])
    certificate = json.loads(path.read_text(encoding="utf8"))
    c = certificate["result"]
    net = next(r["net"] for r in json.loads((path.parent / SOURCE[c["task"]]).read_text(encoding="utf8")) if (r["task"], r["seed"]) == (c["task"], c["seed"]))
    out = {}
    for name in ("as it is", "program times 1.2", "one rest 1 % of its size", "one weight + 0.5"):
        t0, some, other = time.perf_counter(), copy.deepcopy(certificate), copy.deepcopy(net)
        if name == "program times 1.2":
            some["result"]["q"] = 1.2
        if name == "one rest 1 % of its size":
            some["r"][100][0] //= 100
        if name == "one weight + 0.5":
            other["W"][0][0] += .5
        out[name] = read(some, other) | dict(seconds=round(time.perf_counter() - t0))
        print(name, json.dumps(out[name]), flush=True)
    path.with_name(path.stem + "_check.json").write_text(json.dumps(out, indent=1), encoding="utf8")
