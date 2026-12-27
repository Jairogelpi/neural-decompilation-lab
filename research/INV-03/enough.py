"""INV-03 (theory/COMMON.md): a finite number of runs, known before, proves a small program against a network for every input and every length.
Any network of smooth pieces is analytic: its real values fix it also a little way into the complex numbers, up to a distance that the weights tell. Such a function of few variables cannot hide anything between enough points (Bernstein 1912; Ehlich and Zeller 1964).
The network is ordinary code: (memory, input) -> memory, with sums, products and curves. The same code runs with numbers and with the bounds of this file, so there is nothing here about any kind of network.

Program: z' = law(z, x), answer = out(z, x), all z in [-1, 1]. Lens: a polynomial F(z, x1 .. xb), only for the proof: the memory of the network b inputs after the program was at z.
Proved, for every point u = (z, x1 .. xb, x) of the box and every rest e with |e| <= r in one fixed norm:
  network(lens(z, x1 .. xb) + e, x) = lens(law(z, x1), x2 .. x) + e',  |e'| <= miss + stretch r + bend r^2 <= r.
So the network never leaves the program (Lean, `nest_holds`)."""
import heapq
import math

import numpy as np
from scipy.fft import dct

SAFE = 1 + 1e-9


def softmax(v):
    v = np.exp(v - v.real.max(0))
    return v / v.sum(0)


NUMBERS = dict(tanh=np.tanh, logistic=lambda v: 1 / (1 + np.exp(-v)), softmax=softmax)


def curve(name, v):
    return v.curve(name) if hasattr(v, "curve") else NUMBERS[name](v)


def join(*q):
    return type(q[0]).join(q) if hasattr(q[0], "curve") else np.concatenate(q)


def code(net):
    """The networks of gates.py as ordinary code: (memory, input) -> memory. Numbers go in columns."""
    W, X, b, V, c, _, _, _, kind = net
    tanh, soft = (lambda v: curve("tanh", v)), (lambda v: curve("logistic", v))
    X, b, c = X if X.ndim == 2 else X[:, None], b[:, None], c[:, None]
    n = W.shape[1]
    if kind == 1:
        return lambda h, x: V @ tanh(W @ h + X @ x + b) + c

    def gru(h, x):
        g = soft(W[:2 * n] @ h + X[:2 * n] @ x + b[:2 * n])
        new = tanh(W[2 * n:] @ (g[:n] * h) + X[2 * n:] @ x + b[2 * n:])
        return new + g[n:] * (h - new)

    def lstm(h, x):
        k = n // 2
        v = W @ h + X @ x + b
        g = soft(v[:3 * k])
        cell = g[:k] * h[k:] + g[k:2 * k] * tanh(v[3 * k:])
        return join(g[2 * k:] * tanh(cell), cell)
    return gru if kind == 2 else lstm


def nodes(M):
    return np.cos(np.pi * (np.arange(M) + .5) / M)


def cheb(x, n):
    """T_0 .. T_(n-1) of the points x, one row for each. For all real x, not only in [-1, 1]."""
    T = np.ones((n,) + np.shape(x), np.result_type(x, float))
    if n > 1:
        T[1] = x
    for k in range(2, n):
        T[k] = 2 * x * T[k - 1] - T[k - 2]
    return T


def value(C, bases):
    """A table of numbers C (rows, n1, .., nq) at a grid: bases[j] is (nj, points of variable j)."""
    for j, B in enumerate(bases):
        C = np.moveaxis(np.tensordot(C, B, (1, 0)), -1, C.ndim - 1)
    return C


def table(V):
    """From values on a grid of `nodes` to the numbers of the terms."""
    for j in range(1, V.ndim):
        V = dct(V, type=2, axis=j) / V.shape[j]
        V[(slice(None),) * j + (0,)] /= 2
    return V


WAYS = np.exp(np.linspace(-4., 1.4, 28))                                   # log rho: how far one variable goes into the complex numbers


MOST = dict(tanh=(1, .7699, 2, 4.086), logistic=(.25, .09623, .125, .1278), softmax=(.5, .64, 1.83, 7.2))
# softmax, for any k changes a, b, .. of at most 1: part i is logistic(-g), g = log(sum of the others) - itself. The first slope of g is at most 2, and the next are the joint
# cumulants of the changes under the others: at most 1, 1 and 4 / 3 + 3. So .25 2, .0963 4 + .25, .125 8 + .0963 6 + .25 and .1278 16 + .125 24 + .0963 11 + .25 4.34.


ZONES = 60000


def length(v):
    return np.linalg.norm(v, axis=0)


class Near:
    """Quantities that are functions of a few variables in [-1, 1]: their values at a grid of Chebyshev nodes, and how far the polynomial through them can be from the quantity (e, one part for the nodes of each variable). V: rows .. x grid, e: rows .. x variables."""
    __array_ufunc__ = None

    def __init__(self, V, e, degree=None):
        self.V, self.e, self.q, self.seen, self.near = V, e, e.shape[-1], None, None
        self.degree = degree                                                 # of an exact polynomial, in each variable; None if it is not known to be one

    def variable(M, j):
        """Variable j, on a grid of M nodes."""
        V = nodes(M[j]).reshape((1,) + tuple(M[j] if i == j else 1 for i in range(len(M))))
        return Near(np.broadcast_to(V, (1,) + tuple(M)), np.zeros((1, len(M))), np.eye(len(M), dtype=int)[j])

    def constant(c, M):
        return Near(np.broadcast_to(np.reshape(c, np.shape(c) + (1,) * len(M)), np.shape(c) + tuple(M)), np.zeros(np.shape(c) + (len(M),)))

    def bounds(self):
        """For each row: the largest real value; and the size and the imaginary part when variable j goes a way into the complex numbers and the others stay real."""
        if self.seen is None:
            row = self.V.shape[:-self.q]
            C = abs(table(self.V.reshape((-1,) + self.V.shape[-self.q:])))
            A, I = np.zeros((2, len(C), self.q, len(WAYS)))
            for j in range(self.q):
                S = C.sum(tuple(i + 1 for i in range(self.q) if i != j))
                k = np.outer(np.arange(S.shape[1]), WAYS)
                A[:, j], I[:, j] = S @ np.cosh(k), S @ np.sinh(k)
            self.seen = S.sum(1).reshape(row), A.reshape(row + A.shape[1:]), I.reshape(row + A.shape[1:])
        return self.seen

    def zones(self, high=False):
        """In each of ZONES small parts of the box: the value in the middle, and how far the others of that part can be from it. high: only the part that is the same in all."""
        if self.near is None:
            row, M = self.V.shape[:-self.q], self.V.shape[-self.q:]
            C, N = table(self.V.reshape((-1,) + M)), int(ZONES ** (1 / self.q))
            h, a = np.pi / 2 / N, (np.arange(N) + .5) * np.pi / N            # with the angle as variable each term is a cosine
            cos, sin = [np.cos(np.outer(np.arange(n), a)) for n in M], [-np.arange(n)[:, None] * np.sin(np.outer(np.arange(n), a)) for n in M]
            size = sum(np.arange(n).reshape((n,) + (1,) * (self.q - 1 - j)) for j, n in enumerate(M))
            far = (abs(C) * size ** 2).reshape(len(C), -1).sum(1)[:, None] * h * h / 2 + self.e.sum(-1).reshape(-1, 1)
            middle = value(C, cos).reshape(len(C), -1)
            for j in range(self.q):
                far = far + h * abs(value(C, cos[:j] + [sin[j]] + cos[j + 1:])).reshape(len(C), -1)
            self.near = middle.reshape(row + (-1,)), (far * SAFE + 1e-12).reshape(row + (-1,))
        return self.near

    def most(self, zones=False):
        """At most the size of each number, with one row for each of the first. zones: in each part of the box."""
        top = self.bounds()[0] + self.e.sum(-1)
        if zones:
            top = np.minimum(abs(self.zones()[0]) + self.zones()[1], top[..., None]) if self.V.ndim - self.q < 4 else top[..., None]
        return top.reshape((len(self.V), -1) + top.shape[self.e.ndim - 1:])

    def bend(self, name, k, w=0., zones=False):
        """The largest k-th slope of a curve; with zones, where the quantity can be in each one, and up to w from there."""
        if name == "softmax" or not zones:
            return MOST[name][k - 1]
        a, far = self.zones()
        return FROM[name][k - 1][(100 * np.clip((abs(a) - far)[:, None] - w, 0, 19.99)).astype(int)]

    def done(V, size, e, degree=None):
        """A new quantity from its values at the nodes, its size on the ways, and what its parts were already wrong. With M nodes the distance is at most 4 size rho^-M rho / (rho - 1) (Bernstein), and the nodes of other variables make it at most 1 + 2/pi log M times larger. A polynomial of degree under M is not wrong at all."""
        q, before = e.shape[-1], 1.
        new = np.zeros(np.broadcast_shapes(size.shape[:-1], e.shape))
        for j, M in enumerate(V.shape[-q:]):
            if M > 1 and not (degree is not None and degree[j] < M):         # one node: nothing here moves with this variable
                new[..., j] = before * (4 * size[..., j, :] * np.exp(-WAYS * M) / (1 - np.exp(-WAYS))).min(-1)
                before *= 1 + 2 / np.pi * np.log(M)
        return Near(V, (new + e) * SAFE + 1e-14, degree if degree is not None and (degree < np.array(V.shape[-q:])).all() else None)

    def wide(self, o):
        """Ordinary numbers in the shape of the rows."""
        o = np.asarray(o, float)
        o = o[..., 0] if o.ndim > 1 else o
        return o.reshape(o.shape + (1,) * (self.V.ndim - self.q - o.ndim)) if o.ndim else o

    def __getitem__(self, k):
        return Near(self.V[k], self.e[k], self.degree)

    def new(self, k):
        """One more axis, number k of the rows."""
        return Near(np.expand_dims(self.V, k), np.expand_dims(self.e, k))

    def join(p):
        degrees = [v.degree for v in p]
        return Near(np.concatenate([v.V for v in p]), np.concatenate([v.e for v in p]), None if any(q is None for q in degrees) else np.max(degrees, 0))

    def __rmatmul__(self, W):
        return Near(np.tensordot(W, self.V, (1, 0)), np.tensordot(abs(W), self.e, (1, 0)))

    def __add__(self, o):
        if isinstance(o, Near):
            return Near(self.V + o.V, self.e + o.e, None if self.degree is None or o.degree is None else np.maximum(self.degree, o.degree))
        o = self.wide(o)
        V = self.V + o.reshape(o.shape + (1,) * self.q)
        return Near(V, np.broadcast_to(self.e, V.shape[:-self.q] + (self.q,)), self.degree)
    __radd__ = __add__

    def __neg__(self):
        return Near(-self.V, self.e, self.degree)

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o

    def __mul__(self, o):
        if not isinstance(o, Near):
            o = self.wide(o)
            return Near(self.V * o.reshape(o.shape + (1,) * self.q), self.e * abs(o).reshape(o.shape + (1,)), self.degree)
        (r, a, _), (s, b, _) = self.bounds(), o.bounds()
        return Near.done(self.V * o.V, a * b, self.e * (s + o.e.sum(-1))[..., None] + o.e * r[..., None])
    __rmul__ = __mul__

    def still(self, m):
        k = self.V.ndim - self.q
        return Near(np.zeros(self.V.shape[:k] + (m,) + self.V.shape[k:]), np.zeros(self.e.shape[:-1] + (m, self.q)))

    def sum(self):
        """Over the first axis."""
        return Near(self.V.sum(0, keepdims=True), self.e.sum(0, keepdims=True))

    def curve(self, name):
        I = self.bounds()[2]
        if name == "softmax":
            y = I.max(0, keepdims=True)
            return Near.done(NUMBERS[name](self.V), np.where(y < 1.55, 1 / np.cos(np.minimum(y, 1.55)), np.inf) + 0 * I, .5 * self.e.max(0, keepdims=True) + 0 * self.e)
        y = I if name == "tanh" else I / 2                                   # logistic(v) = (1 + tanh(v / 2)) / 2
        size = np.where(y < 1.55, np.maximum(1, np.tan(np.minimum(y, 1.55))), np.inf)
        return Near.done(NUMBERS[name](self.V), size if name == "tanh" else (1 + size) / 2, self.e * (1 if name == "tanh" else .25))


def from_there():
    """For each curve and k: the largest k-th slope at any distance of at least 0, .01, .02 .. from 0."""
    v = np.linspace(0, 20, 20001)
    t, s = np.tanh(v), 1 / (1 + np.exp(-v))
    a, b = 1 - t * t, s * (1 - s)
    slopes = dict(tanh=(a, -2 * t * a, a * (6 * t * t - 2), a * t * (16 - 24 * t * t)), logistic=(b, b * (1 - 2 * s), b * (1 - 6 * b), b * (1 - 2 * s) * (1 - 12 * b)))
    # each slope is at most 16 times the first one, so between two points .001 apart it changes less than .009 times the first one
    return {name: [np.maximum.accumulate((abs(q) + .02 * p[0] * 1.001)[::-1])[::-1][:-1].reshape(2000, 10).max(1) for q in p] for name, p in slopes.items()}


FROM = from_there()


class Jet:
    """A quantity and how it moves with the memory in m directions: d has one more axis in its rows. As many times as wanted. d = None: it does not move."""
    __array_ufunc__ = None

    def __init__(self, f, d=None):
        self.f, self.d = f, d

    def low(self):
        """The same, moved one time less."""
        return Jet(self.f, None if self.d is None or self.d.d is None else self.d.low()) if self.order() > 1 else Jet(self.f)

    def order(self):
        return 0 if self.d is None else 1 + self.d.order()

    def each(self, g):
        return Jet(g(self.f), None if self.d is None else self.d.each(g))

    def __getitem__(self, k):
        return self.each(lambda v: v[k])

    def new(self):
        """One more axis for a direction, before those in which it already moves."""
        return self.each(lambda v, k=self.f.V.ndim - self.f.q: v.new(k))

    def join(p):
        if all(v.d is None for v in p):
            return Jet(Near.join([v.f for v in p]))
        m = next(v for v in p if v.d is not None).d.f.V.shape[p[0].f.V.ndim - p[0].f.q]
        still = lambda v: Jet(v.f.still(m))
        return Jet(Near.join([v.f for v in p]), Jet.join([still(v) if v.d is None else v.d for v in p]))

    def __rmatmul__(self, W):
        return self.each(lambda v: W @ v)

    def __neg__(self):
        return self.each(lambda v: -v)

    def __add__(self, o):
        if not isinstance(o, Jet):
            return Jet(self.f + o, self.d)
        return Jet(self.f + o.f, self.d if o.d is None else o.d if self.d is None else self.d + o.d)
    __radd__ = __add__

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o

    def __mul__(self, o):
        if not isinstance(o, Jet):
            return self.each(lambda v: v * o)
        one = None if self.d is None else self.d * down(o, self.order() - 1).new()
        two = None if o.d is None else o.d * down(self, o.order() - 1).new()
        return Jet(self.f * o.f, one if two is None else two if one is None else one + two)
    __rmul__ = __mul__

    def curve(self, name):
        if self.d is None:
            return Jet(self.f.curve(name))
        t = self.low().curve(name)
        if name == "softmax":
            mean = (t.new() * self.d).each(lambda v: v.sum())
            return Jet(t.f, t.new() * (self.d - mean))
        return Jet(t.f, (1 - t * t if name == "tanh" else t - t * t).new() * self.d)


class Tube:
    """A quantity when the memory is lens + B y with |y| <= r: a Jet with its slopes up to some order (1, 2 or 3), and at most `left` (rows, one for each r) that they do not say. What is left is bounded with the real size of the change of each row, so nothing grows with the number of directions. With r of shape (sizes, 1) and left (rows, sizes, 1), `left` is found for each part of the box (Near.zones): a curve is not at its most bent place everywhere at once."""
    __array_ufunc__ = None

    def __init__(self, j, left, r):
        self.j, self.left, self.r = j, left, r

    def sizes(self):
        """At most: the value without rest, and what each slope adds."""
        out, v, k = [], self.j, 0
        while v is not None:
            top = np.linalg.norm(v.f.most(self.r.ndim > 1), axis=1)[:, None]
            out.append(top * self.r ** k / math.factorial(k))
            v, k = v.d, k + 1
        return out

    def short(a, b, order):
        """The product of two sums of parts by degree, only up to that degree."""
        return [sum((a[i] * b[k - i] for i in range(k + 1) if i < len(a) and k - i < len(b)), 0. * (a[0] + b[0])) for k in range(order + 1)]

    def __getitem__(self, k):
        return Tube(self.j[k], self.left[k], self.r)

    def join(p):
        return Tube(Jet.join([v.j for v in p]), np.concatenate([np.broadcast_to(v.left, v.left.shape[:1] + np.broadcast_shapes(*[q.left.shape[1:] for q in p])) for v in p]), p[0].r)

    def __rmatmul__(self, W):
        return Tube(W @ self.j, np.tensordot(abs(W), self.left, (1, 0)), self.r)

    def __neg__(self):
        return Tube(-self.j, self.left, self.r)

    def __add__(self, o):
        return Tube(self.j + o.j, self.left + o.left, self.r) if isinstance(o, Tube) else Tube(self.j + o, self.left, self.r)
    __radd__ = __add__

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o

    def __mul__(self, o):
        if not isinstance(o, Tube):
            return Tube(self.j * o, self.left * (abs(o).reshape(abs(o).shape + (1,) * (self.left.ndim - np.ndim(o))) if np.ndim(o) else abs(float(o))), self.r)
        a, b, j = self.sizes(), o.sizes(), self.j * o.j
        return Tube(j, (sum(a) + self.left) * (sum(b) + o.left) - sum(Tube.short(a, b, j.order())), self.r)
    __rmul__ = __mul__

    def curve(self, name):
        part, left, order = self.sizes(), self.left, self.j.order()
        if name == "softmax":                                                # it looks at all the rows: the largest change of any of them
            left, *part = [np.broadcast_to(v.max(0), left.shape) for v in [left] + part]
        part[0] = 0 * left
        w, out, power = sum(part) + left, 0., [1. + 0 * left]
        for k in range(1, order + 1):
            power = Tube.short(power, part, order)
            out = out + self.j.f.bend(name, k, 0., self.r.ndim > 1) / math.factorial(k) * (w ** k - sum(power))
        return Tube(self.j.curve(name), out + self.j.f.bend(name, order + 1, w, self.r.ndim > 1) / math.factorial(order + 1) * w ** (order + 1), self.r)


def down(v, n):
    while v.order() > n:
        v = v.low()
    return v


def grow(shape, rho):
    """The size of each term when variable j goes to the ellipse rho[j] (sum of its half axes). rho may have more axes at the end."""
    a = np.ones((1,) + np.shape(rho)[1:])
    for n, p in zip(shape, rho):
        s = np.cosh(np.arange(n).reshape((n,) + (1,) * np.ndim(p)) * np.log(p))
        a = (a[:, None] * s[None]).reshape((-1,) + a.shape[1:])
    return a


def poly(C, z):
    """The polynomial C (rows, exponents of each variable) of quantities z, each with one row and real values in [-1, 1]."""
    q, M = z[0].q, z[0].V.shape[-z[0].q:]
    C0, V = C.reshape(len(C), -1), C.reshape(C.shape + (1,) * q)
    with np.errstate(over="ignore", invalid="ignore"):
        size = abs(C0) @ grow(C.shape[1:], np.stack([ring(*v.bounds()[1:])[0].ravel() for v in z]))
    size = np.where(np.isfinite(size), size, np.inf).reshape(len(C), q, len(WAYS))
    wrong = np.concatenate([v.e for v in z])
    if wrong.sum(1).max() > 1e-3:                                            # the slope below is for real values in [-1, 1]; half more for this little out of it
        size = size + np.inf
    slope = np.stack([np.tensordot(abs(C).sum(tuple(i + 1 for i in range(len(z)) if i != j)), np.arange(C.shape[j + 1]) ** 2., (1, 0)) for j in range(len(z))], 1)
    for j in range(len(z) - 1, -1, -1):                                      # one variable at a time, and only on the axes of the grid where it changes
        one = z[j].V[0]
        one = one[tuple(slice(0, 1) if s == 0 else slice(None) for s in one.strides)]
        T = cheb(one, C.shape[j + 1])
        V = np.einsum("r...i{0},i{0}->r...{0}".format("".join("ABCDEFGH"[i] for i in range(q))), V, T) if one.shape == V.shape[-q:] else (V * T).sum(j + 1)
    exact = None if any(v.degree is None for v in z) else sum((n - 1) * v.degree for v, n in zip(z, C.shape[1:]))
    return Near.done(np.broadcast_to(V, (len(C),) + M), size, 1.5 * slope @ wrong, exact)


def enough(f, M, least, most):
    """f on a grid with as many nodes as needed for its distance to be at most `least`: f(M) gives the quantity and its distance, by variables. None if more than `most` points are needed."""
    M = list(M)
    while np.prod(M, dtype=float) <= most:
        F, e = f(M)
        e = np.where(np.isfinite(e), e, np.inf)
        if e.sum() <= least:
            return F, float(e.sum()), int(np.prod(M))
        for j in range(len(M)):
            if e[j] > least / len(M):
                M[j] += min(max(1, int(np.log(e[j] * len(M) / least) / 1.4)), 1 + M[j] // 3) if len(M) > 4 and np.isfinite(e[j]) else min(int(M[j] * .3) + 1, 8)  # with many variables, no more nodes than are needed
    return None


def largest(C, slack, fine=5):
    """The largest length of the vector (rows of C) in all the box, from its terms. High terms are only added up; the rest is looked at on a grid, and between its points it can only be 1 / cos(pi / 2 fine) higher in each variable (Ehlich and Zeller)."""
    size = np.linalg.norm(C.reshape(len(C), -1), axis=0).reshape(C.shape[1:])
    keep, lost = list(C.shape[1:]), 0.
    while True:                                                              # leave out the cheapest slice while there is slack
        box = tuple(slice(0, n) for n in keep)
        best = min(((size[box[:j] + (n - 1,) + box[j + 1:]].sum() / np.log(n / (n - 1)), j) for j, n in enumerate(keep) if n > 1), default=None)
        if best is None:
            break
        j, n = best[1], keep[best[1]]
        cost = size[box[:j] + (n - 1,) + box[j + 1:]].sum()
        if lost + cost > slack:
            break
        lost, keep[j] = lost + cost, n - 1
    low = C[(slice(None),) + tuple(slice(0, n) for n in keep)]
    grid = [max(fine * (n - 1), 1) for n in keep]
    factor = np.prod([1 / np.cos(np.pi / (2 * fine)) if n > 1 else 1. for n in keep])
    return low, keep, grid, factor, lost


def lengths(C, slack, norm, fine=6, chunk=200000):
    """`largest`, done: an upper bound for norm(function) in all the box. norm takes (rows, points)."""
    while True:
        low, keep, grid, factor, lost = largest(C, slack, fine)
        if fine <= 4 or np.prod(grid, dtype=float) * len(C) < 1.5e8:         # a coarser grid is as sure, only less exact
            break
        fine -= 1
    bases = [cheb(nodes(g), n) for g, n in zip(grid, keep)]
    top, first = 0., bases[0]
    size = max(1, int(chunk // max(np.prod(grid[1:]), 1)))
    for i in range(0, first.shape[1], size):
        top = max(top, norm(value(low, [first[:, i:i + size]] + bases[1:]).reshape(len(C), -1)).max())
    return float(top * factor + lost) * SAFE, int(np.prod(grid))


def peak(C, slack, norm, close=.03, most=5000):
    """At most norm(function) in all the box, and with many variables much nearer to it than `lengths`. In a part of the box the function is flat but for the terms of degree 2 and more, that are added up; a norm of a flat function is largest at a corner. Only the part that could be the largest is cut, by its most bent variable. Sure whenever it stops."""
    C, *_, lost = largest(C, slack)
    q = C.ndim - 1
    flat = [(0,) * q] + [tuple(int(i == j) for i in range(q)) for j in range(q) if C.shape[j + 1] > 1]
    corners = np.array(np.meshgrid(*[[-1., 1.]] * (len(flat) - 1), indexing="ij")).reshape(len(flat) - 1, -1) if len(flat) > 1 else np.zeros((0, 1))
    still = [np.array([np.cos(np.pi / 2 * k) for k in range(n)]) for n in C.shape[1:]]
    half = {n: [table(cheb(side / 2 + nodes(n) / 2, n)) for side in (-1, 1)] for n in set(C.shape[1:])}      # the terms of a function in one half, from those in the whole

    def look(C):
        each = norm(C.reshape(len(C), -1)).reshape(C.shape[1:]).copy()
        for k in flat:
            each[k] = 0.
        value = C[(slice(None),) + flat[0]][:, None] + (np.stack([C[(slice(None),) + k] for k in flat[1:]], 1) @ corners if len(flat) > 1 else 0.)
        bent = [(each.sum(tuple(i for i in range(q) if i != j)) * np.arange(C.shape[j + 1])).sum() for j in range(q)]
        middle = C
        for w in still[::-1]:
            middle = middle @ w
        return float(norm(value).max() + each.sum()), float(norm(middle[:, None])[0]), int(np.argmax(bent))
    top, seen, j = look(C)
    parts, count = [(-top, 0, j, C)], 0
    while count < most:
        top, _, j, C = heapq.heappop(parts)
        if -top <= seen * (1 + close) + slack:
            heapq.heappush(parts, (top, -1, j, C))
            break
        for S in half[C.shape[j + 1]]:
            child = np.moveaxis(np.tensordot(C, S, (j + 1, 0)), -1, j + 1)
            a, b, k = look(child)
            seen, count = max(seen, b), count + 1
            heapq.heappush(parts, (-a, count, k, child))
    return (-parts[0][0] + lost) * SAFE, count


def ring(A, I):
    """The ellipse that holds every complex number of size of real part A and imaginary part I at most."""
    w = A + 1j * I
    return np.abs(w + np.sqrt(w * w - 1 + 0j))
