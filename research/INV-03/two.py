"""INV-03 (theory/COMMON.md, section 12): two answers for any small network, by a finite search (Lean, `two_answers`).
The network and a program run together. Where they can be is covered with small boxes, from the real start: each box and each small part of the inputs goes to some boxes, a little larger than needed (the room). When no new box appears, that is a proof for every length. If a box is reached where the answers are too far apart, the path to it is a list of inputs, and it is replayed.
The network is only code (E.curve, E.join): relu, tanh, gates. Nothing here asks it to forget, or an error to shrink in one step.
Usage: python two.py '{"seed": 1, "laws": 2, "modes": 2, "out": "two_dev"}'    (torch, cloud only)
       python two.py '{"nets": "two_dev", "first": 0, "last": 1}'"""
import itertools
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numba as nb
import numpy as np

import enough as E

SIZE = {"relu": (2, 24), "tanh": (2, 16), "gru": (2, 2), "lstm": (2, 1)}     # numbers of memory, units (of each gate)


class Range:
    """Quantities in many boxes at once: the value v in the middle of each box, how far it can be from there in the box (e), and the same for the slopes in each direction (g, ge). Rows .. x boxes; slopes: rows x directions x boxes."""
    __array_ufunc__ = None

    def __init__(self, v, e, g, ge):
        self.v, self.e, self.g, self.ge = v, e, g, ge

    def __getitem__(self, k):
        return Range(self.v[k], self.e[k], self.g[k], self.ge[k])

    def join(q):
        q = [Range(*np.broadcast_arrays(r.v, r.e), *np.broadcast_arrays(r.g, r.ge)) for r in q]
        return Range(*[np.concatenate(p) for p in zip(*[(r.v, r.e, r.g, r.ge) for r in q])])

    def __rmatmul__(self, W):
        A, t = abs(W), lambda M, v: np.tensordot(M, v, (1, 0))
        return Range(t(W, self.v), t(A, self.e), t(W, self.g), t(A, self.ge))

    def __neg__(self):
        return Range(-self.v, self.e, -self.g, self.ge)

    def __add__(self, o):
        if isinstance(o, Range):
            return Range(self.v + o.v, self.e + o.e, self.g + o.g, self.ge + o.ge)
        return Range(self.v + o, self.e, self.g, self.ge)
    __radd__ = __add__

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return -self + o

    def __mul__(self, o):
        if not isinstance(o, Range):
            a = abs(np.asarray(o, float))
            return Range(self.v * o, self.e * a, self.g * (o[:, None] if np.ndim(o) > 1 else o), self.ge * (a[:, None] if np.ndim(o) > 1 else a))
        up = lambda q: q[:, None]
        one = lambda a, b: (up(a.v) * b.g, up(abs(a.v)) * b.ge + up(a.e) * (abs(b.g) + b.ge))
        (g, ge), (f, fe) = one(self, o), one(o, self)
        return Range(self.v * o.v, abs(self.v) * o.e + self.e * (abs(o.v) + o.e), g + f, ge + fe)
    __rmul__ = __mul__

    def softmax(self):
        """Each part grows with its own row and falls with the others; its slope is s (g - sum of s g)."""
        lo, hi, top = self.v - self.e, self.v + self.e, (self.v + self.e).max(0)
        a, b, m = np.exp(lo - top), np.exp(hi - top), np.exp(self.v - top)
        s, low, high = m / m.sum(0), a / (a + b.sum(0) - b), b / (b + a.sum(0) - a)
        S = Range(s, np.maximum(high - s, s - low), self.g, self.ge)
        up, G, A = (lambda q: q[:, None]), self.g, self.ge
        mean, far = (up(s) * G).sum(0), (up(s) * A + up(S.e) * (abs(G) + A)).sum(0)
        D, F = G - mean, A + far
        return Range(s, S.e, up(s) * D, up(s) * F + up(S.e) * (abs(D) + F))

    def curve(self, name):
        if name == "softmax":
            return self.softmax()
        lo, hi = self.v - self.e, self.v + self.e
        if name == "relu":
            v, low, high = np.maximum(self.v, 0), 1. * (lo > 0), 1. * (hi > 0)
            a, b = np.maximum(lo, 0), np.maximum(hi, 0)
        elif name == "tanh":
            v, a, b = np.tanh(self.v), np.tanh(lo), np.tanh(hi)
            s = lambda q: 1 - q * q
            low, high = np.minimum(s(a), s(b)), np.where((lo < 0) & (hi > 0), 1., np.maximum(s(a), s(b)))
        else:
            f = lambda q: 1 / (1 + np.exp(-q))
            v, a, b = f(self.v), f(lo), f(hi)
            s = lambda q: q * (1 - q)
            low, high = np.minimum(s(a), s(b)), np.where((lo < 0) & (hi > 0), .25, np.maximum(s(a), s(b)))
        mid, far = ((low + high) / 2)[:, None], ((high - low) / 2)[:, None]
        return Range(v, np.maximum(b - v, v - a), mid * self.g, abs(mid) * self.ge + far * (abs(self.g) + self.ge))

    def reach(self, half):
        """The largest distance of each row from its middle value, in boxes of these half sizes (directions x boxes or 1): the slopes, or what the values say, if it is less."""
        return np.minimum(((abs(self.g) + self.ge) * half[None]).sum(1), self.e) * (1 + 1e-9) + 1e-12


def variables(mid, half):
    n, k = mid.shape
    one = np.broadcast_to(np.eye(n)[:, :, None], (n, n, k))
    return Range(mid, np.broadcast_to(half, mid.shape), one, np.zeros((n, n, 1)))


E.NUMBERS["relu"] = lambda v: np.maximum(v, 0)


# --- laws and networks

def law(rng, modes):
    """With one mode, a number that keeps a part of itself, and one term as answer. With two, words that change the mode for ever, and in each mode another law."""
    word = lambda c: float(np.round(c, 2))
    if modes > 1:
        while True:
            go = np.vstack([np.arange(modes), rng.integers(0, modes, (2, modes))])
            if (np.linalg.matrix_power((go[:, :, None] == np.arange(modes)).sum(0), 8) > 0).all() and len({tuple(g) for g in go}) == 3:
                break
    else:
        go = np.zeros((1, 1), int)
    return dict(go=go.tolist(), keep=[word(rng.uniform(.2, .6) * rng.choice([-1, 1])) for _ in range(modes)], sign=[int(rng.choice([-1, 1])) for _ in range(modes)],
                out=[str(q) for q in rng.choice(["a", "ax", "aa"], modes, replace=False)], size=[word(rng.uniform(.6, 1) * rng.choice([-1, 1])) for _ in range(modes)])


def follow(rule, x, w):
    """The right answer after each input. x, w: (runs, times)."""
    go, keep, sign, size, out = (np.array(rule[k]) for k in ("go", "keep", "sign", "size", "out"))
    q, z, y = np.zeros(len(x), int), np.zeros(len(x)), []
    for t in range(x.shape[1]):
        q = go[w[:, t], q]
        z = keep[q] * z + sign[q] * (1 - abs(keep[q])) * x[:, t]
        y.append(size[q] * np.select([out[q] == k for k in ("a", "ax", "aa")], [z, z * x[:, t], z * z]))
    return np.array(y).T


def pushes(rng, *shape):
    return rng.uniform(-1.4, 1.4, shape).clip(-1, 1)


def words(rng, n, *shape, still=.7):
    return np.where(rng.random(shape) < still, 0, rng.integers(0, n, shape)) if n > 1 else np.zeros(shape, int)


def told(x, w, n):
    """What the network hears: the number, and a 1 for word 1, 2 .."""
    return np.vstack([x[None]] + [1. * (w == k)[None] for k in range(1, n)])


def step_of(kind, p):
    """(memory, input) -> memory: a net with one inner layer, or gates."""
    c, soft, tanh = E.curve, (lambda v: E.curve("logistic", v)), (lambda v: E.curve("tanh", v))
    inner = lambda q, h, x: p["W"][q] @ h + p["X"][q] @ x + p["b"][q]
    n = len(p["W"]) // {"gru": 3, "lstm": 4}.get(kind, 1)
    if kind in ("relu", "tanh"):
        return lambda h, x: p["V"] @ c(kind, inner(slice(None), h, x)) + p["o"]
    if kind == "gru":
        def gru(h, x):
            r, k = soft(inner(slice(0, n), h, x)), soft(inner(slice(n, 2 * n), h, x))
            new = tanh(p["W"][2 * n:] @ (r * h) + p["X"][2 * n:] @ x + p["b"][2 * n:])
            return new + k * (h - new)
        return gru

    def lstm(h, x):
        v = [p["W"][i * n:(i + 1) * n] @ h[:p["W"].shape[1]] + p["X"][i * n:(i + 1) * n] @ x + p["b"][i * n:(i + 1) * n] for i in range(4)]
        cell = soft(v[0]) * h[n:] + soft(v[1]) * tanh(v[3])
        return E.join(soft(v[2]) * tanh(cell), cell)
    return lstm


def network(r):
    """step for a number and a word; first memory, c, off, number of words."""
    p, n = {q: np.array(v) for q, v in r["net"].items()}, len(r["rule"]["go"])
    f = step_of(r["kind"], p)

    def step(h, x, w):
        if isinstance(x, Range):
            return f(h, E.join(x, *[0. * x + float(w == k) for k in range(1, n)]))
        return f(h, told(x, w, n))
    return step, p["u"][:, 0], p["c"][:, 0], float(p["d"][0, 0]), n


def opened(r):
    """Any network of the results: those of this file, and those of sealed.py and kinds.py, that hear only a number."""
    if "u" in r["net"] and r["kind"] in SIZE:
        return network(r)
    if isinstance(r["net"], dict):
        import kinds
        f, first, c, off = kinds.network(r)
    else:
        W, X, b, V, o, c, off, first, k = [np.array(q) if isinstance(q, list) else q for q in r["net"]]
        f = E.code((W, X, b, V, o, None, None, None, k)) if k else lambda h, x: V @ E.curve("relu", W @ h + X[:, None] @ x + b[:, None]) + o[:, None]
    return lambda h, x, w: f(h, x if isinstance(x, Range) else x[None]), first, c, off, 1


def train(job):
    kind, rule, seed, steps, noise = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    old, join = dict(E.NUMBERS), E.join
    E.NUMBERS.update(tanh=torch.tanh, logistic=torch.sigmoid, relu=torch.relu)
    E.join = lambda *q: torch.cat(q)
    (N, m), words_, t0, rng, T = SIZE[kind], len(rule["go"]), time.perf_counter(), np.random.default_rng(seed), 20
    rows, wide = {"gru": 3 * m, "lstm": 4 * m}.get(kind, m), m if kind == "lstm" else N
    size = dict(W=(rows, wide), X=(rows, words_), b=(rows, 1), u=(N, 1), c=(N, 1), d=(1, 1)) | (dict(V=(N, m), o=(N, 1)) if kind in ("relu", "tanh") else {})

    def loss(p, runs):
        g = np.random.default_rng(rng.integers(2 ** 62))
        x, w = g.uniform(-1, 1, (runs, T)), words(g, words_, runs, T, still=g.choice([.3, .7, .95], (runs, 1)))
        x[::4] = np.sign(x[::4])
        y, v = torch.tensor(follow(rule, x, w)), torch.tensor(np.stack([told(a, b, words_) for a, b in zip(x.T, w.T)]))
        h, step, e = p["u"].expand(-1, runs), step_of(kind, p), 0.
        for t in range(T):
            h = step(h, v[t])
            if noise:
                h = h + noise * torch.tensor(g.uniform(-1, 1, tuple(h.shape)))
            q = (p["c"][:, 0] @ h + p["d"][0, 0] - y[:, t]) ** 2
            e = e + q.mean() + (q ** 2).mean().sqrt()                       # the rare large errors count too
        return e / T

    def start():
        return {q: (torch.randn(*s, dtype=torch.float64) * (.3 if q in "bgudo" else (s[1] + 1) ** -.5)).requires_grad_() for q, s in size.items()}

    def learn(p, steps):
        o = torch.optim.Adam(p.values(), 1e-2)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            o.zero_grad()
            loss(p, 256).backward()
            torch.nn.utils.clip_grad_norm_(p.values(), 1.)
            o.step()
            plan.step()
        return p
    p = learn(min([learn(start(), 1500) for _ in range(8)], key=lambda q: float(loss(q, 4000).detach())), steps)
    E.NUMBERS.update(old)
    E.join = join
    r = dict(kind=kind, rule=rule, seed=seed, noise=noise, net={q: v.detach().numpy().tolist() for q, v in p.items()})
    g = np.random.default_rng(9)
    x, w = pushes(g, 4000, 200), words(g, words_, 4000, 200, still=.95)      # ten times longer than in training, and modes that last
    return r | dict(error=float(abs(played(network(r), x, w) - follow(rule, x, w)).max()), seconds=round(time.perf_counter() - t0))


def played(net, x, w):
    step, first, c, off, _ = net
    h, y = np.repeat(first[:, None], len(x), 1), []
    for t in range(x.shape[1]):
        h = step(h, x[:, t], w[:, t])
        y.append(c @ h + off)
    return np.array(y).T


# --- the program: modes, one number, and short formulas

def visited(net, many=20000, long=50, seed=0):
    step, first, _, _, n = net
    rng, h = np.random.default_rng(seed), np.repeat(first[:, None], many, 1)
    for _ in range(long):
        h = step(h, ends(rng, many), words(rng, n, many, still=.5))
    return h


def ends(rng, many):
    x = pushes(rng, many)
    return np.where(rng.random(many) < .3, np.sign(x), x)


def find_modes(net, H, long=60):
    """Two memories are in the same mode if the same inputs make them the same. Nobody says how many there are. Gives `which`, or None."""
    step, _, _, _, n = net
    rng, size = np.random.default_rng(5), np.sqrt(H.var(1).sum())
    futures = [(pushes(rng, long), np.full(long, w)) for w in range(n)] + [(pushes(rng, long), words(rng, n, long, still=.5)) for _ in range(3)]

    def after(h):
        out = []
        for x, w in futures:
            g = h
            for a, b in zip(x, w):
                g = step(g, np.full(h.shape[1], a), np.full(h.shape[1], b))
            out.append(g)
        return np.concatenate(out)
    marks = []
    for m in after(H[:, :400]).T:
        if all(np.linalg.norm(m - q) > .02 * size for q in marks):
            marks.append(m)
        if len(marks) > 8:
            return None
    at = np.stack([np.linalg.norm(after(H[:, :4000]) - m[:, None], axis=0) for m in marks]).argmin(0)
    marks = [m for i, m in enumerate(marks) if (at == i).mean() > .01]       # a memory seen on its way from one mode to another is not a mode

    def which(h):
        far = np.stack([np.linalg.norm(after(h) - m[:, None], axis=0) for m in marks])
        return np.where(far.min(0) < .02 * size, far.argmin(0), -1)
    return which, len(marks)


def terms(z, x, degree):
    """z: numbers x runs."""
    return np.array([np.prod([v ** i for v, i in zip([*z, x], e)], axis=0) for e in powers(degree, len(z))])


def powers(degree, numbers=1):
    """The products of the numbers and the input, the shortest first."""
    return [e for s in range(degree + 1) for e in sorted(itertools.product(range(s + 1), repeat=numbers + 1), reverse=True) if sum(e) == s]


def fitted(z, x, y, degree, cut=3e-3, rounds=12):
    """A short formula of z and x: least squares with more weight where it is worst (Lawson), and without the terms that say nothing."""
    F, w, keep = terms(z, x, degree), np.ones(len(y)) / len(y), None
    keep = np.ones(len(F), bool)
    for _ in range(3):
        w = np.ones(len(y)) / len(y)
        for _ in range(rounds):
            A = (F[keep] * w) @ F[keep].T + 1e-9 * np.eye(keep.sum())
            c = np.linalg.solve(A, (F[keep] * w) @ y)
            e = abs(c @ F[keep] - y)
            w = w * (e / e.max() + .02)
            w /= w.sum()
        out = np.zeros(len(F))
        out[keep] = c
        if not (abs(c) < cut).any():
            break
        keep = abs(out) >= cut
    return out * (abs(out) >= cut)


def program(net, H, which, K, degree, say, numbers=1):
    """In each mode one number of the memory, or two: the directions in which the next answers move most, between -1 and 1. Then the laws, from the network's own runs."""
    step, first, c, off, n = net
    q = which(H)
    if (q < 0).mean() > .03 or min(np.bincount(q[q >= 0], minlength=K)) < 100:
        return say("no clear modes", np.bincount(q + 1, minlength=K + 1).tolist())
    go, see, rng = np.zeros((n, K), int), [], np.random.default_rng(2)
    for w, k in itertools.product(range(n), range(K)):
        h = H[:, q == k][:, :1500]
        to = which(step(h, ends(rng, h.shape[1]), np.full(h.shape[1], w)))
        count = np.bincount(to[to >= 0], minlength=K)
        if count.max() < .95 * len(to):
            return say("the next mode depends on the number", w, k, np.bincount(to + 1, minlength=K + 1).tolist())
        go[w, k] = count.argmax()
    tests = pushes(rng, 12, 3), words(rng, n, 12, 3, still=.5)
    for k in range(K):
        h = H[:, q == k]
        F = []
        for x, w in zip(*tests):
            g = h
            for a, b in zip(x, w):
                g = step(g, np.full(h.shape[1], a), np.full(h.shape[1], b))
                F.append(c @ g)
        F = np.array(F)
        v = np.linalg.eigh(np.cov(F))[1][:, :-numbers - 1:-1].T @ (F - F.mean(1)[:, None])
        v = np.linalg.lstsq(np.vstack([h, np.ones(h.shape[1])]).T, v.T, rcond=None)[0].T  # as plain directions of the memory
        lo, hi = np.quantile(v[:, :-1] @ h, [0, 1], axis=1)[:, :, None]
        see.append((v[:, :-1] * 2 / (hi - lo) / 1.05, -(hi + lo) / (hi - lo) / 1.05))
    laws, outs = {}, {}
    for k, w in itertools.product(range(K), range(n)):
        h = H[:, q == k]
        h = h[:, rng.integers(0, h.shape[1], 6000)]
        x, k2 = ends(rng, 6000), go[w, k]
        z, g = see[k][0] @ h + see[k][1], step(h, x, np.full(6000, w))
        laws[k, w], outs[k, w] = np.array([fitted(z, x, y, degree) for y in see[k2][0] @ g + see[k2][1]]), fitted(z, x, c @ g + off, degree)
    k0 = int(which(first[:, None])[0])
    return dict(go=go, laws=laws, outs=outs, k0=k0, z0=see[k0][0] @ first + see[k0][1][:, 0], degree=degree, numbers=numbers) if k0 >= 0 else say("the first memory has no mode")


def polish(net, p, rounds=600, long=24):
    """All the formulas together, so that the program run alone stays near the network: Adam on real sequences, with most weight where it is worst (torch, only to propose)."""
    import torch
    torch.set_num_threads(1)
    n, K = p["go"].shape
    rng, names = np.random.default_rng(4), list(itertools.product(range(K), range(n)))
    q = [torch.tensor(np.stack([p[what][k] for k in names]), requires_grad=True) for what in ("laws", "outs")]
    masks, z0, go = [v.detach() != 0 for v in q], torch.tensor(p["z0"], dtype=torch.float64, requires_grad=True), torch.tensor(p["go"])
    o = torch.optim.Adam(q + [z0], 4e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, rounds)
    X, W = np.array([[ends(rng, 6000) for _ in range(long)]])[0].T, np.stack([words(rng, n, 6000, still=a) for a in rng.choice([.3, .7, .95], long)], 1)
    Y, X, W = torch.tensor(played(net, X, W)), torch.tensor(X), torch.tensor(W)
    hard, es = torch.arange(0), torch.tensor(powers(p["degree"], p["numbers"]))
    for i in range(rounds):
        some = torch.cat([torch.tensor(rng.integers(0, 6000, 256)), hard])
        x, w, y = X[some], W[some], Y[some]
        k, z, far = torch.full((len(some),), p["k0"]), z0.expand(len(some), -1), []
        for t in range(long):
            v, at = torch.cat([z, x[:, t:t + 1]], 1), k * n + w[:, t]
            F = torch.stack([(v ** e).prod(1) for e in es], 1)
            far.append((q[1][at] * masks[1][at] * F).sum(1) - y[:, t])
            k, z = go[w[:, t], k], (q[0][at] * masks[0][at] * F[:, None]).sum(2).clip(-1.5, 1.5)
        far = torch.stack(far).abs()
        o.zero_grad()
        ((far ** 8).mean() + 1e-24).pow(1 / 8).backward()
        o.step()
        plan.step()
        hard = some[far.detach().max(0).values.argsort(descending=True)[:128]].unique()
    laws, outs = [(v.detach() * m).numpy() for v, m in zip(q, masks)]
    return p | dict(laws=dict(zip(names, laws)), outs=dict(zip(names, outs)), z0=z0.detach().numpy())


def run(p, x, w):
    """The program alone."""
    k, z, y = np.full(len(x), p["k0"]), np.repeat(p["z0"][:, None], len(x), 1), []
    for t in range(x.shape[1]):
        F, a, new = terms(z, x[:, t], p["degree"]), np.zeros(len(x)), np.zeros(z.shape)
        for (m, v), C in p["laws"].items():
            i = (k == m) & (w[:, t] == v)
            a[i], new[:, i] = p["outs"][m, v] @ F[:, i], C @ F[:, i]
        k, z = p["go"][w[:, t], k], new.clip(-9, 9)
        y.append(a)
    return np.array(y).T


def ranged(C, degree, z, x):
    """The formulas C (one for each row) of ranges."""
    C, es, pows = np.atleast_2d(C), powers(degree, len(z.v)), []
    for v in [*[z[i:i + 1] for i in range(len(z.v))], x]:
        pows.append([None, v])
        for _ in range(degree - 1):
            pows[-1].append(pows[-1][-1] * v)
    used = [i for i in range(1, len(es)) if C[:, i].any()]
    rows = []
    for i in used:
        a = [p[k] for p, k in zip(pows, es[i]) if k]
        for b in a[1:]:
            a[0] = a[0] * b
        rows.append(a[0])
    return (C[:, used] @ Range.join(rows) if used else np.zeros((len(C), 1)) @ x) + C[:, :1]


# --- the search

def directions(net, H, ahead=8):
    """The memory in other coordinates, V (h - middle): directions that do not move together in real memories, ordered by what they do to the next answers; and that effect. A box can be large in a direction that does little."""
    step, _, c, _, n = net
    rng, m = np.random.default_rng(3), len(H)
    h = H[:, rng.integers(0, H.shape[1], 3000)]
    J, W = np.repeat(np.eye(m)[None], h.shape[1], 0), np.outer(c, c)
    for _ in range(ahead):
        x, w = ends(rng, h.shape[1]), words(rng, n, h.shape[1], still=.6)
        D = np.stack([(step(h + 1e-6 * e[:, None], x, w) - step(h - 1e-6 * e[:, None], x, w)) / 2e-6 for e in np.eye(m)], 1).transpose(2, 0, 1)
        J, h = D @ J, step(h, x, w)
        a = np.einsum("o,noa->na", c, J)
        W = W + a.T @ a / len(a)
    L = np.linalg.cholesky(np.cov(H) + 1e-9 * np.trace(np.cov(H)) * np.eye(m))
    w, U = np.linalg.eigh(L.T @ W @ L)
    return np.linalg.solve(L.T, U[:, ::-1]).T, np.sqrt(np.maximum(w[::-1], 0))


def together(net, p, back=None, many=8000, long=30, seed=8):
    """Memories of the network, with the node (see `nodes`; only the mode, if `back` is None) and the number that the program has at that moment."""
    step, first, _, _, n = net
    rng, h, k, z, out = np.random.default_rng(seed), np.repeat(first[:, None], many, 1), np.full(many, p["k0"]), np.repeat(p["z0"][:, None], many, 1), []
    at = None if back is None else nodes(p, back)[0]
    for t in range(1, long):
        x, w, new, old = ends(rng, many), words(rng, n, many, still=.5), np.zeros(z.shape), k
        for (m, v), C in p["laws"].items():
            i = (k == m) & (w == v)
            new[:, i] = C @ terms(z[:, i], x[i], p["degree"])
        h, k, z = step(h, x, w), p["go"][w, k], new.clip(-9, 9)
        if t < 9 or t > 20:
            node = k if at is None else np.array([[at[(min(t, START), *((a, b) if back else (int(p["go"][b, a]),)))] for b in range(n)] for a in range(p["go"].shape[1])])[old, w]
            out.append((h, node, z))
    return [np.concatenate(q, -1) for q in zip(*out)]


def beside(net, p, w, mode, v, V, back, centre, S):
    """From a box, one step. v: the memory in the coordinates V, how far the program's number is from what the memory says (S), and the input. Gives how far the answers are, and the same coordinates after the step."""
    step, _, c, off, _ = net
    m, to = len(V), p["go"][w][mode]
    y, d, u = v[:m], v[m:m + 1], v[m + 1:]
    z = S[mode][:-1][None] @ y + S[mode][-1] + d
    g = step(back @ y + centre[:, None], u, w)
    after = V @ (g + -centre[:, None])
    return c[None] @ g + off - ranged(p["outs"][mode, w], p["degree"], z, u), Range.join([after, ranged(p["laws"][mode, w], p["degree"], z, u) - S[to][:-1][None] @ after - S[to][-1]])


def sized(net, p, V, back, centre, S, H, k, size, most, rounds=12):
    """Half the side of a box in each direction (memory, difference, input), so that each one adds about `size` to the doubt after one step. In the directions of the memory the program goes with the network, and only what bends adds: those boxes can be large."""
    rng = np.random.default_rng(6)
    i = rng.integers(0, H.shape[1], 400)
    Y, x, w, k = V @ (H[:, i] - centre[:, None]), ends(rng, 400) * .9, words(rng, net[4], 400, still=.4), k[i]
    half, top = np.r_[most[:-1] / 4, size, .1], np.r_[most, .5]

    def doubt(half):
        out = np.zeros(400)
        for mode, q in set(zip(k.tolist(), w.tolist())):
            j = np.flatnonzero((k == mode) & (w == q))
            a, b = beside(net, p, q, mode, variables(np.vstack([Y[:, j], 0 * x[None, j], x[None, j]]), half[:, None]), V, back, centre, S)
            out[j] = a.reach(half[:, None])[0] + 2 * b[len(V):].reach(half[:, None])[0]
        return np.quantile(out, .9)
    for _ in range(rounds):
        now = doubt(half)
        adds = np.array([now - doubt(np.where(np.arange(len(half)) == j, 1e-9, half)) for j in range(len(half))])
        half = np.minimum(half * np.clip((2 * size / np.maximum(adds, 1e-12)) ** .7, .3, 2), top)
    return half


@nb.njit(cache=True)
def put(table, keys, come, got, front, lo, hi, lift):
    """All the boxes between lo and hi of each run; the ones not known yet go to the list, with the run that found them. Each box enters once."""
    last, dims = len(table) - 1, len(lift)
    for r in range(lo.shape[1]):
        at = lo[:, r].copy()
        while True:
            key = front
            for d in range(dims):
                key += at[d] << lift[d]
            j = (key * 0x9E3779B97F4A7C1 >> 20) & last
            while table[j] != -1 and table[j] != key:
                j = (j + 1) & last
            if table[j] == -1:
                if got == len(keys):
                    return got + 1
                table[j], keys[got], come[got] = key, key, r
                got += 1
            d = 0
            while d < dims and at[d] == hi[d, r]:
                at[d] = lo[d, r]
                d += 1
            if d == dims:
                break
            at[d] += 1
    return got


def search(net, p, limit=.15, size=.01, most=2e7, seconds=300., batch=60000):
    """Where the network and a program of one number can be together. `size`: how much half a box can move the answers, more or less; the least number of boxes is what makes it fast (Lean, `least_looks`). The room, a tenth of it: a noise that the network is allowed in each number of its memory, each step.
    Gives proved, or the list of inputs that leads to answers too far apart."""
    (_, first, c, _, n), m, t0, room = net, len(net[1]), time.time(), min(1e-3, size / 10)
    H, k, (z,) = together(net, p)
    V, centre = directions(net, H)[0], (H.max(1) + H.min(1)) / 2
    back, Y, S = np.linalg.inv(V), V @ (H - centre[:, None]), {}
    for mode in range(p["go"].shape[1]):
        i = k == mode
        S[mode] = np.linalg.lstsq(np.vstack([Y[:, i], np.ones(i.sum())]).T, z[i], rcond=None)[0] if i.sum() > 50 else np.zeros(m + 1)
    d = z - sum((k == mode) * (S[mode][:-1] @ Y + S[mode][-1]) for mode in S)
    far = np.append(abs(Y).max(1), max(abs(d).max(), .1))
    half = sized(net, p, V, back, centre, S, H, k, size, far / 2)
    half, parts = half[:-1], int(np.ceil(1 / half[-1]))
    room_ = np.append(abs(V).sum(1), max(abs(q[:-1] @ V).sum() for q in S.values())) * room + 1e-9
    x_half, spread, mid = 1 / parts, np.arange(parts) * 2 / parts - 1 + 1 / parts, np.zeros(m + 1)
    wide = np.ceil(np.log2(4 * far / half + 8)).astype(int)            # a box is one whole number: mode, and the place in each direction
    if wide.sum() > 60:
        return dict(proved=False, why="too fine", boxes=0, runs=0)
    lift, SHIFT = np.r_[np.cumsum(wide[::-1])[::-1][1:], 0], (2 ** (wide - 1))[:, None]
    unpack = lambda key: (key >> int(wide.sum()), ((key >> lift[:, None]) & ((1 << wide) - 1)[:, None]) - SHIFT)
    y0 = V @ (first - centre)
    I0 = np.round(np.append(y0, p["z0"] - S[p["k0"]][:-1] @ y0 - S[p["k0"]][-1]) / (2 * half)).astype(np.int64)[:, None]
    if (abs(I0) >= SHIFT).any():
        return dict(proved=False, why="out of the box", boxes=0, runs=0)
    table, keys, before, how = np.full(2 ** int(np.ceil(np.log2(2 * most))), -1), np.empty(int(most), np.int64), np.empty(int(most), np.int64), np.empty(int(most), complex)
    come, front = before.copy(), lambda k: int(k) << int(wide.sum())
    got, a, runs, worst = put(table, keys, come, 0, front(p["k0"]), I0 + SHIFT, I0 + SHIFT, lift), 0, 0, 0.
    before[0], H2 = -1, np.r_[half, x_half][:, None]
    no = lambda why, **more: dict(proved=False, why=why, boxes=got, runs=runs, seconds=round(time.time() - t0, 1)) | more
    while a < got:                                                       # the boxes in the order in which they were found: a list that is read once
        b = min(got, a + max(1, batch // parts))
        k, I = unpack(keys[a:b])
        Z, x, who = np.repeat(mid[:, None] + 2 * half[:, None] * I, parts, 1), np.tile(spread, b - a), np.repeat(np.arange(a, b), parts)
        runs += n * Z.shape[1]
        for w in range(n):
            for mode in np.unique(k):
                i = np.flatnonzero(np.repeat(k == mode, parts))
                apart, both = beside(net, p, w, mode, variables(np.vstack([Z[:, i], x[None, i]]), H2), V, back, centre, S)
                far = abs(apart.v[0]) + apart.reach(H2)[0] + room * abs(c).sum()
                worst = max(worst, far.max())
                if not far.max() <= limit:
                    j = int(far.argmax())
                    way, q = [(float(x[i[j]]), int(w))], who[i[j]]
                    while before[q] >= 0:
                        way, q = [(float(how[q].real), int(how[q].imag))] + way, before[q]
                    X, W_ = (np.array([q]) for q in zip(*way))
                    return no("too far", really=round(float(abs(played(net, X, W_) - run(p, X, W_)).max()), 4), far=round(float(far.max()), 4), middle=round(float(abs(apart.v[0, j])), 4), path=way)
                r = both.reach(H2) + room_[:, None]
                lo = np.round((both.v - r - mid[:, None]) / (2 * half[:, None]) + 1e-9).astype(np.int64)
                hi = np.maximum(lo, np.round((both.v + r - mid[:, None]) / (2 * half[:, None]) - 1e-9).astype(np.int64))
                if (np.maximum(abs(lo).max(1), abs(hi).max(1)) >= SHIFT[:, 0]).any():
                    return no("out of the box")
                old, got = got, put(table, keys, come, got, front(p["go"][w][mode]), lo + SHIFT, hi + SHIFT, lift)
                if got > most:
                    return no("too many boxes")
                from_ = i[come[old:got]]
                before[old:got], how[old:got] = who[from_], x[from_] + 1j * w
        a = b
        if time.time() - t0 > seconds:
            return no("time", left=got - a)
    return dict(proved=True, distance=round(float(worst), 4), boxes=got, runs=runs, parts=parts, sides=half.round(4).tolist(), room=room, seconds=round(time.time() - t0, 1))


# --- the same search, with cells only where the memory really moves

def products(y, degree):
    """All the products of the rows of y, up to a degree."""
    out, last = [y[i:i + 1] for i in range(len(y.v) if isinstance(y, Range) else len(y))], None
    last = list(enumerate(out))
    for _ in range(degree - 1):
        last = [(j, a * out[j]) for i, a in last for j in range(i, len(y.v) if isinstance(y, Range) else len(y))]
        out = out + [a for _, a in last]
    return E.join(*out)


START = 4


def nodes(p, back):
    """A node: how many inputs since the start (START means that or more), the mode, and, if `back`, the mode before and the last word. After a change of mode, and after the start, the memories are in another place, so each way to arrive has its own surface. Gives the nodes with their number, the mode of each, and the next for each word."""
    n, K = p["go"].shape
    all_ = [(t, *a) for t in range(1, START + 1) for a in (itertools.product(range(K), range(n)) if back else [(k,) for k in range(K)])]
    at, mode = {a: i for i, a in enumerate(all_)}, [int(p["go"][a[2], a[1]]) if back else a[1] for a in all_]
    go = [[at[(min(a[0] + 1, START), *((k, w) if back else (int(p["go"][w, k]),)))] for w in range(n)] for a, k in zip(all_, mode)]
    return at, mode, go


class Lens:
    """In each node the real memories are near a thin surface. Coordinates of a memory and of the program's number: q along the surface (y); how far from the surface (r); and how far each number of the program is from what the memory says (d, the last of r)."""

    def __init__(self, net, p, q, bend, back):
        H, k, z = together(net, p, back)
        self.at, self.mode, self.go = nodes(p, back)
        self.bend = bend
        self.q, self.m, self.of = q, len(H), {}
        step, _, out, _, n = net
        K, p_ = [i for i in range(len(self.mode)) if (k == i).sum() > 200], self.mode
        self.live = set(K)
        L, N = {mode: np.linalg.lstsq(np.vstack([H[:, k == mode], np.ones((k == mode).sum())]).T, z[:, k == mode].T, rcond=None)[0][:-1].T for mode in K}, len(z)
        self.numbers = N
        rng = np.random.default_rng(1)
        for _ in range(6):                                               # a small push to the memory, and the push to the program's number that has the same effect: on the next number, and on the answer
            new = {}
            for mode in K:
                F, G = [], []
                for w in range(n):
                    i = np.flatnonzero(k == mode)
                    i = i[rng.integers(0, len(i), 3000)]
                    x, push = ends(rng, 3000), rng.normal(size=(self.m, 3000)) * .03
                    move = (step(H[:, i] + push, x, np.full(3000, w)) - step(H[:, i] - push, x, np.full(3000, w))) / 2
                    for C, to in ((p["laws"][p_[mode], w], L.get(self.go[mode][w])), (p["outs"][p_[mode], w], out)):
                        if to is None:
                            continue
                        slope = [np.atleast_2d(C @ terms(z[:, i] + e[:, None], x, p["degree"]) - C @ terms(z[:, i] - e[:, None], x, p["degree"])) / 2e-4 for e in 1e-4 * np.eye(N)]
                        for a, b in zip(zip(*slope), np.atleast_2d(to) @ move):
                            F.append(np.vstack([e * push for e in a]))
                            G.append(b)
                new[mode] = np.linalg.lstsq(np.hstack(F).T, np.hstack(G), rcond=1e-6)[0].reshape(N, -1)
            L = new
        for mode in K:
            h, a = H[:, k == mode], z[:, k == mode]
            c = h.mean(1)[:, None]
            V = np.linalg.eigh(np.cov(h))[1][:, ::-1].T
            Y = V @ (h - c)
            size = np.maximum(abs(Y[:q]).max(1), .03 * abs(Y[0]).max())   # after one input the memories are on a line
            V[:q] /= size[:, None]
            M = products(Y[:q] / size[:, None], bend)
            A = np.vstack([M, np.ones(M.shape[1])])
            R = np.linalg.lstsq(A.T, Y[q:].T, rcond=None)[0].T
            r, back = Y[q:] - R @ A, np.linalg.inv(V)
            l = (L[mode] @ back)[:, q:]
            D = np.hstack([l, np.linalg.lstsq(A.T, (a - l @ r).T, rcond=None)[0].T])
            self.of[mode] = c, V, back, R, D
            self.of[mode] += (np.vstack([Y[:q] / size[:, None], r, a - D @ np.vstack([r, A])]),)
        n_ = self.m - q + N
        self.turn = {mode: (np.eye(n_), np.eye(n_)) for mode in K}
        if n_ > 1:
            self.turned(net, p)

    def turned(self, net, p, many=150, rounds=600):
        """Each cell keeps one interval for each coordinate of the rest. A rest that shrinks can still make its intervals grow, if the coordinates are not the right ones. So other coordinates for it, T in each node, for which the end is the best: with s the largest row of |T' A T^-1| over real steps A, m what a step adds and o what the rest does to the answer, the intervals end at m / (1 - s) and the answer at o m / (1 - s). Adam on that (torch, only to propose)."""
        import torch
        torch.set_num_threads(1)
        rng, live, n, q = np.random.default_rng(2), sorted(self.live), net[4], self.q
        A, O, M, a, b = [], [], [], [], []
        spread = np.stack([self.of[mode][-1][q:].std(1) for mode in live])
        for mode, w in itertools.product(live, range(n)):
            if self.go[mode][w] in self.live:
                C, to = self.of[mode][-1].copy(), live.index(self.go[mode][w])
                C[q:] = 0
                i, x = rng.integers(0, C.shape[1], many), ends(rng, many)
                far, e = self.step(net, p, w, mode, variables(np.vstack([C[:, i], x[None]]), np.full((len(C) + 1, 1), 1e-9)))
                shape = lambda g, rows: np.broadcast_to(g, (rows, len(C) + 1, many))[:, q:-1].transpose(2, 0, 1)
                A.append(shape(e.g[q:], len(C) - q))
                O.append(shape(far.g, 1)[:, 0])
                M.append(np.broadcast_to(e.v, (len(C), many))[q:].T)
                a.append(np.full(many, live.index(mode)))
                b.append(np.full(many, to))
        A, O, M, a, b, spread = [torch.tensor(v) for v in (*[np.concatenate(v) for v in (A, O, M, a, b)], spread)]
        T = torch.diag_embed(1 / (spread + 1e-3 * spread.max()))
        scale = T.abs().amax(2, keepdim=True)                   # so that a step of Adam is a part of each row
        U = (T / scale).requires_grad_()
        o = torch.optim.Adam([U], 1e-2)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, rounds)
        top = lambda v, k=16: (v ** k).mean().pow(1 / k)
        best, keep, self.shrinks = np.inf, None, []
        for t in range(rounds):
            T = U * scale
            back = torch.linalg.inv(T)
            s = (T[b] @ A @ back[a]).abs().sum(2)
            m = (T[b] @ M[:, :, None])[:, :, 0].abs() + .1 * T[b].abs() @ spread.max(0).values
            w = (O[:, None] @ back[a])[:, 0].abs().sum(1)
            real = float(w.max() * m.max() / max(1 - float(s.max()), 1e-3)) * (1 if s.max() < 1 else float(s.max()) * 100)
            if real < best:
                best, keep, end = real, T.detach().numpy().copy(), [round(float(s.max()), 3), round(real, 3)]
            if t == 0:
                self.shrinks.append([round(float(s.max()), 3), round(real, 3)])
            S = top(s)
            room = 1 - S
            loss = top(w).log() + top(m).log() + (-room.log() if room > .05 else 3 - 20 * (room - .05))
            o.zero_grad()
            loss.backward()
            o.step()
            plan.step()
        self.shrinks.append(end)
        for mode, t in zip(live, keep):
            self.turn[mode] = t, np.linalg.inv(t)
            self.of[mode] = self.of[mode][:-1] + (np.vstack([self.of[mode][-1][:q], t @ self.of[mode][-1][q:]]),)

    def out(self, mode, v):
        """coordinates -> memory, numbers of the program"""
        c, _, back, R, D, _ = self.of[mode]
        n = self.m - self.q
        y, e = v[:self.q], self.turn[mode][1] @ v[self.q:self.m + self.numbers]
        r, d = e[:n], e[n:]
        M = products(y, self.bend)
        z = D[:, n:-1] @ M + D[:, -1:] + d
        return (back @ E.join(y, r + R[:, :-1] @ M + R[:, -1:]) + c, z + D[:, :n] @ r) if n else (back @ y + c, z)

    def into(self, mode, h, z):
        c, V, _, R, D, _ = self.of[mode]
        Y = V @ (h + -c)
        M, n = products(Y[:self.q], self.bend), self.m - self.q
        d = z - D[:, n:-1] @ M - D[:, -1:]
        if not n:
            return E.join(Y, self.turn[mode][0] @ d)
        r = Y[self.q:] - R[:, :-1] @ M - R[:, -1:]
        return E.join(Y[:self.q], self.turn[mode][0] @ E.join(r, d - D[:, :n] @ r))

    def step(self, net, p, w, mode, v):
        """One step from a box. Gives how far the answers are, and the coordinates after it."""
        step, _, c, off, _ = net
        h, z = self.out(mode, v)
        x = v[self.m + self.numbers:]
        g = step(h, x, w)
        return c[None] @ g + off - ranged(p["outs"][self.mode[mode], w], p["degree"], z, x), self.into(self.go[mode][w], g, ranged(p["laws"][self.mode[mode], w], p["degree"], z, x))


@nb.njit(cache=True)
def grow(seen, dirty, low, high, before, front, lo, hi, L, U, shape, who):
    """Each cell that a run touches keeps the least interval with all that arrived."""
    dims, new = len(shape), 0
    for r in range(lo.shape[1]):
        at = lo[:, r].copy()
        while True:
            cell = front
            for d in range(dims):
                cell = cell * shape[d] + at[d]
            if not seen[cell]:
                seen[cell], dirty[cell], before[cell] = True, True, who[r]
                low[:, cell], high[:, cell] = L[:, r], U[:, r]
                new += 1
            else:
                for j in range(len(L)):
                    if L[j, r] < low[j, cell] or U[j, r] > high[j, cell]:
                        low[j, cell], high[j, cell] = min(L[j, r], low[j, cell]), max(U[j, r], high[j, cell])
                        dirty[cell] = True
            d = 0
            while d < dims and at[d] == hi[d, r]:
                at[d] = lo[d, r]
                d += 1
            if d == dims:
                break
            at[d] += 1
    return new


def cells(net, p, limit=.15, size=.01, q=2, bend=1, back=1, room=1e-4, most=1e7, seconds=300., batch=40000, lens=None):
    """As `search`, but only the q coordinates along the surface are cut in cells; each cell keeps an interval for the others. It ends when no interval grows. What it costs follows what the network remembers, not how many numbers it has."""
    (_, first, _, _, n), t0, runs, worst = net, time.time(), 0, 0.
    lens = lens or Lens(net, p, q, bend, back)
    K = len(lens.mode)
    rng, rest = np.random.default_rng(6), lens.m - q + p["numbers"]

    def doubt(half):
        out = []
        for mode, w in itertools.product(sorted(lens.live), range(n)):
            if lens.go[mode][w] not in lens.live:
                continue
            C = lens.of[mode][-1]
            i, x = rng.integers(0, C.shape[1], 150), ends(rng, 150) * .95
            a, b = lens.step(net, p, w, mode, variables(np.vstack([C[:, i], x[None]]), half[:, None]))
            out.append(a.reach(half[:, None])[0] + 2 * (abs(lens.turn[lens.go[mode][w]][1][-p["numbers"]:]) @ b[q:].reach(half[:, None])).sum(0))
        return np.quantile(np.concatenate(out), .9)
    half, on = np.r_[np.full(q, .1), np.full(rest, 1e-9), .1], [*range(q), -1]
    for _ in range(12):
        rng = np.random.default_rng(6)
        now, new = doubt(half), half.copy()
        for j in on:
            rng = np.random.default_rng(6)
            less = half.copy()
            less[j] = 1e-9
            new[j] = min(half[j] * np.clip((2 * size / max(now - doubt(less), 1e-12)) ** .7, .3, 2), .25)
        half = new
    parts, side = int(np.ceil(1 / half[-1])), half[:q]
    shape = np.ceil(2 / side).astype(np.int64)                         # from -2 to 2, and the real memories are between -1 and 1
    total = K * int(shape.prod())
    if total > most:
        return dict(proved=False, why="too fine", boxes=0, runs=0)
    seen, dirty, low, high, before = np.zeros(total, bool), np.zeros(total, bool), np.zeros((rest, total)), np.zeros((rest, total)), np.full(total, -1)
    x_half, spread = 1 / parts, np.arange(parts) * 2 / parts - 1 + 1 / parts
    no = lambda why, **more: dict(proved=False, why=why, boxes=int(seen.sum()), runs=runs, seconds=round(time.time() - t0, 1)) | more

    def put_(to, v, r, who):
        room_ = room * abs(lens.turn[to][0]).sum(1)[:, None]
        lo, hi = [np.floor((v[:q] + a * r[:q] + 2) / (2 * side[:, None]) + a * 1e-9).astype(np.int64) for a in (-1, 1)]
        if not ((v[:q] - r[:q] > -2).all() and (v[:q] + r[:q] < 2).all() and (hi < shape[:, None]).all()):
            return False
        grow(seen, dirty, low, high, before, to, lo, hi, v[q:] - r[q:] - room_, v[q:] + r[q:] + room_, shape, who)
        return True
    rounds, step, c, off = 0, net[0], net[2], net[3]
    for w in range(n):                                                   # the first input, from the first memory itself
        v = variables(spread[None], np.full((1, 1), x_half))
        h, z = np.zeros((lens.m, 1)) @ v + first[:, None], np.zeros((len(p["z0"]), 1)) @ v + p["z0"][:, None]
        g, to = step(h, v, w), lens.at[(1, p["k0"], w) if back else (1, int(p["go"][w][p["k0"]]))]
        apart = c[None] @ g + off - ranged(p["outs"][p["k0"], w], p["degree"], z, v)
        worst = max(worst, (abs(apart.v[0]) + apart.reach(np.full((1, 1), x_half))[0]).max())
        if worst > limit:
            return no("too far at the start", far=round(float(worst), 4))
        b = lens.into(to, g, ranged(p["laws"][p["k0"], w], p["degree"], z, v))
        if not put_(to, b.v, b.reach(np.full((1, 1), x_half)) * (1 + 1e-9), -1 - w * parts - np.arange(parts)):
            return no("out of the box")
    while dirty.any():
        rounds += 1
        todo = np.flatnonzero(dirty)
        for a in range(0, len(todo), max(1, batch // parts)):
            some = todo[a:a + max(1, batch // parts)]
            dirty[some] = False
            pad = .03 * (high[:, some] - low[:, some])                   # a little more than what arrived, so that it ends
            low[:, some], high[:, some] = low[:, some] - pad, high[:, some] + pad
            at = np.array(np.unravel_index(some, (K, *shape)))
            for mode in np.unique(at[0]):
                i = np.repeat(np.flatnonzero(at[0] == mode), parts)
                x, l, u = np.tile(spread, len(i) // parts), low[:, some[i]], high[:, some[i]]
                H2 = np.vstack([np.repeat(side[:, None], len(i), 1), (u - l) / 2 * (1 + 1e-9) + 1e-12, np.full((1, len(i)), x_half)])
                v = variables(np.vstack([(2 * at[1:][:, i] + 1) * side[:, None] - 2, (l + u) / 2, x[None]]), H2)
                for w in range(n):
                    if lens.go[mode][w] not in lens.live:
                        return no("a way never seen")
                    apart, b = lens.step(net, p, w, mode, v)
                    runs += len(i)
                    far = abs(apart.v[0]) + apart.reach(H2)[0]
                    worst = max(worst, far.max())
                    if not far.max() <= limit:
                        j = int(far.argmax())
                        way, cell = [(float(x[j]), int(w))], some[i[j]]
                        while before[cell] >= 0:
                            cell, t = before[cell] // (n * parts), before[cell] % (n * parts)
                            way = [(float(spread[t % parts]), int(t // parts))] + way
                        t = -1 - before[cell]
                        way = [(float(spread[t % parts]), int(t // parts))] + way
                        X, W_ = (np.array([e]) for e in zip(*way))
                        return no("too far", rounds=rounds, really=round(float(abs(played(net, X, W_) - run(p, X, W_)).max()), 4), far=round(float(far.max()), 4), middle=round(float(abs(apart.v[0, j])), 4), wide=((u - l)[:, j] / 2).round(4).tolist(), path=way)
                    if not put_(lens.go[mode][w], b.v, b.reach(H2) * (1 + 1e-9), some[i] * n * parts + w * parts + np.tile(np.arange(parts), len(i) // parts)):
                        return no("out of the box", rounds=rounds)
            if time.time() - t0 > seconds:
                return no("time", rounds=rounds)
    return dict(proved=True, distance=round(float(worst), 4), boxes=int(seen.sum()), runs=runs, rounds=rounds, parts=parts, sides=side.round(4).tolist(), room=room, seconds=round(time.time() - t0, 1))


def text(p):
    names = "abc"[:p["numbers"]] + "x"
    one = lambda C: " ".join(f"{a:+.3g}" + "".join(f"*{n}" + (f"^{q}" if q > 1 else "") for n, q in zip(names, e) if q) for a, e in zip(C, powers(p["degree"], p["numbers"])) if a) or "0"
    return [f"start: mode {p['k0']}, " + ", ".join(f"{n} = {v:.3g}" for n, v in zip(names, p["z0"]))] + [f"mode {k}, word {w}: answer = {one(p['outs'][k, w])}; " + "; ".join(f"next {n} = {one(C)}" for n, C in zip(names, p["laws"][k, w])) + f"; next mode {p['go'][w][k]}" for k, w in sorted(p["laws"])]


def seen_far(net, p, runs=4000, long=60, still=.6, seed=77):
    rng, n = np.random.default_rng(seed), net[4]
    x, w = pushes(rng, runs, long), words(rng, n, runs, long, still=still)
    x[::3] = np.sign(x[::3])
    return float(abs(played(net, x, w) - run(p, x, w)).max())


def ways(net, K, numbers):
    """What to try with each size, the cheapest first: coordinates that are cut, bending of the surface, and if a node remembers the last word. And the plain boxes, if they are few."""
    m = len(net[1])
    cut = [m] if m <= 2 else [2, 3] if numbers == 1 else [3, 2]
    return [(q, bend, back) for q in cut for back in ((0, 1) if K > 1 else (0,)) for bend in (1, 2) if not (q > 2 and bend > 1)] + ([None] if m <= 2 and numbers == 1 else [])


def searched(net, p, limit, size, way, lenses=None, **how):
    if not way:
        return search(net, p, limit, size, **how)
    lenses = {} if lenses is None else lenses
    if way not in lenses:
        lenses[way] = Lens(net, p, *way)
    return cells(net, p, limit, size, *way, lens=lenses[way], **how) | dict(shrinks=getattr(lenses[way], "shrinks", None))


def extract(net, limit=.15, say=lambda *q: None, halvings=14, **how):
    H = visited(net)
    got = find_modes(net, H)
    if got is None:
        return say("no small number of modes")
    which, K = got
    best = None
    for numbers, degree in ((1, 2), (1, 3), (2, 2), (1, 4), (2, 3)):         # the shortest first
        if numbers > len(H):
            continue
        p = program(net, H, which, K, degree, say, numbers)
        if p is None:
            return None
        far, full = seen_far(net, p), p
        for cut in (.04, .02, .01, 0.):                                      # the fewest terms that still say the same
            better = polish(net, full | {q: {k: C * (abs(C) >= cut) for k, C in full[q].items()} for q in ("laws", "outs")})
            now = seen_far(net, better)
            if now < far:
                p, far = better, now
            if now < .4 * limit:
                break
        say("numbers", numbers, "degree", degree, "modes", K, p["go"].tolist(), "seen", round(far, 4))
        if far > .8 * limit:
            continue
        lenses, left = {}, {way: [] for way in ways(net, K, numbers)}
        for size in .02 * .5 ** np.arange(halvings):                         # each way goes on while smaller cells help
            for way in list(left):
                said = searched(net, p, limit, size, way, lenses, **how)
                say("size", size, "way", way, said)
                if said["proved"]:
                    return p, said | dict(size=size, way=way)
                if said.get("really", 0) > limit:                        # the program is wrong, and the list of inputs shows it
                    left = {}
                    break
                left[way].append(said.get("far", np.inf))
                if said["why"] in ("too fine", "time") or len(left[way]) > 4 and min(left[way][-3:]) > .9 * min(left[way][:-3]):
                    del left[way]
    return best


def attacked(net, p, said, limit=.15):
    """Long real sequences, where modes last thousands of inputs; and wrong programs given to the same search: it has to refuse each one that is really wrong."""
    seen = [seen_far(net, p), seen_far(net, p, 300, 3000, .999, 78), seen_far(net, p, 3000, 60, .9, 79)]
    k = sorted(p["outs"])[-1]
    moved = p | dict(outs=p["outs"] | {k: p["outs"][k] + np.eye(1, len(p["outs"][k]))[0] * 2.2 * limit})       # wrong in one mode and one word
    other = p | dict(laws={q: -C for q, C in p["laws"].items()})
    wrong = [moved, other] + ([p | dict(go=p["go"][:, ::-1])] if p["go"].shape[1] == 2 else [])
    changed = []
    for q in wrong:
        s = searched(net, q, limit, said["size"], said["way"], seconds=200.)
        changed.append((round(seen_far(net, q), 4), s["proved"]))
    return dict(seen=np.round(seen, 4).tolist(), changed=changed, sound=bool(max(seen) <= said["distance"] + 1e-9 and not any(ok and far > limit for far, ok in changed)))


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    where = Path(__file__).parent / "results"
    if "nets" not in job:
        rng, rows = np.random.default_rng([job["seed"], 12]), []
        SIZE.update(job.get("size", {}))
        rules = [law(rng, job.get("modes") or 1 + i % 2) for i in range(job["laws"])]
        with Pool(job.get("threads", 16)) as P:
            for r in P.imap_unordered(train, [(k, rule, [job["seed"], i, j], job.get("steps", 10000), job.get("noise", 0.)) for i, rule in enumerate(rules) for j, k in enumerate(SIZE) if k in job.get("kinds", SIZE)], chunksize=1):
                rows.append(r)
                print(f"{r['kind']:5s} {r['seed']} modes {len(r['rule']['keep'])} error {r['error']:.4f} {r['seconds']} s", flush=True)
                (where / f"{job['out']}.json").write_text(json.dumps(sorted(rows, key=lambda r: r["seed"])), encoding="utf8")
        sys.exit()
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        net, t0, name = opened(r), time.time(), f"{r['kind']} {r['seed'][1:]}"
        got = extract(net, say=lambda *q: print(name, *q, flush=True))
        row = dict(kind=r["kind"], seed=r["seed"], modes=len(r["rule"]["go"][0]) if "go" in r["rule"] else 1, learned=r["error"], proved=got is not None, seconds=round(time.time() - t0))
        if got:
            p, said = got
            row |= said | dict(proved=True, terms=int(sum((C != 0).sum() for q in ("laws", "outs") for C in p[q].values())), program=text(p)) | attacked(net, p, said)
        print(json.dumps(row, default=str), flush=True)
