"""INV-01.07, H4: curved redundancy, step by step, and how much it costs to remove it. Development. See H4_CURVED.md.
Usage: modal run research/INV-02/modal_exploratory.py --what h4_curved"""
import numpy as np

import order as O
import order_limits as L

LEVELS = (0., .1, .3, 1., 3.)
JOBS = [("joined", t, k, i) for t in "ABC" for k in LEVELS for i in range(1000, 1004)] + [("zero", None, None, i) for i in range(1000, 1012)]


def curve(net, strength, rng, m=16):
    """Same output for every input. Layer 2 also holds m functions r_j(x). Layer 3 passes them on and computes them again from x, and both reach layer 4 with opposite weights.
    Inputs that the middle step had made equal are different again for the rest of the network, although nothing depends on it."""
    (W1, b1, _), (W2, b2, _), (W3, b3, _), (W4, b4, R4), last = net
    n = len(b1), len(b2), len(b3)
    sign = np.hstack([np.eye(3), -np.eye(3)])                       # x as relu(x) and relu(-x)
    w, c = rng.normal(size=(3, m)), rng.uniform(-.5, .5, m)
    again = np.vstack([w, -w])
    zeros = lambda *s: np.zeros(s)
    A1, c1 = np.hstack([W1, sign]), np.append(b1, zeros(6))
    A2 = np.block([[W2, zeros(n[0], 6 + m)], [zeros(6, n[1]), np.eye(6), again]])
    A3 = np.block([[W3, zeros(n[1], 2 * m)], [zeros(6, n[2] + m), again], [zeros(m, n[2]), np.eye(m), zeros(m, m)]])
    v = strength * rng.normal(size=(m, W4.shape[1])) * abs(W4).mean()
    c2, c3 = np.concatenate([b2, zeros(6), c]), np.concatenate([b3, zeros(m), c])
    return [(A1, c1, np.eye(len(c1))), (A2, c2, np.eye(len(c2))), (A3, c3, np.eye(len(c3))), (np.vstack([W4, v, -v]), b4, R4), last]


def repair(net, l, program, seed, steps=2500, size=256, lr=1e-3):
    """Change only what comes after layer l so that it forgets what the program says, with the same output for real inputs.
    Half of each batch: h(x) must give y(x). The other half: h(z) + h(x) - h(x') must give y(z), for pairs the program calls the same."""
    rng = np.random.default_rng([seed, l, 603])
    tail = net[l + 1:]
    p = [q.copy() for layer in tail for q in layer[:2]]
    start = [q.copy() for q in p]
    m, v = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p]
    depth = len(tail) - 1

    def batch(r, n):
        x, z = O.inputs(r, n), O.inputs(r, n)
        sides = [O.pairs(r, move, n // len(O.PROGRAMS[program]) + 1) for move in O.PROGRAMS[program]]
        a, b = (np.vstack([q[s] for q in sides])[:n] for s in (0, 1))
        h = lambda q: O.forward(net, q)[0][l]
        return np.vstack([h(x), h(z) + h(a) - h(b)]), np.append(O.forward(net, x)[2], O.forward(net, z)[2])

    def out(u):
        hs = [u]
        for i in range(depth):
            hs.append(np.maximum(hs[-1] @ p[2 * i] + p[2 * i + 1], 0))
        return hs, (hs[-1] @ p[-2] + p[-1])[:, 0]
    test = batch(np.random.default_rng(14), 2000)

    def errors():
        e = (out(test[0])[1] - test[1]) / test[1].std()
        return [float(np.sqrt((q ** 2).mean())) for q in (e[:2000], e[2000:])]
    before = errors()
    for t in range(1, steps + 1):
        u, y = batch(rng, size)
        hs, o = out(u)
        g, grads = 2 * (o - y)[:, None] / len(y), []
        for i in range(depth, -1, -1):
            grads = [hs[i].T @ g, g.sum(0)] + grads
            if i:
                g = (g @ p[2 * i].T) * (hs[i] > 0)
        rate = lr * .5 * (1 + np.cos(np.pi * t / steps))
        for q, d, a, b in zip(p, grads, m, v):
            a += .1 * (d - a)
            b += .001 * (d * d - b)
            q -= rate * (a / (1 - .9 ** t)) / (np.sqrt(b / (1 - .999 ** t)) + 1e-8)
    real, shifted = errors()
    moved = np.sqrt(sum(((q - s) ** 2).sum() for q, s in zip(p, start)) / sum((s ** 2).sum() for s in start))
    return dict(shifted_before=before[1], shifted=shifted, real=real, moved=float(moved))


def run(job):
    kind, truth, strength, i = job
    if kind == "zero":
        net = L.train(4, 64, i)
    else:
        net = curve(L.stitched(truth, i), strength, np.random.default_rng([i, 604]))
    row = dict(kind=kind, truth=truth, strength=strength, i=i, **L.describe(net))
    row["repair"] = [{p: repair(net, l, p, i) for p in "ABC"} for l in range(3)]
    return row


# ---------------------------------------------------------------- an attack: a whole network with another order next to it, connected with weight 0

DECOYS = [("joined", t, i) for t in "ABC" for i in range(1000, 1004)] + [("zero", None, i) for i in range(1000, 1012)]


def beside(net, decoy):
    """`net` with `decoy` in parallel. The output is that of `net`: the last weights of the decoy are 0."""
    out = []
    for i, ((W, b, _), (U, c, _)) in enumerate(zip(net[:-1], decoy[:-1])):
        W = np.hstack([W, U]) if i == 0 else np.block([[W, np.zeros((len(W), U.shape[1]))], [np.zeros((len(U), W.shape[1])), U]])
        out.append((W, np.append(b, c), np.eye(W.shape[1])))
    return out + [(np.vstack([net[-1][0], 0 * decoy[-1][0]]), net[-1][1])]


def run_decoy(job):
    kind, truth, i = job
    other = {"A": "B", "B": "C", "C": "A"}[truth] if truth else "ABC"[i % 3]
    net = L.train(4, 64, i) if kind == "zero" else curve(L.stitched(truth, i), 3., np.random.default_rng([i, 604]))
    net = beside(net, L.stitched(other, i + 50))
    return dict(kind=kind, truth=truth, decoy=other, i=i, **L.describe(net), repair=[{p: repair(net, l, p, i) for p in "ABC"} for l in (1, 2)])
