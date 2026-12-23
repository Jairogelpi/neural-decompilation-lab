"""INV-00: where is the knowledge stored? Pilot of STORAGE.md: four networks, y = w x + b, that differ in one constant or in both.
Usage: modal run research/INV-02/modal_exploratory.py --what storage_dev | storage"""
import numpy as np
from scipy.optimize import linear_sum_assignment

import order_limits as L

KNOWS = {"A": (3, 5), "B": (7, 5), "C": (3, 9), "D": (7, 9)}
DEV, JOBS = [1000, 1001], list(range(20))
draw = lambda rng, n: rng.uniform(-1, 1, (n, 1))


def train(k, seed):
    """[(W, b)] of 1 -> 32 -> 32 -> 1. The seed gives the start and the data, the same for the four networks."""
    w, b = KNOWS[k]
    return [layer[:2] for layer in L.train(2, 32, seed, steps=10000, draw=draw, goal=lambda x: w * x + b)]


def forward(net, x):
    hs = []
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
        hs.append(x)
    return hs, (x @ net[-1][0] + net[-1][1])[:, 0]


def add(net, plus, minus, layers=(0, 1, 2)):
    """net + (plus - minus), only in some layers."""
    return [tuple(q + (l in layers) * (p - m) for q, p, m in zip(*three)) for l, three in enumerate(zip(net, plus, minus))]


def line(net):
    """Slope and constant of the best line for x between -1 and 1, distance to it, and slope for x between 1 and 2, never seen in training."""
    x, far = np.linspace(-1, 1, 2001)[:, None], np.linspace(1, 2, 1001)[:, None]
    y = forward(net, x)[1]
    w, b = np.polyfit(x[:, 0], y, 1)
    return dict(slope=float(w), constant=float(b), bend=float(np.sqrt(((y - w * x[:, 0] - b) ** 2).mean())), slope_far=float(np.polyfit(far[:, 0], forward(net, far)[1], 1)[0]))


def matching(net, other):
    """For each hidden layer, the order of the units of `other` that looks most like `net`, by correlation over the inputs. Units that never change count as 0."""
    x, out = np.linspace(-1, 1, 501)[:, None], []
    for h, g in zip(forward(net, x)[0], forward(other, x)[0]):
        h, g = ((q - q.mean(0)) / (np.linalg.norm(q - q.mean(0), axis=0) + 1e-9) for q in (h, g))
        out.append(linear_sum_assignment(-h.T @ g)[1])
    return out


def reorder(net, orders):
    """The same function with the units in another order."""
    out = [list(q) for q in net]
    for l, p in enumerate(orders):
        out[l] = [out[l][0][:, p], out[l][1][p]]
        out[l + 1][0] = out[l + 1][0][p]
    return [tuple(q) for q in out]


def by_hand(net, where):
    """From 3 x + 5 to 7 x + 5 without any other network (STORAGE.md, section 2)."""
    r = 7 / 3
    W, b = net[0 if where == "first" else -1]
    return [(r * W, b)] + net[1:] if where == "first" else net[:-1] + [(r * W, r * (b - 5) + 5)]


def run(i):
    n = {k: train(k, i) for k in KNOWS}
    c, d = train("C", i + 500), train("D", i + 500)
    order = matching(n["A"], c)
    rng = np.random.default_rng([i, 603])
    noise = [tuple(q + (g := rng.normal(size=q.shape)) * np.linalg.norm(p - m) / np.linalg.norm(g) for q, p, m in zip(*three)) for three in zip(n["A"], n["D"], n["C"])]
    nets = {f"trained {k}": v for k, v in n.items()} | {
        "all": add(n["A"], n["D"], n["C"]), "other start": add(n["A"], d, c), "other start, matched": add(n["A"], reorder(d, order), reorder(c, order)),
        "random": noise, "by hand, first": by_hand(n["A"], "first"), "by hand, last": by_hand(n["A"], "last")}
    for l in range(3):
        rest = [q for q in range(3) if q != l]
        nets |= {f"only {l + 1}": add(n["A"], n["D"], n["C"], [l]), f"all but {l + 1}": add(n["A"], n["D"], n["C"], rest), f"B only {l + 1}": add(n["A"], n["B"], n["A"], [l])}
    return dict(i=i, **{k: line(v) for k, v in nets.items()})


def reading(rows):
    """The three criteria of STORAGE.md, section 5."""
    near = lambda q: abs(q["slope"] - 7) <= .4 and abs(q["constant"] - 5) <= .4
    share = np.array([[(r[f"only {l}"]["slope"] - 3) / 4 for l in (1, 2, 3)] for r in rows])
    return dict(P1=sum(near(r["all"]) for r in rows), P2=(share >= .8).sum(0).tolist(), P3=sum(near(r["other start, matched"]) for r in rows), of=len(rows))
