"""INV-03 (HYBRID.md, section 10): is there a short sequence of allowed inputs that takes a network away from its law? Sequences that evolve, and the best one checked in fractions.
Usage: modal_exploratory.py --what modes_attack. To find nothing proves nothing."""
import json
import time
from fractions import Fraction as F

import numpy as np

import hidden as H
import hybrid as Y

LENGTH, MANY, ROUNDS, TRIES, EPS = 24, 6000, 120, 8, .15
VALUES = np.array([-1, -.9, -.7, 0, .7, .9, 1])                       # the limits of the allowed inputs


def jobs():
    return [dict(task=r["task"], seed=r["seed"], net=r["net"], attempt=a) for r in Y.jobs() if r["good"] and r["margin"] and (r["task"].startswith("margin") or r["task"] == "by hand: two modes") for a in range(TRIES)]


def allowed(x):
    """The nearest allowed input with two decimals."""
    x, a = np.clip(x, -1, 1).round(2), abs(np.clip(x, -1, 1).round(2))
    return np.where((a > .7) & (a < .9), np.sign(x) * np.where(a < .8, .7, .9), x)


def errors(net, x):
    return abs(H.play(net, H.begin(net, len(x)), x)[1] - Y.truth(x)[1:].T)


def exact(p, x):
    """Largest distance between the network and the law of the task, with fractions. Inputs are decimals."""
    W, b, V, c, r, d, h = ([[F(float(v)) for v in a] for a in np.atleast_2d(p[k])] for k in ("W", "b", "V", "c", "r", "d", "u"))
    h, z, q, most = h[0], F(0), 0, F(0)
    for v in x:
        v = F(str(round(float(v), 2)))
        assert abs(v) <= F(7, 10) or F(9, 10) <= abs(v) <= 1
        s = [*h, v]
        a = [max(F(0), b[0][j] + sum(s[i] * W[i][j] for i in range(len(s)))) for j in range(len(b[0]))]
        h = [c[0][i] + sum(a[j] * V[j][i] for j in range(len(a))) for i in range(len(h))]
        z = (z / 2 if q == 0 else -z / 2) + v
        q = 1 if v > F(4, 5) else 0 if v < F(-4, 5) else q
        most = max(most, abs(d[0][0] + sum(m * n for m, n in zip(h, r[0])) - z))
    return float(most)


def shorter(net, x):
    """Take away inputs, one by one and from the end, while the error is over the limit."""
    x = x[:int((errors(net, x[None])[0] > EPS).argmax()) + 1]
    again = True
    while again and len(x) > 1:
        less = np.array([np.delete(x, i) for i in range(len(x))])
        e = errors(net, less).max(1)
        again = e.max() > EPS
        if again:
            x = less[e.argmax()]
    return x


def evolve(net, rng, many, rounds, length=LENGTH):
    """The last sequences, the largest error of each, and the largest at random."""
    x = allowed(Y.inputs(many, length, rng))
    x[::2] = np.where(rng.random(x[::2].shape) < rng.choice([.1, .3], (len(x[::2]), 1)), x[::2], rng.choice(VALUES, x[::2].shape))
    first = None
    for _ in range(rounds):
        e = errors(net, x)
        score = e.max(1)
        first = float(score.max()) if first is None else first
        best = x[np.argsort(-score)[:many // 10]]
        a, b = best[rng.integers(0, len(best), (2, many - len(best)))]
        child = np.where(np.arange(length) < rng.integers(0, length + 1, (len(a), 1)), a, b)                 # the beginning of one and the end of another
        move = rng.integers(-3, 4, (len(child), 1))
        child = np.where(rng.random((len(child), 1)) < .3, np.take_along_axis(child, (np.arange(length) + move) % length, 1), child)
        change = rng.random(child.shape) < rng.choice([.03, .1, .25], (len(child), 1))
        child = np.where(change, np.where(rng.random(child.shape) < .7, rng.choice(VALUES, child.shape), rng.uniform(-1, 1, child.shape)), child)
        x = np.vstack([best, allowed(child)])
    return x, errors(net, x).max(1), first


def run(row):
    t0, rng = time.perf_counter(), np.random.default_rng([row["seed"], len(row["task"]), row["attempt"], 969])
    p = {k: np.array(v, float) for k, v in row["net"].items()}
    net = H.system(p)
    x, e, first = evolve(net, rng, MANY, ROUNDS)
    top = x[e.argmax()]
    out = dict(task=row["task"], seed=row["seed"], attempt=row["attempt"], random=first, evolved=float(e.max()), broken=bool(e.max() > EPS))
    if out["broken"]:
        less = shorter(net, top)
        out |= dict(sequence=top.tolist(), exact=exact(p, top), short=less.tolist(), short_exact=exact(p, less))
    out["seconds"] = time.perf_counter() - t0
    return out


def table(rows):
    for name in dict.fromkeys((r["task"], r["seed"]) for r in rows):
        mine = [r for r in rows if (r["task"], r["seed"]) == name]
        print(f"{name[0]} seed {name[1]} | attempts over {EPS}: {sum(r['broken'] for r in mine)} of {len(mine)} | largest error at random {max(r['random'] for r in mine):.3f}, evolved {max(r['evolved'] for r in mine):.3f}")
        found = [r for r in mine if r["broken"]]
        if found:
            r = min(found, key=lambda r: len(r["short"]))
            print(f"      in fractions {r['exact']:.4f} | shortest: {len(r['short'])} inputs, error in fractions {r['short_exact']:.4f}: {r['short']}")
