"""INV-02, family F4: 10 inputs and a branch behind a conjunction of k thresholds (see F4_PILOT.md). Usage: modal run research/INV-02/modal_exploratory.py --what f4"""
import time

import numpy as np

import search as S
import verifier as V

DIM, IN, OUT, EPS = 10, 0.8, 0.6, 0.2
JOBS = [(k, width, mining, seed) for k in (2, 4, 6) for width in (32, 64) for mining in (False, True) for seed in (1000, 1001)]


def task(k, seed):
    """The program, its domain (first box: inside the branch; the others, disjoint: outside) and the k inputs of the condition."""
    rng = np.random.default_rng([seed, k, 404])
    order = rng.permutation(DIM)
    keys, a, b = order[:k], ("x", int(order[-2])), ("x", int(order[-1]))
    then, other = rng.choice(["+", "-", "*"], 2, replace=False)
    lo, hi = -np.ones(DIM), np.ones(DIM)
    inside = lo.copy()
    inside[keys] = IN
    domain = [(inside, hi.copy())]
    for j, i in enumerate(keys):                                    # the first input of the list that is <= OUT is the j-th
        p, q = lo.copy(), hi.copy()
        q[i], p[keys[:j]] = OUT, OUT
        domain.append((p, q))
    return ("if", [(int(i), ">", (IN + OUT) / 2) for i in keys], (str(then), a, b), (str(other), a, b)), domain, keys


def batch(rng, keys, n):
    x = rng.uniform(-1, 1, (n, DIM))
    third = n // 3
    x[:2 * third, keys] = rng.uniform(IN, 1, (2 * third, len(keys)))
    miss = rng.random((third, len(keys))) < 1 / len(keys)           # just outside: at least one condition fails
    miss[np.arange(third), rng.integers(0, len(keys), third)] = True
    near = x[third:2 * third, keys]
    x[third:2 * third, keys] = np.where(miss, np.where(rng.random(miss.shape) < .5, rng.uniform(OUT - .2, OUT, miss.shape), rng.uniform(-1, OUT, miss.shape)), near)
    rest = x[2 * third:]                                            # uniform on the domain: points in the band are moved out of it
    v = rest[:, keys]
    band = ~(v >= IN).all(1) & ~(v <= OUT).any(1)
    rest[band, keys[0]] = rng.uniform(-1, OUT, band.sum())
    return x


def train(prog, keys, width, mining, seed, steps=40000, size=768, lr=3e-3, start=None, power=2, sampler=None):
    rng = np.random.default_rng([seed, len(keys), 405])
    sizes = (DIM, width, width, 1)
    net = [(rng.normal(0, np.sqrt(2 / n), (n, m)), np.zeros(m)) for n, m in zip(sizes, sizes[1:])] if start is None else start
    p = [q for layer in net for q in layer]
    m, v = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p]
    for t in range(1, steps + 1):
        x = sampler(net, t, size, rng) if sampler else batch(rng, keys, size * (3 if mining else 1))
        y = S.value(prog, x)
        if mining:                                                  # half with the largest error, half at random
            e = abs(V.output(net, x) - y)
            pick = np.concatenate([np.argpartition(-e, size // 2)[:size // 2], rng.integers(0, len(x), size // 2)])
            x, y = x[pick], y[pick]
        h = [x]
        for W, b in net[:-1]:
            h.append(np.maximum(h[-1] @ W + b, 0))
        g = h[-1] @ p[-2] + p[-1] - y[:, None]
        g = power * g ** (power - 1) / len(x)                       # mean of |error| ** power, power even
        grads = []
        for i in range(len(net) - 1, -1, -1):
            grads = [h[i].T @ g, g.sum(0)] + grads
            if i:
                g = (g @ net[i][0].T) * (h[i] > 0)
        rate = lr * 0.5 * (1 + np.cos(np.pi * t / steps))
        for q, d, mi, vi in zip(p, grads, m, v):
            mi += 0.1 * (d - mi)
            vi += 0.001 * (d * d - vi)
            q -= rate * (mi / (1 - 0.9 ** t)) / (np.sqrt(vi / (1 - 0.999 ** t)) + 1e-8)
    return net


def largest_error(net, prog, boxes, rng):
    """Search over 100,000 points and coordinate ascent from the worst 200."""
    x = S.sample(boxes, 100000, rng)
    gap = lambda z: abs(V.output(net, z) - S.value(prog, z))
    x = x[np.argsort(-gap(x))[:200]]
    lo, hi = (np.array([q[s] for q in boxes]) for s in (0, 1))
    home = ((x[:, None] >= lo) & (x[:, None] <= hi)).all(2).argmax(1)
    return float(V.climb(gap, x, lo[home], hi[home], (hi - lo)[home] / 4)[1].max())


def brief(r):
    return {q: r[q] for q in ("status", "bound", "error", "seconds", "boxes") if q in r}


def run(job):
    k, width, mining, seed = job
    prog, domain, keys = task(k, seed)
    t = time.perf_counter()
    net, rng = train(prog, keys, width, mining, seed), np.random.default_rng([seed, 406])
    row = dict(k=k, width=width, mining=mining, seed=seed, training_seconds=time.perf_counter() - t, inside=largest_error(net, prog, domain[:1], rng), outside=largest_error(net, prog, domain[1:], rng))
    row["learned"] = max(row["inside"], row["outside"]) <= EPS
    row["true_program"] = brief(V.verify(net, prog, domain, EPS))
    if row["learned"]:
        S.MAX_OPS = 2
        d = S.discover(net, domain, EPS, "D", seed)
        x = np.vstack([S.sample(domain[:1], 2000, rng), S.sample(domain[1:], 2000, rng)])
        d["recovered"] = d["reason"] == "certified" and bool(abs(S.value(d["program"], x) - S.value(prog, x)).max() < 1e-9)
        d["certificate"] = d["certificate"] and brief(d["certificate"])
        row["D"] = d
    return row


# ---------------------------------------------------------------- without the hint: the domain of F4 lists the branch as a box of its own

LEAK = [("exact", k, seed) for k in (2, 4, 6) for seed in (1000, 1001, 1002)] + [(width, k, seed) for width in (32, 64) for k in (2, 4, 6) for seed in (1000, 1001)]


def exact(keys, a, b):
    """Hand-built: a + b outside and a - b inside, without error. relu(±2b - 2s) with s = k - 5 * sum(clip(x - OUT, 0, .2)), which is 0 inside and at least 1 outside."""
    k = len(keys)
    W1, b1, W2, b2 = np.zeros((DIM, 2 * k + 4)), np.zeros(2 * k + 4), np.zeros((2 * k + 4, 4)), np.array([-2. * k, -2 * k, 0, 0])
    for j, i in enumerate(keys):
        W1[i, [2 * j, 2 * j + 1]], b1[[2 * j, 2 * j + 1]] = 1, (-OUT, -IN)
        W2[2 * j, :2], W2[2 * j + 1, :2] = 10, -10
    W1[a, -4:-2], W1[b, -2:] = (1, -1), (1, -1)
    W2[-2:, 0], W2[-2:, 1] = (2, -2), (-2, 2)
    W2[-4:, 2], W2[-4:, 3] = (1, -1, 1, -1), (-1, 1, -1, 1)
    return [(W1, b1), (W2, b2), (np.array([[-1.], [1], [1], [-1]]), np.zeros(1))]


def leak(job):
    """How long the verifier takes to meet the branch when the program ignores it: with the domain of F4, and with the whole cube."""
    kind, k, seed = job
    prog, domain, keys = task(k, seed)
    if kind == "exact":
        a, b = prog[2][1], prog[2][2]
        prog, eps = ("if", prog[1], ("-", a, b), ("+", a, b)), EPS
        net = exact(keys, a[1], b[1])
        assert largest_error(net, prog, domain, np.random.default_rng(0)) < 1e-9
    else:
        net, eps = train(prog, keys, kind, False, seed), 1.0          # these networks have errors of their own; only the branch should exceed 1
    row = dict(kind=kind, k=k, seed=seed, eps=eps)
    for name, dom in (("with_hint", domain), ("whole_cube", [(-np.ones(DIM), np.ones(DIM))])):
        r = V.verify(net, prog[3], dom, eps)
        row[name] = dict(brief(r), in_branch=bool((np.array(r["x"])[keys] > OUT).all()) if "x" in r else None)
    return row
