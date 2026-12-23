"""INV-02: do the weights help to refute a wrong program? The same task with three levels of access (see ACCESS.md).

queries    only outputs of the network. Gradients are estimated with extra questions
uniform    only outputs, at random points (window task only)
gradients  the same search with exact gradients from the weights
bounds     the verifier
Usage: modal run research/INV-02/modal_exploratory.py --what access_dev"""
import time
from fractions import Fraction

import numpy as np

import f4 as F
import f4_learning as L
import search as S
import verifier as V

METHODS = ("queries", "gradients", "bounds")


def slope(net, expr_grad, x):
    """Gradient of N - P at the points x, from the weights."""
    h, on = x, []
    for W, b in net[:-1]:
        z = h @ W + b
        on.append(z > 0)
        h = np.maximum(z, 0)
    g = np.broadcast_to(net[-1][0][:, 0], h.shape)
    for (W, _), o in zip(net[-2::-1], on[::-1]):
        g = (g * o) @ W.T
    return g - expr_grad(x)


def hunt(net, prog, boxes, eps, seconds, seed, exact_gradient):
    """Search for |N - P| > eps. Each round: new points in every box (uniform, and with coordinates at the ends), and points near the best ones; the worst climb by
    gradient signs and then by coordinates. The program is known, so its values and gradients are free. Returns the time, the questions asked and the point."""
    start, rng, asked = time.perf_counter(), np.random.default_rng([seed, 505]), 0
    lo, hi = (np.array([q[s] for q in boxes], float) for s in (0, 1))
    d, elite = lo.shape[1], np.zeros((0, lo.shape[1]))
    step = 1e-5
    volume = np.prod(hi - lo, 1)

    def gap(x):
        nonlocal asked
        asked += len(x)
        return V.output(net, x) - S.value(prog, x)

    program_slope = lambda x: np.stack([(S.value(prog, x + step * e) - S.value(prog, x - step * e)) / (2 * step) for e in np.eye(d)], 1)

    def gradient(x):
        if exact_gradient:
            return slope(net, program_slope, x)
        base = gap(x)
        return np.stack([(gap(x + step * e) - base) / step for e in np.eye(d)], 1)

    def done(x, y):
        for i in np.argsort(-abs(y))[:3]:
            if abs(y[i]) > eps and V.exact_error(net, prog, x[i]) > Fraction(eps):
                return dict(found=True, seconds=time.perf_counter() - start, asked=asked, x=x[i].tolist())

    while time.perf_counter() - start < seconds:
        n = 4096
        home = np.where(rng.random(n) < .5, rng.integers(0, len(lo), n), rng.choice(len(lo), n, p=volume / volume.sum()))      # half by box, half by volume
        x = rng.uniform(lo[home], hi[home])
        snap = rng.random((n, d)) < rng.random((n, 1)) * (rng.random((n, 1)) < .5)
        x = np.where(snap, np.where(rng.random((n, d)) < .5, lo[home], hi[home]), x)
        if len(elite):
            m = n // 4
            x[:m] = elite[rng.integers(0, len(elite), m)]
            home[:m] = ((x[:m, None] >= lo) & (x[:m, None] <= hi)).all(2).argmax(1)
            change = rng.random((m, d)) < .3
            x[:m] = np.where(change, rng.uniform(lo[home[:m]], hi[home[:m]]), x[:m])
        y = gap(x)
        if r := done(x, y):
            return r
        pick = np.concatenate([np.argsort(-abs(y))[:48], rng.integers(0, n, 16)])
        x, y, home = x[pick], y[pick], home[pick]
        a, b = lo[home], hi[home]
        best, value = x.copy(), abs(y)
        for size in (.5, .25, .25, .1, .1, .05, .05, .02, .02, .01):
            x = np.clip(x + size * (b - a) * np.sign(gradient(x) * np.where(y < 0, -1, 1)[:, None]), a, b)
            y = gap(x)
            better = abs(y) > value
            best[better], value[better] = x[better], abs(y)[better]
            if r := done(x, y):
                return r
        x, _ = V.climb(lambda z: abs(gap(z)), best, a, b, (b - a) / 4, rounds=12)
        y = gap(x)
        if r := done(x, y):
            return r
        elite = np.vstack([elite, x])
        elite = elite[np.argsort(-abs(gap(elite)))[:256]]
    return dict(found=False, seconds=time.perf_counter() - start, asked=asked)


def sample(net, prog, boxes, eps, seconds, seed):
    """Only uniform points of the first box, all the time. On a branch without any slope around it, refining points is a waste of questions."""
    start, rng, asked, (lo, hi) = time.perf_counter(), np.random.default_rng([seed, 512]), 0, boxes[0]
    while time.perf_counter() - start < seconds:
        x = rng.uniform(lo, hi, (4096, len(lo)))
        y = abs(V.output(net, x) - S.value(prog, x))
        asked += len(x)
        i = y.argmax()
        if y[i] > eps and V.exact_error(net, prog, x[i]) > Fraction(eps):
            return dict(found=True, seconds=time.perf_counter() - start, asked=asked, x=x[i].tolist())
    return dict(found=False, seconds=time.perf_counter() - start, asked=asked)


def refute(method, net, prog, boxes, eps, seconds, seed):
    if method == "uniform":
        return sample(net, prog, boxes, eps, seconds, seed)
    if method != "bounds":
        return hunt(net, prog, boxes, eps, seconds, seed, method == "gradients")
    r = V.verify(net, prog, boxes, eps, seconds)
    return dict(found=r["status"] == "counterexample", seconds=r["seconds"], certified=r["status"] == "certified", **({"x": r["x"]} if "x" in r else {}))


def network(k, seed):
    """Recipe `more` of f4_learning, without looking at any method."""
    F.OUT, F.DIM = 0.6, 10
    prog, domain, keys = F.task(k, seed)
    draw = L.sampler("both", prog, domain, keys)
    net = F.train(prog, keys, 64, False, seed, sampler=draw)
    for i in range(8):
        net = F.train(prog, keys, 64, False, 100 * seed + i, steps=4000, lr=1e-3, start=net, sampler=draw)
    return net, prog, domain, keys


# ---------------------------------------------------------------- a branch away from the corners: k inputs must be near k interior values

NEAR, FAR = 0.1, 0.3                                                # inside if all |x_i - c_i| <= NEAR, outside if any >= FAR


def window(k, seed):
    """Program, keys and centres. The branch fills NEAR ** k of the cube and touches no corner."""
    prog, _, keys = F.task(k, seed)
    c = np.random.default_rng([seed, k, 508]).uniform(-.6, .6, k)
    mid = (NEAR + FAR) / 2
    return ("if", [q for i, v in zip(keys, c) for q in ((int(i), ">", float(v - mid)), (int(i), "<=", float(v + mid)))], *prog[2:]), keys, c


def window_batch(keys, c):
    """A third inside, a third with at least one condition failing, a third uniform. Coordinates are also moved to the ends of their range, as in `both`."""
    def draw(net, t, n, rng):
        x, third, k = rng.uniform(-1, 1, (n, F.DIM)), n // 3, len(keys)
        push = lambda v: np.where(abs(v - c) < FAR, c + np.where(v < c, -FAR, FAR), v)
        shape = (2 * third, k)
        inner = c + NEAR * np.where(rng.random(shape) < .25, rng.choice([-1, 1], shape), rng.uniform(-1, 1, shape))
        outer = push(np.where(rng.random(shape) < .5, np.clip(c + rng.uniform(-.5, .5, shape), -1, 1), rng.uniform(-1, 1, shape)))
        miss = rng.random(shape) < 1 / k
        miss[np.arange(len(miss)), rng.integers(0, k, len(miss))] = True
        miss[:third] = False
        x[:2 * third, keys] = np.where(miss, outer, inner)
        v = x[2 * third:, keys]
        band = ~(abs(v - c) <= NEAR).all(1) & ~(abs(v - c) >= FAR).any(1)
        v[band] = push(v[band])
        x[2 * third:, keys] = v
        free = np.setdiff1d(np.arange(F.DIM), keys)
        x[:, free] = np.where(rng.random((n, len(free))) < .25, rng.choice([-1., 1.], (n, len(free))), x[:, free])
        return x
    return draw


def window_built(prog, keys, c, rng):
    """Hand-built: exactly the other program outside the branch, so no question asked there says anything about it. The two sides of each window are two conditions of `built`."""
    net = L.built(prog, np.repeat(keys, 2), 64, rng)
    W, b = net[0]
    for j, (i, v) in enumerate(zip(keys, c)):
        for side, q in ((1, 4 * j), (-1, 4 * j + 2)):
            W[i, q:q + 2], b[q:q + 2] = side, (FAR - side * v, NEAR - side * v)
    return net


def run_window(job):
    """The program ignores the branch and the domain is the whole cube, without any hint. Largest and mean error say whether the network learned it."""
    kind, k, seed, seconds = job
    F.OUT, F.DIM = 0.6, 10                                          # `built` uses IN - OUT = FAR - NEAR
    prog, keys, c = window(k, seed)
    draw, t = window_batch(keys, c), time.perf_counter()
    if kind == "built":
        net = window_built(prog, keys, c, np.random.default_rng([seed, 509]))
    else:
        net = F.train(prog, keys, 64, False, seed, sampler=draw)
        for i in range(8):
            net = F.train(prog, keys, 64, False, 100 * seed + i, steps=4000, lr=1e-3, start=net, sampler=draw)
    row = dict(kind=kind, k=k, seed=seed, training_seconds=time.perf_counter() - t)
    x = draw(None, 0, 300000, np.random.default_rng([seed, 510]))
    e = abs(V.output(net, x) - S.value(prog, x))
    row["mean_inside"], row["largest_inside"] = float(e[:100000].mean()), float(e[:100000].max())
    row["mean_outside"], row["largest_outside"] = float(e[100000:].mean()), float(e[100000:].max())
    cube = [(-np.ones(F.DIM), np.ones(F.DIM))]
    methods = METHODS + ("uniform",)
    for i in np.random.default_rng([seed, k, 511]).permutation(4):
        r = row[methods[i]] = refute(methods[i], net, prog[3], cube, 1.0, seconds, seed)
        r["in_branch"] = "x" in r and bool((abs(np.array(r["x"])[keys] - c) < FAR).all())
    return row


def run(job):
    k, seed, seconds = job
    t = time.perf_counter()
    net, prog, domain, keys = network(k, seed)
    row = dict(k=k, seed=seed, training_seconds=time.perf_counter() - t)
    cube = [(-np.ones(F.DIM), np.ones(F.DIM))]
    for task, args in (("branch", (net, prog[3], cube, 1.0)), ("fault", (net, prog, domain, F.EPS))):
        order = np.random.default_rng([seed, k, 506]).permutation(3)            # the order cannot favour a method
        row[task] = {METHODS[i]: refute(METHODS[i], *args, seconds, seed) for i in order}
    exact = L.built(prog, keys, 32, np.random.default_rng([seed, 507]))
    row["branch_built"] = {m: refute(m, exact, prog[3], cube, 1.0, seconds, seed) for m in METHODS}
    return row
