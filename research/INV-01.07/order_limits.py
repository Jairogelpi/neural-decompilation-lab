"""INV-01.07, H4: its limits, on development networks. How much error it stands, programs that explain only half, and first trained networks. See H4_LIMITS.md.
Usage: modal run research/INV-02/modal_exploratory.py --what h4_limits"""
import time

import numpy as np

import order as O

ERRORS = (.005, .01, .02, .03, .05)
JOBS = ([("error", arm, e, i) for arm in ("base", "both") for e in ERRORS for i in range(1000, 1009)]
        + [("arm", arm, None, i) for arm in ("base", "both", "extra", "mixture", "random", "folded", "early") for i in range(1000, 1012)]
        + [("trained", d, w, i) for d, w in ((2, 64), (3, 32), (3, 64), (3, 128)) for i in range(1000, 1006)])


def state(p, x):
    """The variables of each program at its middle step. The output is their product; the last one of B and D is a sign."""
    a, b, s = x[:, 0], x[:, 1], np.sign(x[:, 2])
    return np.stack({"A": (a, s * b), "B": (a * b, s), "C": (s * a, b), "D": (abs(a), abs(b), s * np.sign(a * b))}[p], 1)


def use(net, n=150):
    """For each layer and program: does the rest of the network do with the layer what the program says, and all of it?
    Moving the layer by h(x) - h(x') must move the output as moving the variables by the same difference. Relative error, 0 = exactly.
    Only where the moved variables stay in their range, and signs are not moved."""
    rng = np.random.default_rng(13)
    z, x, x2 = O.inputs(rng, n), O.inputs(rng, n), O.inputs(rng, n)
    x2[:, 2] = abs(x2[:, 2]) * np.sign(x[:, 2])
    hz, _, y = O.forward(net, z)
    out = []
    for l, (u, v) in enumerate(zip(O.forward(net, x)[0], O.forward(net, x2)[0])):
        real = O.forward(net[l + 1:], (hz[l][:, None] + (u - v)[None]).reshape(-1, u.shape[1]))[2].reshape(n, n) - y[:, None]
        row = {}
        for p in O.PROGRAMS:
            sz, move = state(p, z), state(p, x) - state(p, x2)
            to = sz[:, None] + move[None]
            ok = (abs(to) <= 1 + 1e-9).all(2) & ((to >= 0)[..., :2].all(2) if p == "D" else True)
            if p in "BD":
                ok &= move[None, :, -1] == 0
            said = to.prod(2) - sz.prod(1)[:, None]
            row[p] = float(np.sqrt(((real - said)[ok] ** 2).mean() / (said[ok] ** 2).mean()))
        out.append(row)
    return out


def layer_scores(prints):
    """As order.scores, one row per layer."""
    floor = max(O.FLOOR, *prints[-1].values())
    return [{p: (max(f[m] for m in same) + floor) / (min(f[m] for m in O.MOVES if m not in same) + floor) for p, same in O.PROGRAMS.items()} for f in prints]


def with_error(arm, i, wanted):
    """The network of `order`, with the noise that gives it the wanted error (within 10 %)."""
    lo, hi = 0., .05
    x = O.inputs(np.random.default_rng(5), 5000)
    for _ in range(30):
        O.NOISE = (lo + hi) / 2
        net, truth = O.build(arm, i)
        e = float(np.sqrt(((O.forward(net, x)[2] - O.target(x)) ** 2).mean()))
        if abs(e / wanted - 1) < .1:
            break
        lo, hi = (O.NOISE, hi) if e < wanted else (lo, O.NOISE)
    return net, truth


STITCHED = ([("stitched", t, None, i) for t in "ABC" for i in range(1000, 1004)] + [("trained", 4, 64, i) for i in range(1000, 1006)])


def train(depth, width, seed, steps=30000, size=512, lr=3e-3, draw=O.inputs, goal=lambda x: O.target(x)[:, None], start=None, widths=None, decay=0.):
    rng = np.random.default_rng([seed, depth, width, 601])
    x, y = (lambda q: (q, goal(q)))(draw(rng, 2))
    sizes = (x.shape[1], *(widths or [width] * depth), y.shape[1])
    p = [q.copy() for layer in start for q in layer[:2]] if start else [q for n, m in zip(sizes, sizes[1:]) for q in (rng.normal(0, np.sqrt(2 / n), (n, m)), np.zeros(m))]
    m, v = [np.zeros_like(q) for q in p], [np.zeros_like(q) for q in p]
    for t in range(1, steps + 1):
        h = [draw(rng, size)]
        y = goal(h[0])
        for l in range(depth):
            h.append(np.maximum(h[-1] @ p[2 * l] + p[2 * l + 1], 0))
        g = 2 * (h[-1] @ p[-2] + p[-1] - y) / size
        grads = []
        for l in range(depth, -1, -1):
            grads = [h[l].T @ g, g.sum(0)] + grads
            if l:
                g = (g @ p[2 * l].T) * (h[l] > 0)
        rate = lr * .5 * (1 + np.cos(np.pi * t / steps))
        for q, d, a, b in zip(p, grads, m, v):
            a += .1 * (d - a)
            b += .001 * (d * d - b)
            q -= rate * ((a / (1 - .9 ** t)) / (np.sqrt(b / (1 - .999 ** t)) + 1e-8) + decay * q * (q.ndim == 2))
    return [(p[2 * l], p[2 * l + 1], np.eye(len(p[2 * l + 1]))) for l in range(depth)] + [(p[-2], p[-1])]


def halves(truth, seed):
    """One part learns the variables of the middle step, another one the last step."""
    return (train(2, 64, seed, goal=lambda x: state(truth, x)),
            train(2, 64, seed + 500, draw=lambda rng, n: state(truth, O.inputs(rng, n)), goal=lambda u: u.prod(1, keepdims=True)))


def join(first, second):
    (V, c), (W, b, R) = first[-1], second[0]
    return first[:-1] + [(V @ W, c @ W + b, R)] + second[1:]


def stitched(truth, seed):
    """A network with trained weights and known order: two parts learned apart, and joined.
    Its second hidden layer is read only through the variables of the middle step."""
    return join(*halves(truth, seed))


def describe(net):
    x = O.inputs(np.random.default_rng(5), 20000)
    e, f = O.forward(net, x)[2] - O.target(x), O.fingerprint(net)
    return dict(rms=float(np.sqrt((e ** 2).mean())), largest=float(abs(e).max()), layers=f, score=layer_scores(f), use=use(net))


def run_stitched(job):
    """The joined network, and after training it as a whole: as it is, or with 10 % of noise first. The output is the same, the order may be lost."""
    kind, a, b, i = job
    if kind == "trained":
        return dict(kind=kind, a=a, b=b, i=i, truth=None, stage="from zero", **describe(train(a, b, i)))
    net, rows = stitched(a, i), []
    noise = np.random.default_rng([i, 602])
    shaken = [tuple(q * (1 + .1 * noise.normal(size=q.shape)) for q in layer[:2]) + tuple(layer[2:]) for layer in net]
    for stage, start, steps in (("joined", net, 0), ("trained on", net, 10000), ("shaken", shaken, 10000)):
        n = train(4, 64, i + 900, steps=steps, lr=1e-3, start=start) if steps else net
        rows.append(dict(stage=stage, **describe(n)))
    return dict(kind=kind, a=a, b=b, i=i, truth=a, stages=rows)


def run(job):
    kind, a, b, i = job
    t = time.perf_counter()
    truth, attempt = None, 0
    x = O.inputs(np.random.default_rng(5), 20000)
    if kind == "trained":
        net = train(a, b, i)
    elif kind == "error":
        net, truth = with_error(a, i, b)
    else:
        while True:
            net, truth = O.build(a, i, attempt)
            if np.sqrt(((O.forward(net, x)[2] - O.target(x)) ** 2).mean()) <= O.LIMIT[a]:
                break
            attempt += 1
    e = O.forward(net, x)[2] - O.target(x)
    f = O.fingerprint(net)
    return dict(kind=kind, a=a, b=b, i=i, truth=truth, rms=float(np.sqrt((e ** 2).mean())), largest=float(abs(e).max()), layers=f, score=layer_scores(f), use=use(net), seconds=time.perf_counter() - t)


# ---------------------------------------------------------------- evaluation of H4_LIMITS.md, section 6

EVALUATION = [("stitched", t, None, i) for t in "ABC" for i in range(3000, 3010)] + [("trained", 4, 64, i) for i in range(3000, 3030)]
EXPECTED = {"A": {"flip_b"}, "B": {"flip_ab", "stretch"}, "C": {"flip_a"}}


def kept(row):
    return [p for p in O.PROGRAMS if any(s[p] <= O.KEEP and u[p] <= .3 for s, u in zip(row["score"], row["use"]))]


def partial_list(row, limit=.125):
    """The changes forgotten in the first layer that forgets some but not all."""
    for f in row["layers"]:
        k = {m for m, v in f.items() if v <= limit}
        if k and len(k) < len(f):
            return k
    return set()


def reading(rows):
    """The three counts of section 6."""
    joined = [(q["truth"], next(s for s in q["stages"] if s["stage"] == "trained on")) for q in rows if q["kind"] == "stitched"]
    zero = [q for q in rows if q["kind"] == "trained"]
    return dict(joined=len(joined), only_true_kept=sum(kept(s) == [t] for t, s in joined), expected_list=sum(partial_list(s) == EXPECTED[t] for t, s in joined),
                zero=len(zero), nothing_seen=sum(not kept(q) and not partial_list(q) for q in zero))
