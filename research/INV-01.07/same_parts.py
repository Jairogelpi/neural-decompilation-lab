"""INV-01.07: do two cases of a function use the same parts of the network? See SAME_PARTS.md.
Usage: modal run research/INV-02/modal_exploratory.py --what same_parts_dev"""
import sys
import time
from pathlib import Path

import numpy as np

import order as O
import order_limits as L

DEPTH, WIDTH, LIMIT, SECONDS = 4, 32, .1, 300                     # hidden layers; units of each block in each layer; 5 % of the range of y, which is 2; time for each proof
SIDES = {1: (("*", ("x", 0), ("x", 1)), [([-1., -1, .2], [1., 1, 1])]),
         -1: (("-", 0., ("*", ("x", 0), ("x", 1))), [([-1., -1, -1], [1., 1, -.2])])}
KINDS = ("different", "trap 1", "same", "trap 2", "from zero")
DEV = [(k, i) for k in KINDS for i in range(9000, 9003)]


# ---------------------------------------------------------------- networks: [(W, b)], a split is one True (group 1) or False per unit and layer

def block(kind, k, seed):
    """Block k (0 or 1) of a network, trained by itself."""
    s = 1 - 2 * k
    y = lambda x: O.target(x)[:, None]
    if kind == "trap 1":                                            # a b for all the inputs, and then the gate
        state = lambda x: np.stack([x[:, 0] * x[:, 1], x[:, 2]], 1)
        first = L.train(2, WIDTH, seed, goal=state)
        second = L.train(2, WIDTH, seed + 2000, draw=lambda rng, n: state(O.inputs(rng, n)), goal=lambda u: s * u[:, :1] * (s * u[:, 1:] > 0))
        (V, c), (M, b, R) = first[-1], second[0]
        net = first[:-1] + [(V @ M, c @ M + b, R)] + second[1:]
    else:
        net = L.train(DEPTH, WIDTH, seed, goal={"different": lambda x: y(x) * (s * x[:, 2:] > 0), "same": lambda x: y(x) / 2, "trap 2": lambda x: y(x) * (s * x[:, :1] > 0)}[kind])
    return [(q[0], q[1]) for q in net]


def together(one, two, rng):
    """The sum of two blocks, with the units shuffled. Returns the network and the split into blocks."""
    net, split, last = [], [], None
    for l, ((V, b), (W, c)) in enumerate(zip(one, two)):
        out = l == len(one) - 1
        M = np.hstack([V, W]) if l == 0 else np.vstack([V, W]) if out else np.block([[V, np.zeros((len(V), W.shape[1]))], [np.zeros((len(W), V.shape[1])), W]])
        M = M if last is None else M[last]
        if out:
            return net + [(M, b + c)], split
        last = rng.permutation(M.shape[1])
        net.append((M[:, last], np.concatenate([b, c])[last]))
        split.append(last < V.shape[1])


def network(kind, i):
    seed = i + 100000 * KINDS.index(kind)                          # no two networks start from the same weights
    if kind == "from zero":
        return [(q[0], q[1]) for q in L.train(DEPTH, 2 * WIDTH, seed)], None
    return together(block(kind, 0, seed), block(kind, 1, seed + 1000), np.random.default_rng([seed, 605]))


def only(net, keep):
    """The network with only some units."""
    last, out = np.ones(len(net[0][0]), bool), []
    for (W, b), k in zip(net, [*keep, np.ones(1, bool)]):
        out.append((W[last][:, k], b[k]))
        last = k
    return out


def output(net, x):
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
    return (x @ net[-1][0] + net[-1][1])[:, 0]


# ---------------------------------------------------------------- the three ways to split

def uses(net, x):
    """Use of each unit: mean square of the change of y when each of its input weights changes by the same small share, at random."""
    hs, on = [x], []
    for W, b in net[:-1]:
        z = hs[-1] @ W + b
        on.append(z > 0)
        hs.append(np.maximum(z, 0))
    g, out = np.tile(net[-1][0][:, 0], (len(x), 1)), []
    for (W, b), o, h in zip(net[-2::-1], on[::-1], hs[-2::-1]):
        g = g * o
        out.append((g ** 2 * (h ** 2 @ W ** 2 + b ** 2)).mean(0))
        g = g @ W.T
    return out[::-1]


def activity(net, x):
    out = []
    for W, b in net[:-1]:
        x = np.maximum(x @ W + b, 0)
        out.append((x ** 2).mean(0))
    return out


def by(measure, net, x):
    """Each unit goes to the case that uses it more, relative to the total of that case."""
    p, q = (measure(net, x[s * x[:, 2] > 0]) for s in (1, -1))
    P, Q = (sum(v.sum() for v in m) + 1e-300 for m in (p, q))
    return [a / P > b / Q for a, b in zip(p, q)]


def mask_gradient(net, x, masks):
    """Mean square error when each input x has its own mask, and its gradient for the masks (one array of inputs by units for each layer)."""
    hs, raw = [x], []
    for (W, b), m in zip(net, masks):
        raw.append(np.maximum(hs[-1] @ W + b, 0))
        hs.append(raw[-1] * m)
    e = (hs[-1] @ net[-1][0] + net[-1][1])[:, 0] - O.target(x)
    g, out = 2 * e[:, None] / len(x) * net[-1][0][:, 0], []
    for (W, _), r, m in zip(net[-2::-1], raw[::-1], masks[::-1]):
        out.append(g * r)
        g = (g * m * (r > 0)) @ W.T
    return float((e ** 2).mean()), out[::-1]


def learned(net, rng, steps=10000, lr=.03, starts=3, masks=8, each=64):
    """After Csordas et al. (2010.02066): the network is frozen and the choice of each unit is learned, with samples of 0 and 1 (Gumbel-sigmoid, temperature 1).
    The case c > 0 sees the units of group 1 and c < 0 the others. The best of several starts, by its error on other samples."""
    best, x2 = None, O.inputs(rng, 5000)
    side2 = x2[:, 2:] > 0
    for _ in range(starts):
        logit = [rng.normal(0, .1, W.shape[1]) for W, _ in net[:-1]]
        m, v = [np.zeros_like(q) for q in logit], [np.zeros_like(q) for q in logit]
        for t in range(1, steps + 1):
            x = O.inputs(rng, masks * each)
            sign = np.where(x[:, 2:] > 0, 1., -1.)
            soft = [1 / (1 + np.exp(-(q + rng.logistic(size=(masks, len(q)))))) for q in logit]
            _, grads = mask_gradient(net, x, [np.where(sign > 0, h, 1 - h) for h in (np.repeat(s > .5, each, 0).astype(float) for s in soft)])
            for q, s, g, a, b in zip(logit, soft, grads, m, v):
                d = ((g * sign).reshape(masks, each, -1).sum(1) * s * (1 - s)).sum(0)
                a += .1 * (d - a)
                b += .001 * (d * d - b)
                q -= lr * (a / (1 - .9 ** t)) / (np.sqrt(b / (1 - .999 ** t)) + 1e-12)
        split = [q > 0 for q in logit]
        e = mask_gradient(net, x2, [np.where(side2, k, ~k).astype(float) for k in split])[0]
        if best is None or e < best[0]:
            best = e, split
    return best[1]


# ---------------------------------------------------------------- the three points of the claim

def judge(net, split, x):
    """Samples first, and the verifier only if they do not refute it. Errors as a share of the range of y."""
    sys.path.append(str(Path(__file__).resolve().parent.parent / "INV-02"))
    import verifier
    groups = {1: only(net, split), -1: only(net, [~k for k in split])}
    r = dict(units=[int(k.sum()) for k in split], right={}, swapped={}, typical_swapped={}, proof={})
    wrong = True
    for s, (prog, _) in SIDES.items():
        q = x[s * x[:, 2] > 0]
        good, bad = (abs(output(groups[g], q) - O.target(q)) for g in (s, -s))
        r["right"][s], r["swapped"][s], r["typical_swapped"][s] = float(good.max()) / 2, float(bad.max()) / 2, float(np.median(bad)) / 2
        wrong &= bool(verifier.exact_error(groups[-s], prog, q[bad.argmax()]) > LIMIT)
    if max(r["right"].values()) * 2 > LIMIT:
        return r | dict(status="refuted by samples")
    if not wrong:
        return r | dict(status="swapped groups do not fail")
    for s, (prog, domain) in SIDES.items():
        p = verifier.verify(groups[s], prog, domain, LIMIT, SECONDS)
        r["proof"][s] = dict(status=p["status"], bound=p.get("bound"), seconds=p["seconds"])
        if p["status"] != "certified":
            return r | dict(status=p["status"])
    return r | dict(status="certified")


def run(job):
    kind, i = job
    t = time.perf_counter()
    net, blocks = network(kind, i)
    rng = np.random.default_rng([i, KINDS.index(kind), 606])
    x, test = O.inputs(rng, 20000), O.inputs(rng, 100000)
    e = output(net, test) - O.target(test)
    row = dict(kind=kind, i=i, error=float(np.sqrt((e ** 2).mean())) / 2, largest=float(abs(e).max()) / 2, train_seconds=time.perf_counter() - t, splits={})
    ways = dict(ours=lambda: by(uses, net, x), activity=lambda: by(activity, net, x), learned=lambda: learned(net, rng)) | ({"blocks": lambda: blocks} if blocks else {})
    done = {}
    for name, way in ways.items():
        t = time.perf_counter()
        split = way()
        spent, key = time.perf_counter() - t, np.concatenate(split).tobytes()
        if key not in done:
            done[key] = judge(net, split, test)
        row["splits"][name] = done[key] | dict(split_seconds=spent, as_blocks=blocks and float(np.mean(np.concatenate(split) == np.concatenate(blocks))))
    return row


def table(rows):
    for r in rows:
        print(f"{r['kind']:10s} {r['i']} largest error {r['largest']:.3f}")
        for n, q in r["splits"].items():
            print(f"    {n:9s} {q['status']:27s} right {max(q['right'].values()):.3f} swapped {min(q['swapped'].values()):.3f} typical {min(q['typical_swapped'].values()):.3f} as blocks {q['as_blocks'] if q['as_blocks'] is None else round(q['as_blocks'], 2)} units {q['units']} {q['split_seconds']:.0f}s proof {sum(p['seconds'] for p in q['proof'].values()):.0f}s")
