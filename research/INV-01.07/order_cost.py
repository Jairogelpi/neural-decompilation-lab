"""INV-01.07, H4: two questions after H4_WHEN.md. Development. See H4_COST.md.
swap   can the first layers be replaced by the program? The layer is rebuilt from the variables of the program alone, and the rest of the network goes on
cost   y = 4 a b c, always the same function. Only the inputs change: when b c takes few values, joining b and c first keeps the least
Usage: modal run research/INV-02/modal_exploratory.py --what h4_cost"""
import numpy as np

import order as O
import order_limits as L
import order_when as W

SWAP = ([("swap", c, i) for c in ("none", "narrow 2", "narrow 3") for i in range(1000, 1008)] + [("swap", t, i) for t in "ABC" for i in range(1000, 1004)])
COST = [("cost", (kind, w), i) for kind in ("cheap bc", "independent") for w in (2, 3, 64) for i in range(1000, 1008)]
JOBS = SWAP + COST


def swap(net, near=20, n=500):
    """For each layer and program: error of the output (y has standard deviation 0.33) when the layer is the mean of the layers of the `near` inputs,
    out of 100 000 others, with the closest variables. `y` keeps only the output, `all` keeps a, b and s."""
    rng = np.random.default_rng(15)
    bank, x = O.inputs(rng, 100000), O.inputs(rng, n)
    hb, hx, y = O.forward(net, bank)[0], O.forward(net, x)[0], O.target(x)
    keep = {p: (lambda q, p=p: L.state(p, q)) for p in "ABC"} | {"y": lambda q: O.target(q)[:, None], "all": lambda q: np.stack([q[:, 0], q[:, 1], np.sign(q[:, 2])], 1)}
    out = [{} for _ in hx]
    for p, f in keep.items():
        u, v = f(bank), f(x)
        idx = np.vstack([np.argpartition(sum((q[:, None] - r) ** 2 for q, r in zip(part.T, u.T)), near, axis=1)[:, :near] for part in np.array_split(v, 10)])
        for l, h in enumerate(hb):
            out[l][p] = float(np.sqrt(((O.forward(net[l + 1:], h[idx].mean(1))[2] - y) ** 2).mean()))
    return out


SIZES = (.125, .25)                                                 # of b c
JOINS = ("ab", "ac", "bc")
CHANGES = tuple(k + "_" + j for j in JOINS for k in ("flip", "stretch"))


def cheap(rng, n):
    """a free, b free, and b c only one of four values. The size of b is between 1/4 and 1."""
    b = 4 ** -rng.uniform(0, 1, n) * rng.choice([-1, 1], n)
    return np.stack([rng.uniform(-1, 1, n), b, rng.choice(SIZES, n) * rng.choice([-1, 1], n) / b], 1)


def independent(rng, n):
    """Each input alone is as in `cheap`, but c does not depend on b."""
    x = cheap(rng, n)
    x[:, 2] = cheap(rng, n)[:, 2]
    return x


def pairs(rng, change, n):
    """Pairs with the same y, all possible in `cheap`: two signs change, or one input doubles and another one halves."""
    kind, join = change.split("_")
    i, j = ("abc".index(q) for q in join)
    x = cheap(rng, 100 * n)
    x2 = x.copy()
    if kind == "flip":
        x2[:, [i, j]] *= -1
    else:
        t = rng.choice([.5, 2], len(x))
        x2[:, i] *= t
        x2[:, j] /= t
    k = abs(x2[:, 1] * x2[:, 2])
    ok = (abs(x[:, 0]) >= .3) & (abs(x2[:, 0]) >= .3) & (abs(x2[:, 0]) <= 1) & (abs(x2[:, 1]) >= .25) & (abs(x2[:, 1]) <= 1) & (np.isclose(k, .125) | np.isclose(k, .25))
    return x[ok][:n], x2[ok][:n]


def goal(x):
    return 4 * x.prod(1, keepdims=True)


def joined_first(layers, low=.125):
    """The pair that the network joins first: its two changes are forgotten and the others clearly kept, in a layer before the last hidden one."""
    for f in layers[:-1]:
        for j in JOINS:
            if all(f[c] <= low if c.endswith(j) else f[c] >= (.5 if c[0] == "f" else .2) for c in CHANGES):
                return j


def run(job):
    what, c, i = job
    if what == "swap":
        net = L.stitched(c, i) if c in "ABC" else L.train(4, 64, i, **W.CHANGES[c])
        d = L.describe(net)
        return dict(what=what, c=c, i=i, rms=d["rms"], layers=d["layers"], swap=swap(net))
    kind, w = c
    draw = cheap if kind == "cheap bc" else independent
    net = L.train(4, 64, i, draw=draw, goal=goal, widths=[64, w, 64, 64])
    x = draw(np.random.default_rng(5), 20000)
    e = O.forward(net, x)[2] - goal(x)[:, 0]
    return dict(what=what, c=kind, width=w, i=i, rms=float(np.sqrt((e ** 2).mean())), sd=float(goal(x).std()), layers=O.fingerprint(net, inputs=cheap, pairs=pairs, moves=CHANGES))


# ---------------------------------------------------------------- evaluation of H4_COST.md, section 5

EVALUATION = [("swap", c, i) for c in ("narrow 2", "narrow 3") for i in range(4000, 4060)]


def replaced(row):
    """(order found, can its program replace the first layers there?). Error at most a fifth of the size of y, and at most half of that of the other programs and of y alone."""
    for l, f in enumerate(row["layers"][:-1]):
        if p := W.order_found(dict(worst=[f, {}])):
            s = row["swap"][l]
            return p, s[p] <= .066 and s[p] <= .5 * min(s[q] for q in "ABCy" if q != p)
    return None, None


def reading(rows, error=.01):
    """Among networks with error <= .01: how many have an order, and in how many of them the program can replace the first layers."""
    out = {}
    for q in rows:
        if q["what"] == "swap" and q["rms"] <= error:
            k = out.setdefault(q["c"], dict(valid=0, order=0, replaced=0))
            p, ok = replaced(q)
            k["valid"] += 1
            k["order"] += p is not None
            k["replaced"] += bool(ok)
    return out
