"""INV-01.07, H4d: one program for each region of the inputs? No median: each input gets its own answer, and the regions are searched. Development. See H4_REGIONS.md.
Usage: modal run research/INV-02/modal_exploratory.py --what h4_regions"""
import numpy as np

import order as O
import order_cost as K
import order_limits as L
import order_when as W
import order_why as Y

LOW = .125


def jobs():
    """New to this measure, joined (order known), and the 29 of order_why, already seen."""
    return ([("new", c, i) for c in ("none", "narrow 2", "narrow 3") for i in range(1000, 1008)] + [("joined", t, i) for t in "ABC" for i in range(1000, 1004)]
            + [("seen", c, i) for c, i, _, _ in Y.jobs()])


def points(rng, n):
    """Inputs for which the four changes stay in the domain, and each one changed."""
    x, s = O.pairs(rng, "stretch", n)
    out = {"stretch": s}
    for m, signs in (("flip_b", (1, -1, -1)), ("flip_a", (-1, 1, -1)), ("flip_ab", (-1, -1, 1))):
        q = x * signs
        q[:, 2] = np.sign(q[:, 2]) * rng.uniform(.2, 1, n)
        out[m] = q
    return x, {m: out[m] for m in O.MOVES}


def cuts(x):
    """Yes/no questions about one input: is it above a value? The search is not told that 0 is special."""
    q = [(j, float(t)) for j in range(x.shape[1]) for t in np.quantile(x[:, j], np.linspace(.05, .95, 19))]
    return q, np.stack([x[:, j] > t for j, t in q], 1)


def best_tree(x, label, depth):
    """The tree of at most `depth` questions in a row with fewest mistakes: every tree is tried, so a pattern that needs two questions at once is not missed.
    A tree is a label, or (input, value, tree if below, tree if above)."""
    q, side = cuts(x)
    hot = np.eye(16)[label]

    def leaf(w):
        c = w @ hot
        return c.max(-1), c.argmax(-1)

    def grow(on, d):
        right, k = leaf(on.astype(float))
        best = (right, int(k))
        if d == 1:
            up = leaf((on[:, None] & side).T.astype(float))
            down = leaf((on[:, None] & ~side).T.astype(float))
            i = int((up[0] + down[0]).argmax())
            if up[0][i] + down[0][i] > right:
                best = (up[0][i] + down[0][i], (*q[i], int(down[1][i]), int(up[1][i])))
        elif d:
            for i in range(len(q)):
                (r0, t0), (r1, t1) = grow(on & ~side[:, i], d - 1), grow(on & side[:, i], d - 1)
                if r0 + r1 > best[0]:
                    best = (r0 + r1, (*q[i], t0, t1))
        return best
    return grow(np.ones(len(x), bool), depth)[1]


def leaves(tree, x, on=None, path=()):
    """(path, which inputs, label) of each region."""
    on = np.ones(len(x), bool) if on is None else on
    if isinstance(tree, int):
        return [(path, on, tree)]
    j, t, down, up = tree
    s = x[:, j] > t
    return leaves(down, x, on & ~s, path + ((j, t, 0),)) + leaves(up, x, on & s, path + ((j, t, 1),))


def program(share):
    """The program of a region, from the share of its inputs that forget each change. `done` if y is finished, None if nothing fits."""
    if min(share.values()) >= .9:
        return "done"
    return next((p for p in "ABC" if all(share[m] >= .9 if m in O.PROGRAMS[p] else share[m] <= .25 for m in O.MOVES)), None)


def swap_errors(net, n=1500):
    """As order_cost.swap for A, B and C, one error per input."""
    rng = np.random.default_rng(17)
    bank, x = O.inputs(rng, 100000), O.inputs(rng, n)
    hb, out = O.forward(net, bank)[0], [{} for _ in net[:-1]]
    for p in "ABC":
        u, v = L.state(p, bank), L.state(p, x)
        idx = np.vstack([np.argpartition(sum((q[:, None] - r) ** 2 for q, r in zip(part.T, u.T)), 20, axis=1)[:, :20] for part in np.array_split(v, 30)])
        for l, h in enumerate(hb):
            out[l][p] = O.forward(net[l + 1:], h[idx].mean(1))[2] - O.target(x)
    return x, out


def regions(net, n=1200):
    """For each layer before the last hidden one: the regions found, with their program and the error when it replaces the first layers there."""
    rng = np.random.default_rng(18)
    z = O.inputs(rng, 150)
    (x, x2), (t, t2) = points(rng, n), points(rng, n)
    r, r2 = O.inputs(rng, 1000), O.inputs(rng, 1000)
    at, errors = swap_errors(net)
    out = []
    for l in range(len(net) - 2):
        unit = np.median(Y.each_pair(net, l, r, r2, z))
        gone, gone_t = (np.stack([Y.each_pair(net, l, p, q[m], z) / unit <= LOW for m in O.MOVES], 1) for p, q in ((x, x2), (t, t2)))
        label, label_t = gone @ [1, 2, 4, 8], gone_t @ [1, 2, 4, 8]
        trees = [best_tree(x, label, d) for d in (0, 1, 2)]
        right = [float(np.mean(sum(on * (label_t == k) for _, on, k in leaves(tr, t)))) for tr in trees]
        d = next(d for d in (0, 1, 2) if right[d] >= right[2] - .03)                  # the simplest one that is almost as good, on other inputs
        found = []
        for (path, on, _), (_, where, _) in zip(leaves(trees[d], t), leaves(trees[d], at)):
            share = {m: float(g) for m, g in zip(O.MOVES, gone_t[on].mean(0))} if on.any() else dict.fromkeys(O.MOVES, 0.)
            found.append(dict(path=path, size=float(where.mean()), share=share, program=program(share), swap={p: float(np.sqrt((e[where] ** 2).mean())) if where.any() else None for p, e in errors[l].items()}))
        out.append(dict(right=right, depth=d, regions=found))
    return out


def run(job):
    kind, c, i = job
    net = L.stitched(c, i) if kind == "joined" else L.train(4, 64, i, **W.CHANGES[c])
    x = O.inputs(np.random.default_rng(5), 20000)
    return dict(kind=kind, c=c, i=i, rms=float(np.sqrt(((O.forward(net, x)[2] - O.target(x)) ** 2).mean())), layers=regions(net))
