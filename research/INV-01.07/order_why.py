"""INV-01.07, H4: why can the program not replace the first layers in 13 of 29 networks with an order? Diagnosis after the evaluation. See H4_COST.md, section 7.
Usage: modal run research/INV-02/modal_exploratory.py --what h4_why"""
import json
from pathlib import Path

import numpy as np

import order as O
import order_cost as K
import order_limits as L
import order_when as W


def jobs():
    """The networks with an order: (change, seed, program, layer from 0)."""
    out = []
    for q in json.loads((Path(__file__).parent / "results" / "h4_swap.json").read_text(encoding="utf8")):
        p, _ = K.replaced(q)
        if p and q["rms"] <= .01:
            out.append((q["c"], q["i"], p, next(l for l, f in enumerate(q["layers"][:-1]) if W.order_found(dict(worst=[f, {}])))))
    return out


def each_pair(net, l, x, x2, z):
    """As order.fingerprint at one layer, one number per pair."""
    hz, _, y = O.forward(net, z)
    d = O.forward(net, x)[0][l] - O.forward(net, x2)[0][l]
    r = O.forward(net[l + 1:], (hz[l][:, None] + d[None]).reshape(-1, d.shape[1]))[2].reshape(len(z), -1) - y[:, None]
    return np.sqrt((r ** 2).mean(0))


def run(job):
    c, i, p, l = job
    net = L.train(4, 64, i, **W.CHANGES[c])
    rng = np.random.default_rng(16)
    z = O.inputs(rng, 150)
    unit = np.median(each_pair(net, l, O.inputs(rng, 1000), O.inputs(rng, 1000), z))
    zones = lambda x: (x > 0) @ [4, 2, 1]                                                # signs of a, b, c
    moves = {}
    for m in O.PROGRAMS[p]:
        x, x2 = O.pairs(rng, m, 1600)
        d = each_pair(net, l, x, x2, z) / unit
        moves[m] = dict(median=float(np.median(d)), over=float((d > .125).mean()), zones=[float((d[zones(x) == k] > .125).mean()) for k in range(8)])
    # pairs with the same variables, anywhere in the domain: the closest of 100 000
    x, bank = O.inputs(rng, 1000), O.inputs(rng, 100000)
    u, v = L.state(p, x), L.state(p, bank)
    idx = np.vstack([np.argpartition(sum((q[:, None] - r) ** 2 for q, r in zip(part.T, v.T)), 20, axis=1)[:, :20] for part in np.array_split(u, 20)])
    d = each_pair(net, l, x, bank[idx[:, 0]], z) / unit
    h = O.forward(net, bank)[0][l]
    e = O.forward(net[l + 1:], h[idx].mean(1))[2] - O.target(x)
    small = np.minimum(abs(x[:, 0]), abs(x[:, 1])) < .3
    part = lambda q: float(np.sqrt((q ** 2).mean()))
    return dict(c=c, i=i, p=p, layer=l + 1, moves=moves, any=dict(median=float(np.median(d)), over=float((d > .125).mean()), over_small=float((d[small] > .125).mean()), over_large=float((d[~small] > .125).mean())),
                swap=part(e), swap_small=part(e[small]), swap_large=part(e[~small]), swap_zones=[part(e[zones(x) == k]) for k in range(8)])
