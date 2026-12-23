"""INV-01.07, exploratory, after closing: can the false "yes" of K5 be seen from outside, and does a check that learns nothing get the controls right?

collide:  share of inputs whose nearest neighbour in the layer has another value of the unused branch. Clearly above 0: the layer does not hold that value.
          0 only means that it could be computed from the layer, not that it is stored or used.
natural:  after the learned intervention of revision 4, are the successful states inside what the network does on natural inputs of the other side?
Usage: modal run research/INV-02/modal_exploratory.py --what dev
"""
import numpy as np
from scipy.spatial import cKDTree

import method as M
import nets as N
import stored as S
from controls_r4 import CASES


def collide(job):
    kind, layers = job
    net, rng, rows = N.train("T1", kind) if isinstance(kind, int) else N.hand_built(kind)[0], np.random.default_rng(31), []
    for layer, sign in layers:
        x = S.side(rng, 60000, sign)
        f = S.content(net, "right", x, sign)
        h = N.hidden(net, x)[layer]
        near = cKDTree(h).query(h[:20000], k=2)[1][:, 1]
        rows.append(dict(net=f"dev{kind}" if isinstance(kind, int) else kind, layer=layer + 1, unused="a*b" if sign > 0 else "a+b", collisions=float((abs(f[:20000] - f[near]) > M.TOL).mean())))
    return rows


def natural(job):
    kind, layer, sign, stored, k = job
    net, rng, n = N.hand_built(kind)[0], np.random.default_rng(32), 8000
    R, _ = S.learn(net, layer, sign, "right", k, np.random.default_rng([14, layer, k]))
    x, s, t = S.side(rng, n, sign), S.side(rng, n, sign), S.side(rng, n, -sign)
    h, hs, ht = (N.hidden(net, z)[layer] for z in (x, s, t))
    U, G = R[:, :k], R[:, k:]
    new = h + (hs - h) @ U @ U.T + (ht - h) @ G @ G.T
    want = S.content(net, "right", s, sign)
    far = abs(want - S.content(net, "right", x, sign)) > M.TOL
    ok = far & (abs(N.tail(net, layer, new) - want) <= M.TOL)
    W, b = net[layer + 1]
    ref, held = N.hidden(net, S.side(rng, 40000, -sign)), N.hidden(net, t)
    row = dict(net=kind, layer=layer + 1, unused="a*b" if sign > 0 else "a+b", stored=stored, k=k, step2=float(ok.sum() / far.sum()))
    for name, state, q in (("this_layer", new, layer), ("next_layer", np.maximum(new @ W + b, 0), layer + 1)):
        tree = cKDTree(ref[q])
        inside = ((state[ok] >= ref[q].min(0) - 1e-6) & (state[ok] <= ref[q].max(0) + 1e-6)).all(1)
        usual = np.quantile(tree.query(held[q])[0], 0.99)
        row[name] = dict(all_units_in_range=float(inside.mean()), as_close_as_natural=float((tree.query(state[ok])[0] <= usual).mean()))
    return row


COLLIDE = [(c[0], [c[1:3]]) for c in CASES] + [(s, [(q, d) for q in (0, 1) for d in (1, -1)]) for s in range(5)]
NATURAL = [("K5", 1, 1, False, 1), ("K5", 1, 1, False, 4), ("K6", 1, 1, True, 4), ("K1", 0, 1, True, 4)]
