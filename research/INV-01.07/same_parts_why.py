"""INV-01.07: why did no method find the split in development? See SAME_PARTS.md.
Usage: modal run research/INV-02/modal_exploratory.py --what same_parts_why"""
import numpy as np
from scipy.sparse import block_array, csr_array
from scipy.sparse.csgraph import connected_components

import order as O
import same_parts as P


def pieces(net):
    """The rival that needs nothing: hidden units joined by weights that are not zero. A split if there are two pieces."""
    sizes = [W.shape[1] for W, _ in net[:-1]]
    links = [[csr_array((n, m)) for m in sizes] for n in sizes]
    for l, (W, _) in enumerate(net[1:-1]):
        links[l][l + 1] = csr_array(W != 0)
    n, label = connected_components(block_array(links), directed=False)
    return np.split(label == 0, np.cumsum(sizes)[:-1]) if n == 2 else None


def loss(net, split, x):
    side = x[:, 2:] > 0
    return P.mask_gradient(net, x, [np.where(side, k, ~k).astype(float) for k in split])[0]


def descend(net, split, x, most=300):
    """Changes one unit at a time, always the one that lowers the error most, until none does."""
    split, now = [k.copy() for k in split], loss(net, split, x)
    for _ in range(most):
        tries = []
        for l, k in enumerate(split):
            for j in range(len(k)):
                k[j] = ~k[j]
                tries.append((loss(net, split, x), l, j))
                k[j] = ~k[j]
        e, l, j = min(tries)
        if e >= now:
            break
        now = e
        split[l][j] = ~split[l][j]
    return split


def best_side(net, split, x):
    """Which piece is group 1 is not known: the way with less error."""
    return min((split, [~k for k in split]), key=lambda s: loss(net, s, x))


def run(job):
    kind, i = job
    net, blocks = P.network(kind, i)
    rng = np.random.default_rng([i, P.KINDS.index(kind), 607])
    x, few, test = O.inputs(rng, 20000), O.inputs(rng, 1000), O.inputs(rng, 100000)
    ours, learned = P.by(P.uses, net, x), P.learned(net, rng)
    splits = {"ours": ours, "learned": learned, "ours, then one by one": descend(net, ours, few), "learned, then one by one": descend(net, learned, few), "learned, 4 times longer": P.learned(net, rng, steps=40000)}
    if (p := pieces(net)) is not None:
        splits["pieces"] = best_side(net, p, x)
    row = dict(kind=kind, i=i, splits={n: P.judge(net, s, test) for n, s in splits.items()}, loss={n: loss(net, s, test) for n, s in splits.items()})
    if blocks:
        p, q = (P.uses(net, x[s * x[:, 2] > 0]) for s in (1, -1))
        total = [sum(v.sum() for v in m) for m in (p, q)]
        row["loss"]["blocks"] = loss(net, blocks, test)
        row["use_of_the_other_block"] = [float(sum(v[~k].sum() for v, k in zip(p, blocks)) / total[0]), float(sum(v[k].sum() for v, k in zip(q, blocks)) / total[1])]
        row["wrong_units"] = [int((a != b).sum()) for a, b in zip(ours, blocks)]
        row["wrong_and_dead"] = [int(((a != b) & (u + v == 0)).sum()) for a, b, u, v in zip(ours, blocks, p, q)]
    return row


def table(rows):
    for r in rows:
        print(r["kind"], r["i"], "| use of the other block", [round(v, 3) for v in r.get("use_of_the_other_block", [])], "wrong", r.get("wrong_units"), "of them dead", r.get("wrong_and_dead"), "| blocks", r["loss"].get("blocks"))
        for n, q in r["splits"].items():
            print("   ", n, "|", q["status"], "| largest", round(max(q["right"].values()), 3), "| mean square", round(r["loss"][n], 6))
