"""INV-01.07, H4: when does training from zero produce stages? One change at a time. Development. See H4_WHEN.md.
Usage: modal run research/INV-02/modal_exploratory.py --what h4_when"""
import numpy as np

import order as O
import order_limits as L


def shared(program):
    """Three outputs that need only the variables of the middle step of one program. The first one is y."""
    def goal(x):
        u, v = L.state(program, x).T
        v = v / 2 if program == "B" else v
        return np.stack([O.target(x), np.maximum(u, v), abs(u - v)], 1)
    return goal


CHANGES = {
    "none": {},
    "narrow 2": dict(widths=[64, 2, 64, 64]), "narrow 3": dict(widths=[64, 3, 64, 64]), "narrow 4": dict(widths=[64, 4, 64, 64]),
    "outputs A": dict(goal=shared("A")), "outputs B": dict(goal=shared("B")),
    "decay 0.01": dict(decay=.01), "decay 0.1": dict(decay=.1), "decay 0.3": dict(decay=.3)}
JOBS = [(c, i) for c in CHANGES for i in range(1000, 1008)]


def run(job):
    change, i = job
    c = CHANGES[change]
    net = L.train(4, 64, i, **c)
    x = O.inputs(np.random.default_rng(5), 20000)
    V, b = net[-1]
    each = [net[:-1] + [(V[:, j:j + 1], b[j:j + 1])] for j in range(V.shape[1])]                # one network per output
    goal = c["goal"](x) if "goal" in c else O.target(x)[:, None]
    prints = [O.fingerprint(n) for n in each]
    layers = [{m: max(f[l][m] for f in prints) for m in O.MOVES} for l in range(4)]             # forgotten only if it is forgotten for every output
    return dict(change=change, i=i, errors=[float(np.sqrt(((O.forward(n, x)[2] - goal[:, j]) ** 2).mean())) for j, n in enumerate(each)], worst=layers, **L.describe(each[0]))


def stage(row, limit=.125):
    """First layer before the last hidden one that forgets some changes and not all, and which."""
    for l, f in enumerate(row["worst"][:-1]):
        k = [m for m in O.MOVES if f[m] <= limit]
        if k and len(k) < len(f):
            return l + 1, k


# ---------------------------------------------------------------- evaluation of H4_WHEN.md, section 5

EVALUATION = [(c, i) for c in ("none", "narrow 2", "narrow 3") for i in range(4000, 4060)]


def order_found(row, low=.125, high=.5):
    """A, B or C if a layer before the last hidden one forgets exactly its changes and clearly keeps the others; None otherwise.
    `stage` also accepts layers where y is almost finished and everything is small."""
    for f in row["worst"][:-1]:
        for p in "ABC":
            if all(f[m] <= low if m in O.PROGRAMS[p] else f[m] >= (high if m != "stretch" else .2) for m in O.MOVES):
                return p


def reading(rows, error=.01):
    """Networks with error <= .01, and how many have each order."""
    out = {}
    for q in rows:
        k = out.setdefault(q["change"], dict(networks=0, valid=0, A=0, B=0, C=0))
        k["networks"] += 1
        if max(q["errors"]) <= error:
            k["valid"] += 1
            if p := order_found(q):
                k[p] += 1
    return out
