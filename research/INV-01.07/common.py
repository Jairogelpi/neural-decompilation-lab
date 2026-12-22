"""INV-01.07 revision 3: one battery of interventions on which every class of program makes a prediction, through a linear reader of its variables."""
from itertools import combinations

import numpy as np

import directions as D
import method as M
import nets as N

CLASSES = {"both": "select", "gated": "gated", "correct0": "correct0_gated", "correct1": "correct1_gated"}  # class -> form that represents it


def reader(net, layer, form, prog, rng, n=20000):
    """Program output as a function of the activations: least squares from the activations to each variable, fitted without interventions."""
    x = N.inputs(rng, n)
    v = prog(x)
    names = list(dict.fromkeys(D.ORDER[form]))
    A = np.c_[N.hidden(net, x)[layer], np.ones(n)]
    C = np.linalg.lstsq(A, np.stack([v[a] for a in names], 1), rcond=1e-8)[0]
    def read(h):
        got = dict(zip(names, (np.c_[h, np.ones(len(h))] @ C).T))
        return M.readout(form, {"g": None, **got})
    return read


def interchanges(net, layer, blocks, rng, n):
    """n interventions shared among all single blocks and all pairs of blocks; each block takes its value from its own source input."""
    sets = [(b,) for b in blocks] + list(combinations(blocks, 2))
    base, new = [], []
    for s in sets:
        h = N.hidden(net, N.inputs(rng, n // len(sets)))[layer]
        k = h.copy()
        for B in s:
            k = k + ((N.hidden(net, N.inputs(rng, len(h)))[layer] - h) @ B) @ B.T
        base.append(h)
        new.append(k)
    return np.concatenate(base), np.concatenate(new)


def compare(net, layer, prog, rng, k=4, n=6000):
    """Scores of every class on the common battery, and on the interventions where the classes disagree by more than the tolerance."""
    parts, loss = [], {}
    for c, form in CLASSES.items():
        R, loss[c] = D.learn(net, layer, form, prog, k, rng)
        parts.append(interchanges(net, layer, [R[:, i * k:(i + 1) * k] for i in range(len(D.ORDER[form]))], rng, n))
    Q = D.retract(rng.normal(size=(N.WIDTH, 3 * k)))
    parts.append(interchanges(net, layer, [Q[:, i * k:(i + 1) * k] for i in range(3)], rng, n))
    h, new = (np.concatenate(p) for p in zip(*parts))
    base, actual = N.tail(net, layer, h), N.tail(net, layer, new)
    pred = {}
    for c, form in CLASSES.items():
        read = reader(net, layer, form, prog, np.random.default_rng(12))
        pred[c] = base + read(new) - read(h)
    P = np.stack(list(pred.values()))
    apart = np.ptp(P, 0) > M.TOL
    return dict(loss=loss, share_apart=float(apart.mean()), largest_gap_between_gated_classes=float(np.ptp(P[1:], 0).max()),
                all={c: M.score(base, actual, p) for c, p in pred.items()},
                apart={c: M.score(base[apart], actual[apart], p[apart]) for c, p in pred.items()} if apart.any() else None)
