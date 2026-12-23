"""INV-01.07: do the errors of a network show the order of its calculation? See SHARED_ERRORS.md.
Usage: modal run research/INV-02/modal_exploratory.py --what shared_errors_dev"""
import numpy as np

import order as O
import order_limits as L

ROUNDING, SCALES = 1e-12, (0., .25, .5, 1., 1.5, 2., 3., 4., 8.)     # size of an error that is only rounding; how much the earlier error is multiplied
A, B = np.array([1, 1, -1, -1.]), np.array([1, -1, 1, -1.])           # signs of a and b in the four inputs with the same sizes and the same y
FOLLOWS = {"A": A, "B": A * B, "C": B}                                 # with y fixed, the sign of c is that of a·b, or the opposite in the four
DEV = [("joined", p, i) for p in "ABC" for i in range(1000, 1004)] + [("from zero", None, i) for i in range(1000, 1008)]


def fours(rng, n):
    """n groups of four inputs with the same |a|, |b|, |c| and y."""
    a, b, c, y = rng.uniform(0, 1, n), rng.uniform(0, 1, n), rng.uniform(.2, 1, n), rng.choice([-1, 1], n)
    return np.stack([np.outer(a, A), np.outer(b, B), np.outer(c * y, A * B)], 2).reshape(-1, 3)


def energies(e):
    """Mean square of the part of the error that follows each sign. e: errors at `fours`."""
    e = e.reshape(-1, 4)
    return {p: float(((e @ f / 4) ** 2).mean()) for p, f in FOLLOWS.items()}


def reading(e):
    """The share of each order, and the one with more than half. None: cannot say."""
    q = energies(e)
    total = sum(q.values())
    if total <= ROUNDING ** 2:
        return dict(shares=None, answer=None)
    shares = {p: v / total for p, v in q.items()}
    top = max(shares, key=shares.get)
    return dict(shares=shares, answer=top if shares[top] > .5 else None)


def run(job):
    kind, truth, i = job
    x = fours(np.random.default_rng([i, 608]), 50000)
    y = O.target(x)
    if kind == "from zero":
        e = O.forward(L.train(4, 64, i), x)[2] - y
        return dict(kind=kind, truth=truth, i=i, rms=float(np.sqrt((e ** 2).mean())), **reading(e))
    first, second = L.halves(truth, i)
    e = O.forward(L.join(first, second), x)[2] - y
    later = O.forward(second, L.state(truth, x))[2] - y              # the second part, fed with the exact middle step
    earlier = e - later
    e1, e2 = (sum(energies(q).values()) for q in (earlier, later))
    mixed = [dict(scale=t, formula=(e2 + t * t * e1 / 3) / (e2 + t * t * e1), **reading(later + t * earlier)) for t in SCALES]
    return dict(kind=kind, truth=truth, i=i, rms=float(np.sqrt((e ** 2).mean())), **reading(e), earlier=reading(earlier), later=reading(later), energy_earlier=e1, energy_later=e2, mixed=mixed)


def table(rows):
    f = lambda q: "none" if q is None else " ".join(f"{p} {v:.2f}" for p, v in q.items())
    for r in rows:
        print(r["kind"], r["truth"], r["i"], f"rms {r['rms']:.4f} | {f(r['shares'])} -> {r['answer']}")
        if r["truth"]:
            t = r["truth"]
            print(f"    earlier {f(r['earlier']['shares'])} | later {f(r['later']['shares'])} | earlier/later energy {r['energy_earlier'] / r['energy_later']:.2f}")
            print("    share by scale:", " ".join(f"{m['scale']}:{m['shares'][t]:.2f}({m['formula']:.2f})" for m in r["mixed"]))
    known = [r for r in rows if r["truth"]]
    print("right", sum(r["answer"] == r["truth"] for r in known), "wrong", sum(r["answer"] not in (None, r["truth"]) for r in known), "cannot say", sum(r["answer"] is None for r in known), "of", len(known))
