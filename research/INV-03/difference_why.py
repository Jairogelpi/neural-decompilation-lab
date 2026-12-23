"""INV-03, development: why does bounding the difference not help? The part of the program is fixed at single points; only the rest is a box.
Usage: modal run research/INV-02/modal_exploratory.py --what difference_why

If the bound is above 1 at single points, halving the inputs of the program can never prove it. It is measured with the box used, and with smaller ones."""
import time

import numpy as np

import difference as D
import geometry as G
import prove as R
import shadow as S
import trained as T

SCALES, STEPS = (1., .3, .1, .03, .01), (3, 4, 6)


def jobs():
    return [(r, k) for r in G.jobs() for k in STEPS]


def run(job):
    row, k = job
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    rng = np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), k, 950])
    prog, top = S.Program(R.find(p, task, rng)[0]), T.RULE[task][1]
    out = {}

    def look(p, prog, kind, parts, a, M, first, size, cycle, wide, top, t0):
        best = cycle(size)[-1][-1]
        out.update(comes_back=float(best[:-1].max()), rows=[])
        d = len(size)
        # the smallest rest that this anchor allows: how far the network goes from it with no rest at all
        z = rng.uniform(-1, 1, (4000, k + 2)) * np.concatenate([[wide], np.full(k + 1, top)])
        z[::2] = np.sign(z[::2]) * np.concatenate([[wide], np.full(k + 1, top)])
        q = D.Question(p, prog, kind, a, k, M, size, M, size)
        flat = np.hstack([z, np.zeros((len(z), d))])
        out["without_rest"] = float(np.max([q.bound(flat[i:i + 250], flat[i:i + 250])[0][:, :-1].max() for i in range(0, len(flat), 250)]))
        for f in SCALES:
            q = D.Question(p, prog, kind, a, k, M, size * f, M, size * f)
            box = np.hstack([np.zeros((250, k + 2)), np.ones((250, d))])
            effect = []
            for i in range(0, 1000, 250):
                mid = flat[i:i + 250]
                whole, alone = q.bound(mid - box, mid + box)[0], q.bound(mid, mid)[0]
                effect.append((whole - alone)[:, :-1].max(1))        # what the rest adds
            effect = np.concatenate(effect)
            out["rows"].append(dict(scale=f, median=float(np.median(effect)), largest=float(effect.max())))
        return out
    S.certify(p, net, prog.coef, "line", (k,), top, rng, look)
    return dict(task=task, arm=row["arm"], k=k) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    print("bound of the new rest due to the old one, in units of its box (it has to be below 1). Boxes multiplied by", SCALES)
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} k={r['k']} | seems to come back to {r['comes_back']:.2f} | with no rest {r['without_rest']:.2f} | median, largest: " + "  ".join(f"{q['median']:.2f}, {q['largest']:.2f}" for q in r["rows"]))
