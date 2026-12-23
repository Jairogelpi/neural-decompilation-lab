"""INV-03, development: does a trained network forget that it was restarted from the state of its program?
Usage: modal run research/INV-02/modal_exploratory.py --what shadow_look

The network starts from s with the state u * s. So at any moment its whole memory can be thrown away and replaced by u * s_t, with s_t given by the PROGRAM.
Both copies then read the same inputs. The states of the restarted copy are states that the network really reaches: none is impossible.
Everything here is measured on samples or found by searching. It proves nothing."""
import time

import numpy as np

import geometry as G
import one_step as O
import prove as R
import trained as T
import verifier as V

jobs = G.jobs
LAGS = (0, 1, 2, 3, 4, 6, 8, 12, 16)


def run(row):
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    top, rule = T.RULE[task][1], T.RULE[task][0]
    rng = np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), 931])
    step = lambda h, x: O.out(net, np.column_stack([h, x]))
    runs, length = 4000, 60
    x = rng.uniform(-top, top, (runs, length))
    x = np.where(rng.random((runs, length)) < rng.choice([0, .3, .9], (runs, 1)), np.sign(x) * top, x)
    s, h = [rng.uniform(-1, 1, runs)], []
    h.append(s[0][:, None] * p["u"])
    for t in range(length):
        h.append(step(h[-1], x[:, t])); s.append(rule(s[-1], x[:, t]))
    size = max(float(np.linalg.norm(q - np.mean(np.concatenate(h), 0), axis=1).max()) for q in h)
    rest, read = np.zeros(len(LAGS)), np.zeros(len(LAGS))
    for t in range(length - max(LAGS)):                               # restarted at time t
        g = s[t][:, None] * p["u"]
        for lag in range(max(LAGS) + 1):
            if lag in LAGS:
                d = h[t + lag] - g
                i = LAGS.index(lag)
                rest[i], read[i] = max(rest[i], np.linalg.norm(d, axis=1).max() / size), max(read[i], abs(d @ p["r"]).max())
            if lag < max(LAGS):
                g = step(g, x[:, t + lag])

    def swap(lag):                                                    # one step, or a restart at its result; seen `lag` steps later. Worst case, by searching
        def f(z):
            a, b = step(z[:, :1] * p["u"], z[:, 1]), rule(z[:, 0], z[:, 1])[:, None] * p["u"]
            for i in range(lag):
                a, b = step(a, z[:, 2 + i]), step(b, z[:, 2 + i])
            return np.linalg.norm(a - b, axis=1) / size
        hi = np.concatenate([[1.], np.full(lag + 1, top)])
        return G.worst(f, -hi, hi, rng)
    return dict(task=task, arm=row["arm"], size=size, lags=LAGS, rest=rest.tolist(), read=read.tolist(), swap=[swap(q) for q in LAGS], seconds=time.perf_counter() - t0)


def table(rows):
    print("steps after the restart:", LAGS)
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} {r['seconds']:.0f} s")
        for name, key in (("whole state, real sequences", "rest"), ("output, real sequences", "read"), ("whole state, one swap, worst found", "swap")):
            print(f"      {name:36s} " + " ".join(f"{q:.4f}" for q in r[key]))
