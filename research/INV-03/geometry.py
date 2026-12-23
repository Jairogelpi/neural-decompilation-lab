"""INV-03, development: why is a trained network not proved? Reading, return of the region and relation of one step, apart, for several regions of states.
Usage: modal run research/INV-02/modal_exploratory.py --what geometry

After the first step every state is c + z @ V with z >= 0, the values of the hidden units. A box for z is a zonotope for the state.
Everything here is found by searching, so it is a value from below. It proves nothing; it says where a proof cannot work."""
import time

import numpy as np

import one_step as O
import prove as R
import several_steps as Q
import trained as T
import verifier as V


def jobs():
    return [r for r, k in R.dev() if k == "proof"]


def worst(error, lo, hi, rng, many=20000):
    t = rng.uniform(lo, hi, (many, len(lo)))
    t[::2] = np.where(t[::2] > (lo + hi) / 2, hi, lo)
    best = t[np.argsort(error(t))[-40:]]
    box = np.ones((len(best), 1))
    return float(V.climb(error, best, box * lo, box * hi, box * (hi - lo) / 2)[1].max())


def together(p, net, f, state, t, n, k):
    """Difference between network and program after k steps, both started at the same reading of the state."""
    h = state(t[:, :n])
    s = h @ p["r"] + p["d"]
    for i in range(k):
        x = t[:, n + i]
        h, s = O.out(net, np.column_stack([h, x])), V.values(f, np.column_stack([s, x]))
    return abs(h @ p["r"] + p["d"] - s)


def run(row):
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    n, m, top = len(p["u"]), len(p["b"]), T.RULE[task][1]
    rng = np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), 920])
    coef = {"s": .5, "x": .5} if task == "average" else {"sx": 1.}
    f = (R.program(coef), None)
    apart = lambda h, x: abs(O.out(net, np.column_stack([h, x])) @ p["r"] + p["d"] - V.values(f[0], np.column_stack([h @ p["r"] + p["d"], x])))

    def natural(t):                                                   # the state after 9 steps of a real sequence, then one more
        h = t[:, :1] * p["u"]
        for i in range(1, 10):
            h = O.out(net, np.column_stack([h, t[:, i]]))
        return apart(h, t[:, 10])

    side = np.concatenate([[1.], np.full(10, top)])
    out = dict(task=task, arm=row["arm"], rank=int(np.linalg.matrix_rank(p["V"])), natural=worst(natural, -side, side, rng), regions=[])
    H = O.play(net, p["u"], f, R.NAME[task], rng)[0]
    K = np.linalg.pinv(p["V"])
    out["alone"] = int(sum(abs(p["V"] @ K[:, i] - np.eye(m)[i]).max() < 1e-6 for i in range(m)))
    for name, M in Q.frames(H, p["r"], net, R.NAME[task], rng):
        S = H @ M
        mid, r, back = (S.max(0) + S.min(0)) / 2, np.maximum(np.ptp(S, 0) / 2, 1e-3) * 1.25, np.linalg.inv(M)
        hi = np.concatenate([np.ones(n), [top]])
        returns = []
        for k in Q.STEPS:
            W = np.zeros((n + k,) * 2); W[:n, :n] = r[:, None] * back; W[n:, n:] = np.eye(k)
            seen = O.after(O.before(W, np.concatenate([mid @ back, np.zeros(k)]), Q.unroll(net, n, 1, k)), M / r, -mid / r)
            far = np.concatenate([np.ones(n), np.full(k, top)])
            returns.append(float(Q.reach(seen, -far, far, rng).max()))
        joint = [worst(lambda t: together(p, net, f[0], lambda q: (mid + q * r) @ back, t, n, k), -np.concatenate([np.ones(n), np.full(k, top)]), np.concatenate([np.ones(n), np.full(k, top)]), rng) for k in Q.STEPS]
        out["regions"].append(dict(name=name, joint=joint, relation=worst(lambda t: apart((mid + t[:, :n] * r) @ back, t[:, n]), -hi, hi, rng), returns=returns))
    # one coordinate for each hidden unit
    A, wx, b = p["V"] @ p["W"][:n], p["W"][n], p["c"] @ p["W"][:n] + p["b"]
    z = np.maximum(np.column_stack([H, rng.uniform(-top, top, len(H))]) @ p["W"] + p["b"], 0)
    cell = [(np.vstack([A, wx]), b), (np.eye(m), np.zeros(m))]
    u = np.maximum(z.max(0), 1e-3) * 1.25
    returns = []
    for k in Q.STEPS:
        far = np.full(k, top)
        returns.append(float((Q.reach(Q.unroll(cell, m, 1, k), np.concatenate([np.zeros(m), -far]), np.concatenate([u, far]), rng) / u).max()))
    apart_z = lambda t: apart(p["c"] + t[:, :m] @ p["V"], t[:, m])
    joint = [worst(lambda t: together(p, net, f[0], lambda q: p["c"] + q @ p["V"], t, m, k), np.concatenate([np.zeros(m), np.full(k, -top)]), np.concatenate([u, np.full(k, top)]), rng) for k in Q.STEPS]
    out["regions"].append(dict(name="hidden units", joint=joint, relation=worst(apart_z, np.concatenate([np.zeros(m), [-top]]), np.concatenate([u, [top]]), rng), returns=returns))
    # the smallest box of hidden units that one step does not leave: exact, by repeating the bounds
    l1, u1 = np.zeros(m), np.maximum(abs(p["u"] @ p["W"][:n]) + abs(wx) * top + p["b"], 0)
    for i in range(2000):
        new = np.maximum(u1, np.maximum(u1 @ np.maximum(A, 0) + abs(wx) * top + b, 0))
        if new.max() > 1e6 or np.allclose(new, u1, rtol=1e-12):
            break
        u1 = new
    out["fixed"] = None if new.max() > 1e6 else dict(size=float((new / np.maximum(z.max(0), 1e-3)).max()))
    return out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} rank of V {r['rank']:2d} | alone {r['alone']:2d} | one step on real sequences {r['natural']:.3f} | box that never grows {r['fixed']} | {r['seconds']:.0f} s")
        for q in r["regions"]:
            print(f"      {q['name']:12s} one step {q['relation']:7.3f} | size after 1, 2, 4, 8 steps " + " ".join(f"{x:.2f}" for x in q["returns"]) + " | difference after 1, 2, 4, 8 steps at once " + " ".join(f"{x:.3f}" for x in q["joint"]))
