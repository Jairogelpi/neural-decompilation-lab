"""Why the memory of some networks is far from E(z): is the map too simple, or is the memory not a function of the state of the program? (SHARP.md, section 10)"""
import json

import numpy as np

import hidden as H
import sharp as S
import whole as U
import whole_eval as V

LINEAR = ("damped swing", "twice smoothed")          # laws where two inputs can be chosen to end in a given state


def jobs():
    law = {(r["task"], r["seed"]): r["law"] for r in S.saved("sharp_dev") if r["way"] == "both"}
    return [(r, law.get((r["task"], r["seed"]))) for r in S.nets()]


def sizes(e):
    return [float(v) for v in np.quantile(np.linalg.norm(e, axis=1), [.5, .99, 1])]


def near(a, b, c, k=16):
    """h at the points c, by a plane through the nearest points of (a, b): it asks nothing of the shape of the map."""
    from scipy.spatial import cKDTree
    i = cKDTree(a).query(c, k)[1]
    F = np.concatenate([np.ones((*i.shape, 1)), a[i] - c[:, None]], 2)
    G = np.swapaxes(F, 1, 2)
    return np.linalg.solve(G @ F + 1e-9 * np.eye(F.shape[2]), G @ b[i])[:, 0]


def maps(p, law, rng):
    """Half of the runs to fit, the other half to measure: median, 99% and largest norm of h - map(z)."""
    d, n = law.shape[1] - 1, len(p["u"])
    h, z = U.follow(p, law, H.inputs(4000, 40, rng))
    a, b, c, e = z[:, ::2].reshape(-1, d), h[:, ::2].reshape(-1, n), z[:, 1::2].reshape(-1, d), h[:, 1::2].reshape(-1, n)
    m, s = a.mean(0), a.std(0) + 1e-12
    a, c = (a - m) / s, (c - m) / s
    out = dict(memory=sizes(e - e.mean(0)))
    for g in (2, 4, 8):
        t = U.monomials(d, g)
        r = e - U.table_of(c, t) @ np.linalg.lstsq(U.table_of(a, t), b, rcond=None)[0]
        out[f"degree {g}"] = sizes(r)
        if g == 2:
            steps = np.linalg.norm(r, axis=1).reshape(h.shape[0], -1).max(1)
            out |= dict(by_step=[float(v) for v in steps], often=float((np.linalg.norm(r, axis=1) > .5).mean()))
    some = rng.choice(len(c), 20000, replace=False)
    return out | dict(near=sizes(e[some] - near(a, b, c[some])))


def two_ways(p, law, rng, pairs=40000, last=2):
    """Two different pasts, with the last inputs of the second chosen so that the program ends in the same state. Any map of z is wrong by half of the difference, in one of the two."""
    net, d = H.system(p), law.shape[1] - 1
    step = lambda z, x: H.features(z, x) @ law[:, :-1]

    def go(z, x):
        for t in range(last):
            z = step(z, x[:, t])
        return z
    x1, x2 = H.inputs(pairs, 30, rng), H.inputs(pairs, 30, rng)
    (h1, z1), (h2, z2) = ((h[-1], z[-1]) for h, z in (U.follow(p, law, x) for x in (x1, x2)))
    end = H.inputs(pairs, last, rng)
    goal, free = go(z1, end), go(z2, np.zeros((pairs, last)))
    push = np.array([(go(np.zeros((1, d)), np.eye(last)[[j]]) - go(np.zeros((1, d)), np.zeros((1, last))))[0] for j in range(last)])
    other = np.linalg.solve(push.T, (goal - free).T).T
    ok = (abs(other) <= 1).all(1)
    if ok.sum() < 100:
        return dict(pairs=int(ok.sum()))
    h1, h2 = H.play(net, h1[ok], end[ok])[0], H.play(net, h2[ok], other[ok])[0]
    gap = float(abs(go(z2[ok], other[ok]) - goal[ok]).max())
    after, f = [sizes(h1 - h2)], H.inputs(int(ok.sum()), 20, rng)
    y = np.zeros(len(f))
    for t in range(20):                                        # and then the same inputs for both: is the difference forgotten, and is it seen in the output?
        (h1, a), (h2, b) = H.play(net, h1, f[:, [t]]), H.play(net, h2, f[:, [t]])
        after.append(sizes(h1 - h2)); y = np.maximum(y, abs(a - b)[:, 0])
    return dict(pairs=int(ok.sum()), gap=gap, difference=after[0], after=after, output=[float(v) for v in np.quantile(y, [.5, .99, 1])])


def run(job):
    row, read = job
    p, task = V.net(row), row["task"]
    out = dict(task=task, seed=row["seed"], error=row["error"], program=read is not None)
    for name, law in (("true", V.true_law(task)), ("program", read)):
        if law is not None:
            law = np.array(law)
            out[name] = dict(maps=maps(p, law, V.key(row, 951)), two=two_ways(p, law, V.key(row, 952)) if task in LINEAR else None)
    m, w = out["true"]["maps"], out["true"]["two"]
    print(f"{task:15s} {row['seed']:5d} error {row['error']:.1e} | largest: memory {m['memory'][2]:.2f} degree 2 {m['degree 2'][2]:.2f} 4 {m['degree 4'][2]:.2f} 8 {m['degree 8'][2]:.2f} near {m['near'][2]:.2f} (99% {m['near'][1]:.2f}) | "
          + (f"two ways, {w['pairs']} pairs: 99% {w['difference'][1]:.2f} largest {w['difference'][2]:.2f}, output {w['output'][2]:.3f}" if w and "gap" in w else ""), flush=True)
    return out
