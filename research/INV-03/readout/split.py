import sys, time, numpy as np, numba as nb
from readout import *
from readout import deep, program
import sas
from mech import step
def tune(net, k, num, M, depth=12, budget=6_000_000, factors=(1.15, 1.3, 1.5, 1.8, 2.3, 3.)):
    q = search(net, k, num, M)
    if q is None: return None
    n = raw(net); w = q["w"]; W, X, b, V, o, c, off = w; a, cells = q["a"], q["cells"]; rng = np.random.default_rng(7); u = []; x = []
    for t in range(12):                                                 # largest distances really seen, in random points of all the cells
        pick = rng.integers(0, len(cells), 200_000); u.append(a * (2 * (np.stack(np.unravel_index(cells[pick], q["num"], order="F"), 1) + rng.random((200_000, 4))) - q["num"])); x.append(rng.uniform(-1, 1, 200_000))
    u, x = np.concatenate(u), np.concatenate(x); v = lambda u: np.c_[np.ones(len(u)), u]; read = lambda u: np.c_[np.ones(len(u)), np.einsum("pi,aij,pj->pa", v(u), q["R"], v(u), optimize=True)]
    T = np.stack([x ** i for i in range(4)], 1); u1 = np.maximum(u @ W.T + np.multiply.outer(x, X) + b, 0) @ V.T + o; z = read(u)
    r = abs(read(u1)[:, 1:] - np.einsum("aib,pi,pb->pa", q["N"], T, z, optimize=True)).max(0); e = float(abs(u1 @ c + off - np.einsum("pi,ib,pb->p", T, q["C"], z, optimize=True)).max())
    xs = np.linspace(-1, 1, 401); P = np.stack([xs ** i for i in range(4)], 1); A = abs(np.einsum("pi,aib->pab", P, q["N"]))[:, :, 1:]; ca = abs(P @ q["C"])[:, 1:]
    rho = r.copy()
    for _ in range(5000): rho = np.minimum(r + (A @ rho).max(0), 1e6)
    if rho.max() > 1e5: return dict(q, best=np.inf, seen_eps=np.inf)
    # which axis first: what a cut takes from the units that bend
    om = abs(c @ V) + sum(abs(V[i]) for i in range(2)); g = np.r_[om @ abs(W), om @ abs(X)]; wide = np.r_[a, 1 / M].copy(); turns = []
    for _ in range(depth): i = int(np.argmax(g * wide)); turns.append(i); wide[i] /= 2
    for f in factors:
        rh = r * f
        for _ in range(5000): rh = np.minimum(r * f + (A @ rh).max(0), 1e6)
        if rh.max() > 1e5: break
        rh = np.ceil(rh * D) / D; ep = float(np.ceil((e * f + (ca @ rh).max()) * D) / D); sub = rng.permutation(len(cells))[:400]
        cnt, bad = deep(cells[sub], q["num"], a, *w, M, q["R"], q["N"], q["C"], rh * (1 - 1e-6), ep * (1 - 1e-6), np.array(turns), 200 * M)
        if (bad > 0).any() or cnt.mean() * len(cells) > budget: continue
        cnt, bad = deep(cells, q["num"], a, *w, M, q["R"], q["N"], q["C"], rh * (1 - 1e-6), ep * (1 - 1e-6), np.array(turns), 4000 * M)
        if not bad.any(): return dict(q, coarse=q["eps"], eps=ep, rho=rh, turns=turns, boxes=int(cnt.sum()), counts=cnt, factor=f)
    return dict(q, coarse=q["eps"], eps=np.inf, turns=turns, boxes=0, factor=None)
if __name__ == "__main__":
    nb.set_num_threads(int(sys.argv[2]))
    for r in [r for g in sys.argv[1].split(",") for r in networks(g)][int(sys.argv[4]):int(sys.argv[5])]:
        for num, M in eval(sys.argv[3]):
            for k in eval(sys.argv[6]):
                t0 = time.time(); q = tune(r["net"], k, num, M)
                if q is None: print(r["id"], num, M, k, "no", flush=True); continue
                print(r["id"], num, M, "k", k, "cells", len(q["cells"]), f"coarse {q.get('coarse', np.inf):.3f} -> {q.get('eps'):.3f} factor {q.get('factor')} boxes {q.get('boxes')} {time.time() - t0:.0f}s", flush=True)
