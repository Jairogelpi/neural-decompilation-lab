"""python readout_run.py networks.json out_folder threads part parts: the evaluation of READOUT.md, with nothing to choose."""
import json, os, pickle, sys, time
import numpy as np, numba as nb
from readout import search, raw, alone, look, D
from mech import visited, streams
FIRST, SECOND = ((48, 32, 24, 12), 32), ((80, 48, 32, 16), 64)

def tests(q, runs=20000, long=100, seed=2027):
    """New streams with changes of the memory: `put` (any memory of the cells, the program reads it) and `hide` (another one that the program does not tell, and it is told nothing)."""
    rng = np.random.default_rng(seed); W, X, b, V, o, c, off = q["w"]; one = lambda u: np.c_[np.ones(len(u)), u]; read = lambda u: np.einsum("pi,aij,pj->pa", one(u), q["R"], one(u), optimize=True)
    def some(k): return q["a"] * (2 * (np.stack(np.unravel_index(q["cells"][rng.integers(0, len(q["cells"]), k)], q["num"], order="F"), 1) + rng.random((k, 4))) - q["num"])
    x = streams(rng, runs, long); h = np.repeat(q["u0"][None], runs, 0); z = np.repeat(q["z0"][None], runs, 0); far = 0.; hidden = puts = 0
    for t in range(long):
        i = np.flatnonzero(rng.random(runs) < .05); h[i] = some(len(i)); z[i] = read(h[i]); puts += len(i)
        i = np.flatnonzero(rng.random(runs) < .2); new = some(len(i)); ok = (abs(read(new) - z[i]) <= q["rho"]).all(1); h[i[ok]] = new[ok]; hidden += int(ok.sum())
        h = np.maximum(h @ W.T + np.multiply.outer(x[:, t], X) + b, 0) @ V.T + o; T = np.stack([x[:, t] ** i for i in range(4)], 1); far = max(far, float(abs(h @ c + off - np.einsum("pi,ib,pb->p", T, q["C"], one(z), optimize=True)).max())); z = np.einsum("aib,pi,pb->pa", q["N"], T, one(z), optimize=True)
    return far, puts, hidden

def wrong(q, many=8, seed=5):
    """Programs with one number moved, that are really further than the bound in some memory of the cells: the check has to say no."""
    rng = np.random.default_rng(seed); out = []
    for t in range(many):
        N, C = q["N"].copy(), q["C"].copy(); T = N if t % 2 else C; at = tuple(rng.choice(np.argwhere(T != 0))); T[at] += rng.choice([-1, 1]) * 3 * (max(q["rho"][at[0]], q["eps"]) if t % 2 else q["eps"]); out.append((N, C))
    return out

if __name__ == "__main__":
    nets, out, th, part, parts = json.load(open(sys.argv[1])), sys.argv[2], *map(int, sys.argv[3:6]); nb.set_num_threads(th)
    for r in [r for r in nets if r["kind"] == "relu"][part::parts]:
        t0 = time.time(); tried = []
        for k in (1, 2, 3): tried.append((k, search(r["net"], k, *FIRST)))
        good = [(q["eps"], k) for k, q in tried if q]
        if good: k = min(good)[1]; tried.append((k, search(r["net"], k, *SECOND)))
        name = "_".join(map(str, r["seed"][1:2])); x = streams(np.random.default_rng(99), 4000, 100); n = raw(r["net"]); y = visited(n, x)[:, 1:] @ n[5] + n[6]; flat = float((y.max() - y.min()) / 2)
        res = dict(id=name, text=r["text"], error=r["error"], flat=flat, tried=[(k, q and q["eps"], q and len(q["cells"])) for k, q in tried])
        if good:
            q = min((q for _, q in tried if q), key=lambda q: q["eps"]); far, puts, hidden = tests(q); bad = 0
            for N, C in wrong(q): e = look(q["cells"], q["num"], q["a"], *q["w"], q["M"], q["R"], N, C, q["rho"], True)[2].max((0, 1)); bad += bool((e[:-1] <= q["rho"]).all() and e[-1] <= q["eps"])
            res.update(eps=q["eps"], k=q["k"], cells=len(q["cells"]), num=q["num"].tolist(), M=q["M"], seen=float(abs(alone(q, x) - y).max()), changes=far, puts=puts, hidden=hidden, wrong_accepted=bad, small=q["eps"] <= .15 and q["eps"] <= flat / 3); pickle.dump(q, open(f"{out}/{name}.pkl", "wb"))
        json.dump(dict(res, seconds=time.time() - t0), open(f"{out}/{name}.json", "w")); print(json.dumps(res), flush=True)
