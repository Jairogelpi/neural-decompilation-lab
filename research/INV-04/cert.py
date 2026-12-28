"""Files for the Lean program `glasscheck`, and its answer. cert.py rows.json limit glasscheck out.json : trained networks, their short programs, and 8 programs that are really wrong for each.
cert.py scale glasscheck : how the time grows with the size."""
import copy, json, os, subprocess, sys, tempfile, time
import numpy as np, glass
from multiprocessing import Pool
Q = 2 ** 40
fix = lambda v: round(v * Q) / Q                                          # the network that is saved, and the one that is proved, has 40 bits after the point
def saved(N): return dict(rho=fix(N["rho"]), units=[dict(u, wp=fix(u["wp"]), wq=fix(u["wq"]), a=[fix(v) for v in u["a"]], b=[fix(v) for v in u["b"]]) for u in N["units"]], c=[fix(v) for v in N["c"]], d=fix(N["d"]))
def write(f, N, P, E, eps):
    i = lambda v: str(round(v * Q)); net = lambda M: [t for u in M["units"] for t in (str(u["p"]), str(u["q"]), i(u["wp"]), i(u["wq"]), *map(i, u["a"]), *map(i, u["b"]))] + [i(v) for v in M["c"]] + [i(M["d"])]
    f.write(" ".join([i(N["rho"]), str(len(N["units"])), *net(N), *net(P), *(str(int(e * Q) + 1) for e in E), str(int(eps * Q) + 1)]) + "\n"); f.flush()
def ask(check, N, P, E, eps):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f: write(f, N, P, E, eps)
    t = time.time(); r = subprocess.run([check, f.name], capture_output=True, text=True); os.unlink(f.name); return r.returncode == 0 and "yes" in r.stdout, time.time() - t
def loose(N, P):
    """The bounds, each one a little larger, so that whole numbers can prove them: made again with the larger ones."""
    E, eps = glass.bounds(N, P, 1 + 1e-7, 1e-9); return E, eps * (1 + 1e-7) + 1e-9
def far(N, P, seed=1, runs=3000, long=60):
    g = np.random.default_rng(seed); x = g.uniform(-1, 1, (runs, long)); x[::3] = np.sign(x[::3]); return float(abs(glass.run(N, x) - glass.run(P, x)).max())
def one(a):
    r, limit, check = a; N = saved(r["net"]); P = glass.simplify(N, limit * r["scale"]); out = {k: r[k] for k in ("task", "seed", "test", "scale", "text") if k in r}
    if P is None: return dict(out, ok=False)
    P = saved(P); E, eps = loose(N, P); ok, s = ask(check, N, P, E, eps); g = np.random.default_rng(5); wrong = []
    while len(wrong) < 8:
        W = copy.deepcopy(P); i = g.choice(sorted(glass.used(P))); k = g.choice(["a", "b"]); W["units"][i - 1][k][g.integers(6)] += float(g.choice([-1, 1]) * g.uniform(.05, 1)); W = saved(W); d = far(N, W, 2, 500)
        if d > eps: wrong.append([d, ask(check, N, W, E, eps)[0]])
    return dict(out, ok=ok, eps=eps, seen=far(N, P), seconds=s, wrong=wrong, units=[len(glass.used(N)), len(glass.used(P))], terms=[glass.terms(N), glass.terms(P)], program=P, net=N)
if __name__ == "__main__":
    if sys.argv[1] == "scale":
        g = np.random.default_rng(0)
        for n in (100, 1000, 10000, 100000):
            N = saved(dict(rho=.97, units=[dict(p=int(g.integers(0, 2 * i + 1)), q=int(g.integers(0, 2 * i + 1)), wp=g.uniform(-1, 1), wq=g.uniform(-1, 1), a=(g.normal(size=6) * .08).tolist(), b=(g.normal(size=6) * .15).tolist()) for i in range(n)], c=(g.normal(size=n) / n).tolist(), d=0.))
            P = copy.deepcopy(N); [u.update(a=[round(v, 3) for v in u["a"]], b=[round(v, 3) for v in u["b"]]) for u in P["units"]]; P = saved(P); E, eps = loose(N, P); print(n, "units; bound", round(eps, 4), "seen", round(far(N, P, 1, 20, 20), 5) if n <= 10000 else "-", "yes, seconds" if (v := ask(sys.argv[2], N, P, E, eps))[0] else "NO", round(v[1], 2), flush=True)
    else:
        R = [r for r in json.load(open(sys.argv[1])) if r["kind"] == "glass"]
        with Pool(15) as pool: rows = pool.map(one, [(r, float(sys.argv[2]), sys.argv[3]) for r in R], chunksize=1)
        json.dump(rows, open(sys.argv[4], "w"))
        for r in rows: print(r["task"], r["seed"], "LEAN YES" if r["ok"] else "no", *([f"eps {r['eps']:.4f} seen {r['seen']:.4f} | wrong accepted {sum(w[1] for w in r['wrong'])} of 8 | units {r['units']} terms {r['terms']} | {r['seconds']:.2f}s"] if "eps" in r else []), f"| test {r['test']:.4f} of {r['scale']:.3f}")
