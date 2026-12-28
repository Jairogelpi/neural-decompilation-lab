"""python look.py rows.json limit : the shortest program inside a limit, for every glass network; what was proved and what is seen."""
import json, sys, time
import numpy as np, glass
from multiprocessing import Pool
def name(j, n): k = (j + 1) // 2; return "x" if j == 0 else f"u{n[k]}" + ("" if j % 2 else "°") if k in n else "0"
def text(P):
    n = {j: k + 1 for k, j in enumerate(sorted(glass.used(P)))}; out = []
    for j in sorted(n):
        u = P["units"][j - 1]; p, q = (name(u[s], n) for s in "pq"); w = (1, u["wp"], u["wq"], u["wp"] * u["wq"], u["wp"] ** 2, u["wq"] ** 2)
        T = ("", p, q, p + "²" if p == q else p + "*" + q, p + "²", q + "²")
        def f(k, r=1): d = {t: 0. for t in T}; [d.__setitem__(t, d[t] + r * v * m) for v, m, t in zip(k, w, T)]; return " ".join(f"{v:+.3g}{'*' if t else ''}{t}" for t, v in d.items() if v) or "0"
        out.append(f"u{n[j]}: keep [{f(u['a'], P['rho'])}], go to [{f(u['b'])}]")
    return "; ".join(out) + "; answer " + " ".join(f"{c:+.3g} u{n[i]}" for i, c in enumerate(P["c"], 1) if c) + f" {P['d']:+.3g}"
def one(a):
    r, limit = a; N = r["net"]; t = time.time(); P = glass.simplify(N, limit * r["scale"], 1e-3)
    if P is None: return r["task"], r["seed"], "no", glass.bounds(N, N)[1]
    x = np.random.default_rng(1).uniform(-1, 1, (3000, 60)); x[::3] = np.sign(x[::3]); far = abs(glass.run(N, x) - glass.run(P, x)).max()
    return r["task"], r["seed"], f"units {len(glass.used(N))} -> {len(glass.used(P))}, terms {glass.terms(N)} -> {glass.terms(P)}, proved {glass.bounds(N, P)[1]:.4f}, seen {far:.4f}, test {r['test']:.4f} of {r['scale']:.3f}, {time.time() - t:.0f}s", r.get("text", ""), text(P)
if __name__ == "__main__":
    R = [r for r in json.load(open(sys.argv[1])) if r["kind"] == "glass"]
    with Pool(15) as pool:
        for v in pool.imap(one, [(r, float(l)) for r in R for l in sys.argv[2].split(",")]): print(*v, sep=" | ", flush=True)
