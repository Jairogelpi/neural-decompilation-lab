"""python fine.py dir glasscheck : after the evaluation. The networks with no program at .001: with finer numbers, does Lean accept? And how near to 1 are their gates?"""
import json, sys
import numpy as np, glass, cert
D, C = sys.argv[1:3]
for u in (3, 6):
    bad = {(r["task"], r["seed"]) for r in json.load(open(f"{D}/c{u}.json")) if not r["ok"]}; good = []
    for r in json.load(open(f"{D}/g{u}.json")):
        N = cert.saved(r["net"]); A = max(N["rho"] * min(1, sum(map(abs, N["units"][i - 1]["a"]))) for i in glass.used(N))
        if (r["task"], r["seed"]) not in bad: good.append(A); continue
        out = []
        for grid in (1e-4, 1e-5, 1e-6, 1e-7):
            P = glass.simplify(N, .1 * r["scale"], grid)
            if P is None: out.append(f"{grid:g}: none"); continue
            P = cert.saved(P); E, eps = cert.loose(N, P); ok = cert.ask(C, N, P, E, eps)[0]; out.append(f"{grid:g}: {'LEAN YES' if ok else 'no'} eps {eps:.4f} terms {glass.terms(P)}")
            if ok: break
        print(u, r["task"], r["seed"], f"largest gate {A:.3f} |", " ; ".join(out), flush=True)
    print(u, "accepted ones: largest gate", np.round(np.percentile(good, [0, 50, 100]), 3))
