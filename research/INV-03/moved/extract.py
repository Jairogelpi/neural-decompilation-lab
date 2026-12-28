"""Program, address and box of the rest for one ReLU network, WITHOUT its law, written as whole numbers for theory/Theory/Decompile.lean.
Nothing here is trusted: only what the checker of Lean accepts counts."""
import json, sys, time
from math import ceil
import numpy as np
from cert import D, round_net, fit
from box import AF, mat, quad
Q = 256

def relu(f):                                                           # as AF.relu: the slope is a whole number over Q
    w = abs(f.g).sum(-1) + f.r; lo, hi = f.c - w, f.c + w
    p = np.where(lo >= 0, 1., np.where(hi <= 0, 0., np.clip(np.floor(Q * hi / np.maximum(hi - lo, 1e-300)) / Q, 0, 1)))
    M = np.where((lo < 0) & (hi > 0), np.maximum(-p * lo, (1 - p) * hi), 0.)
    return AF(p * f.c + M / 2, p[..., None] * f.g, p * f.r + M / 2)

def one(n, prog, rho, T, G, Zr, N, M):
    """What the box needs after one step, the distance, and the range of the numbers, over all the pieces."""
    W, Xw, b, V, o, c, off, _ = n; Cz, Ca, Ce, ix = prog; k = len(Zr); m = len(T); S = k + 1 + m
    ax = [np.linspace(-r, r, 2 * q + 1)[1::2] for r, q in zip(Zr, N)] + [np.linspace(-1, 1, 2 * M + 1)[1::2]]
    every = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, k + 1); size = max(1, int(3e7 / (S * len(b)))); out = []
    WG = W @ G * rho; GR = G * rho
    for P in np.split(every, range(size, len(every), size)):
        q = len(P)
        def sym(c, i, a): g = np.zeros((q, k + 1)); g[:, i] = a; return AF(np.broadcast_to(c, (q,)).astype(float), g, np.zeros(q))
        one_, zero = sym(1., 0, 0), sym(0., 0, 0); z = [sym(P[:, i], i, Zr[i] / N[i]) for i in range(k)]; x = sym(P[:, k], k, 1 / M)
        e = quad(Ce, ix, [one_, zero] + z); wide = lambda f, A: AF(f.c, np.concatenate([f.g, np.broadcast_to(A, (q,) + A.shape)], -1), f.r)
        u = mat(W, e); u.c = u.c + P[:, k:] * Xw + b; u.g[..., k] += Xw / M
        h1 = mat(V, relu(wide(u, WG))); h1.c = h1.c + o
        v = [one_, x] + z; z1 = quad(Cz, ix, v); a = quad(Ca[None], ix, v)
        back = quad(Ce, ix, [one_, zero] + [AF(z1.c[:, i], z1.g[:, i], z1.r[:, i]) for i in range(k)])
        t = mat(T, h1 + wide(back, np.zeros((m, m))).k(-1.)); y = mat(c[None], h1); y.c = y.c + off
        out.append((t.most().max(0), (y + wide(a, np.zeros((1, m))).k(-1.)).most().max(), z1.most().max(0)))
    return np.max([o[0] for o in out], 0), max(o[1] for o in out), np.max([o[2] for o in out], 0)

def close(n, f, N, M, most=80):
    G = np.linalg.inv(f["T"]); whole = lambda Z: np.ceil(Z * D / np.array(N)) * np.array(N) / D
    Zr = whole(f["Z"] * 1.02); rho = f["rest"] * 1.02 + 1e-4; tight = 0
    for it in range(most):
        need, eps, zmax = one(n, f["prog"], rho, f["T"], G, Zr, N, M)
        if (need * (1 + 1e-9) <= rho).all() and (zmax * (1 + 1e-9) <= Zr).all(): return True, eps, rho, Zr
        rho = np.maximum(rho, need * 1.01 + 1e-6); Zr = whole(np.maximum(Zr, zmax * 1.002))
        if rho.max() > 100 or not np.isfinite(rho).all(): break
    return False, eps, rho, Zr

def export(n, f, N, M, rho, Zr, eps):
    """The same in whole numbers."""
    I = lambda a: np.round(np.array(a, float) * D).astype(int).tolist(); W, X, b, V, o, c, off, h0 = n; Cz, Ca, Ce, ix = f["prog"]; piv = f["piv"]; m = len(o); k = len(piv)
    r = [[round(v * 1000) for v in f["T"][p]] for p in piv]; sub = [[r[i][p] for p in piv] for i in range(k)]
    if k == 1: det, adj = sub[0][0], [[1]]
    else: det, adj = sub[0][0] * sub[1][1] - sub[0][1] * sub[1][0], [[sub[1][1], -sub[0][1]], [-sub[1][0], sub[0][0]]]
    if det < 0: det, adj = -det, [[-a for a in w] for w in adj]
    T = [[int(i == j) for j in range(m)] for i in range(m)]; G = [[det * int(i == j) for j in range(m)] for i in range(m)]
    for a, p in enumerate(piv):
        T[p] = r[a]
        for j in range(m): G[p][j] = -sum(adj[a][i] * r[i][j] for i in range(k)) if j not in piv else adj[a][piv.index(j)]
    terms = lambda C: [[int(round(v * D)), i, j] for v, (i, j) in zip(C, ix) if round(v * D)]
    size = [ceil(float(q) * D ** 3 * (1000 if j in piv else 1)) for j, q in enumerate(rho)]
    return dict(net=dict(D=D, W=I(W), X=I(X), b=I(b), V=I(V), o=I(o), c=I(c), off=int(round(off * D))), prog=dict(next=[terms(C) for C in Cz], out=terms(Ca)),
                cert=dict(E=[terms(C) for C in Ce], T=T, G=G, delta=det, rho=size, grid=[[int(q), int(round(z * D / q))] for q, z in zip(N, Zr)], pieces=M, half=D // M, Q=Q, eps=ceil(eps * D * (1 + 1e-9)) + 1),
                h0=I(h0), z0=I(f["start"]))

def lean(d, name="x"):
    """The same as text of Lean."""
    L = lambda v: "[" + ", ".join(L(a) if isinstance(a, list) else str(a) for a in v) + "]"; t = lambda l: "[" + ", ".join(f"({a}, {i}, {j})" for a, i, j in l) + "]"
    n, p, k = d["net"], d["prog"], d["cert"]
    return (f"def net : Net := ⟨{n['D']}, {L(n['W'])}, {L(n['X'])}, {L(n['b'])}, {L(n['V'])}, {L(n['o'])}, {L(n['c'])}, {n['off']}⟩\n"
            f"def prog : Prog := ⟨[{', '.join(t(l) for l in p['next'])}], {t(p['out'])}⟩\n"
            f"def cert : Cert := ⟨[{', '.join(t(l) for l in k['E'])}], {L(k['T'])}, {L(k['G'])}, {k['delta']}, {L(k['rho'])}, [{', '.join(f'({a}, {b})' for a, b in k['grid'])}], {k['pieces']}, {k['half']}, {k['Q']}, {k['eps']}⟩\n"
            f"def h0 : List ℤ := {L(d['h0'])}\ndef z0 : List ℤ := {L(d['z0'])}\n")

def say(d):
    v = ["", "x"] + ["zw"[i] for i in range(len(d["prog"]["next"]))]; t = lambda l: " + ".join(f"{a / D:g}" + ("" if i == j == 0 else "*" + "*".join(q for q in (v[i], v[j]) if q)) for a, i, j in l).replace("+ -", "- ")
    return "; ".join(f"{v[2 + i]} next = {t(l)}" for i, l in enumerate(d["prog"]["next"])) + f"; answer = {t(d['prog']['out'])}"

def job(r, grids=((1, [64], 64), (2, [16, 16], 16))):
    t0 = time.time(); n = round_net(r["net"]); out = dict(seed=r["seed"], n=r["n"], m=r["m"], law=r["text"], error=r["error"], tries=[])
    for k, N, M in grids:
        try:
            f = fit(n, k); ok, eps, rho, Zr = close(n, f, N, M)
            out.update(flat=f["flat"], eig=f["eig"][:3].round(3).tolist()); out["tries"].append(dict(k=k, far=f["far"], closed=bool(ok), eps=float(eps), rho0=rho[f["piv"]].tolist()))
            if ok and eps < out.get("eps", 1e9): out.update(eps=float(eps), k=k, data=export(n, f, N, M, rho, Zr, eps)); out["program"] = say(out["data"])
        except Exception as e: out["tries"].append(dict(k=k, error=f"{type(e).__name__} {e}"))
    out["seconds"] = round(time.time() - t0); return out

if __name__ == "__main__":
    from multiprocessing import Pool
    J = [r for f in sys.argv[2:] for r in json.load(open(f))]; res = []
    with Pool(12) as p:
        for q in p.imap(job, J):
            res.append(q); print(q["seed"], f"err {q['error']:.3f} flat {q.get('flat', 0):.2f} eps {q.get('eps', float('nan')):.3f} k {q.get('k')} {q['seconds']}s |", " | ".join(f"k={t['k']} far {t.get('far', 9):.3f} {'closed %.3f' % t['eps'] if t.get('closed') else 'OPEN'} {t.get('error', '')}" for t in q["tries"]), "|", q["law"], "||", q.get("program"), flush=True)
            json.dump(res, open(sys.argv[1], "w"))
