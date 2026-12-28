"""From a network and its closed sets (one for each class of recent inputs) to the data of BallCheck.lean. Floats: a search; only the check in whole numbers counts.
python ball.py nets.json index sets.pkl p out_prefix [procs]"""
import json, math, os, pickle, sys, time
from fractions import Fraction as Fr
import numpy as np, sas
from window import raw, worst
from mech import visited, streams
B0 = 2.0 ** -14                                     # what rounding may lose, in each number of memory
root2 = lambda X: np.sqrt((X ** 2).sum(-1))
def nodes(net, S, depth):
    """All classes: first those from the real start (0 .. depth inputs), then those of the graph. Memory in its own axes."""
    n = raw(net); P = np.array(S["P"]); q = len(P); M = P[0]; d = 1 / P; N = len(n[4]); K = len(S["C"]); Ti = S["Ti"]; rng = np.random.default_rng(1)
    C = S["m"] + S["C"] @ Ti.T; g = S["g"] @ Ti.T; L = Ti @ np.linalg.cholesky(S["R"]); I = np.stack(np.unravel_index(np.arange(K), P), 1)
    lev = [int(np.prod(P[:t])) for t in range(depth + 1)]; first = np.cumsum([0] + lev); G0 = first[-1]; Cs, gs, As, tos = [], [], [], []
    for t in range(depth + 1):                      # t inputs since the start: the newest first
        k = lev[t]; J = np.stack(np.unravel_index(np.arange(k), P[:t]), 1) if t else np.zeros((1, 0), int); mid = (2 * J + 1) * d[:t] - 1; a = rng.uniform(-1, 1, (64, t)); a[::3] = np.sign(a[::3]); h = np.repeat(np.repeat(n[7][None, None], k, 0), 64, 1)
        for s in range(t - 1, -1, -1): h = np.maximum(h @ n[0].T + (mid[:, None, s] + a[:, s] * d[s])[..., None] * n[1] + n[2], 0) @ n[3].T + n[4]
        B = np.einsum("ij,vjn->vin", np.linalg.pinv(np.c_[np.ones(64), a]), h) if t else h[:, :1]; Cs.append(B[:, 0]); G = np.zeros((k, q, N)); G[:, :t] = B[:, 1:]; gs.append(G)
        older = J[:, :min(t, q - 1)]; r = P[:-1] // P[1:]; A = np.zeros((k, q - 1, 2)); A[:, :older.shape[1], 0] = 1 / r[:older.shape[1]]; A[:, :older.shape[1], 1] = (2 * (older % r[:older.shape[1]]) + 1 - r[:older.shape[1]]) / r[:older.shape[1]]; As.append(A)      # a' = slope a + offset
        if t < depth: tos.append(first[t + 1] + np.stack([np.ravel_multi_index((np.full(k, x), *(J[:, s] // r[s] for s in range(t))), P[:t + 1]) for x in range(M)], 1))
        else:                                       # into the graph: the inputs that did not happen are free, so take the best
            miss = q - 1 - t; best = np.full(k, np.inf); to = np.zeros((k, M), int); A = As[-1]; Li = np.linalg.inv(L)
            for alt in np.ndindex(*P[t + 1:]):
                w = np.stack([np.ravel_multi_index((np.full(k, x), *(J[:, s] // r[s] for s in range(t)), *(np.full(k, e) for e in alt)), P) for x in range(M)], 1)
                xm = (2 * np.arange(M) + 1) / M - 1; h1 = np.maximum((Cs[-1] @ n[0].T)[:, None] + xm[:, None] * n[1] + n[2], 0) @ n[3].T + n[4]; dl = h1 - C[w] - np.einsum("ks,kxsn->kxn", A[:, :t, 1], g[w][:, :, 1:t + 1]); z = np.einsum("kxnm,kxm->kxn", Li[w], dl)
                E = np.einsum("kxnm,kxsm->kxsn", Li[w], g[w][:, :, t + 1:]); a = np.zeros((k, miss))
                for _ in range(60): res = z - np.einsum("ks,kxsn->kxn", a, E); a = np.clip(a + np.einsum("kxsn,kxn->ks", E, res) / (np.einsum("kxsn,kxsn->ks", E, E).sum(1, keepdims=True) + 1e-12), -1, 1)
                v = root2(z - np.einsum("ks,kxsn->kxn", a, E)).max(1); b = v < best; best[b] = v[b]; to[b] = w[b]; A[b, t:, 0] = 0; A[b, t:, 1] = a[b]
            tos.append(G0 + to); print("from the start, after", t, "inputs: the middle is at", round(float(best.max()), 3), "of the ellipse", flush=True)
    r = P[:-1] // P[1:]; J = np.stack([np.ravel_multi_index((np.full(K, x), *(I[:, s] // r[s] for s in range(q - 1))), P) for x in range(M)], 1); A = np.stack([np.repeat(1 / r[None], K, 0), (2 * (I[:, :-1] % r) + 1 - r) / r], 2); tos.append(G0 + J); As.append(A); Cs.append(C); gs.append(g)
    return dict(C=np.concatenate(Cs), g=np.concatenate(gs), L=np.concatenate([np.zeros((G0, N, N)), L]), A=np.concatenate(As), to=np.concatenate(tos), first=first, M=int(M), q=q, depth=depth, T=S['T'])
def images(n, G, j, r0=B0):
    """One step from the classes j with each piece of the input: symbols minus the lines of the class where it goes."""
    W, X, b, V, o = n[:5]; M, q = G["M"], G["q"]; C, g, L, A, t = (G[k][j] for k in ("C", "g", "L", "A", "to")); xm = (2 * np.arange(M) + 1) / M - 1; Z = g @ W.T; E = np.swapaxes(L, 1, 2) @ W.T
    u = (C @ W.T)[:, None] + xm[:, None] * X + b; w = (abs(Z).sum(1) + root2(np.swapaxes(E, 1, 2)) + r0 * abs(W).sum(1))[:, None] + abs(X) / M; l, h = u - w, u + w; s = np.where(l >= 0, 1., np.where(h <= 0, 0., h / np.maximum(h - l, 1e-300))); e = np.where((l < 0) & (h > 0), -s * l / 2, 0.) + s * r0 * abs(W).sum(1)
    c1 = (u * s + e) @ V.T + o; Vs = V[None, None] * s[:, :, None]; g1 = G["g"][t]; line = np.einsum("vxnu,vsu->vxsn", Vs, Z, optimize=True); line[:, :, :-1] -= g1[:, :, 1:] * A[:, None, :, :1]; gx = (Vs @ (X / M)) - g1[:, :, 0]
    off = c1 - G["C"][t] - np.einsum("vs,vxsn->vxn", A[:, :, 1], g1[:, :, 1:]); seg = np.concatenate([off[:, :, None], gx[:, :, None], line, e[..., None] * V.T], 2); return seg, np.einsum("vxnu,vsu->vxsn", Vs, E, optimize=True)
def reach(n, G, j, Li):
    """Largest eigenvalue of the ellipse round the image, in the measure of the class where it goes: under 1 is inside."""
    seg, E = images(n, G, j); T = np.swapaxes(Li[G["to"][j]], -1, -2); y = seg @ T; F = E @ T; a = root2(seg @ G['T'].T); b = np.sqrt(((E @ G['T'].T) ** 2).sum((-1, -2))); tot = a.sum(-1) + b; ys = y / np.sqrt(np.maximum(a, 1e-12))[..., None]
    return np.linalg.eigvalsh(tot[..., None, None] * (np.swapaxes(ys, -1, -2) @ ys + np.swapaxes(F, -1, -2) @ F / np.maximum(b, 1e-12)[..., None, None]))[..., -1], tot
def start_sets(n, G, chunk=64):
    """The ellipses of the first classes, one level after the other."""
    N = len(n[4]); f = G["first"]
    for t in range(G["depth"]):
        Y = np.zeros((f[t + 2] - f[t + 1], N, N)); cnt = np.zeros(len(Y)); allv = [[] for _ in Y]
        for i in range(f[t], f[t + 1], chunk):
            j = np.arange(i, min(i + chunk, f[t + 1])); seg, E = images(n, G, j); a = root2(seg @ G['T'].T); b = np.sqrt(((E @ G['T'].T) ** 2).sum((-1, -2))); tot = a.sum(-1) + b; ys = seg / np.sqrt(np.maximum(a, 1e-12))[..., None]; S = tot[..., None, None] * (np.swapaxes(ys, -1, -2) @ ys + np.swapaxes(E, -1, -2) @ E / np.maximum(b, 1e-12)[..., None, None])
            for v, w in zip(S.reshape(-1, N, N), G["to"][j].ravel()): allv[w - f[t + 1]].append(v)
        for w, l in enumerate(allv): m = sum(l) / len(l) + 1e-6 * np.eye(N); Li = np.linalg.inv(np.linalg.cholesky(m)); m = m * max(np.linalg.eigvalsh(Li @ v @ Li.T)[-1] for v in l) * 1.05 + 1e-5 * np.eye(N); G["L"][f[t + 1] + w] = np.linalg.cholesky(m)
size = lambda B, L: abs(B).sum(1) + np.sqrt((L ** 2).sum(1))
def program(a):
    """Worst one-step error of the program over the classes j."""
    n, G, j, q, F, fm, mon = a; c, off = n[5], n[6]; M = G["M"]; rd = q["read"][1:]; N, O = q["powers"]; p = len(rd); far = np.zeros(p + 1); xs = (2 * np.arange(M) + 1) / M - 1; W, X, b, V, o = n[:5]; table = 0.
    def read(c, B, E):
        u, U, Y0 = (c - fm) @ F.T, B @ F.T, E @ F.T; T = size(U, Y0); z = np.zeros((len(c), p)); Z = np.zeros((len(c), B.shape[1], p)); Y = np.zeros((len(c), E.shape[1], p)); lost = np.zeros((len(c), p))
        for w, mo in zip(rd.T, mon):
            if len(mo) == 0: z += w
            elif len(mo) == 1: i, = mo; z += u[:, i, None] * w; Z += U[:, :, i, None] * w; Y += Y0[:, :, i, None] * w
            else: i, k = mo; z += (u[:, i] * u[:, k])[:, None] * w; s, t = u[:, i, None], u[:, k, None]; Z += (U[:, :, i] * t + U[:, :, k] * s)[:, :, None] * w; Y += (Y0[:, :, i] * t + Y0[:, :, k] * s)[:, :, None] * w; lost += (T[:, i] * T[:, k])[:, None] * abs(w)
        return z, Z, Y, lost
    for i in range(0, len(j), 128):
        k = j[i:i + 128]; c0 = G["C"][k]; B = np.concatenate([G["g"][k], np.repeat(B0 * np.eye(len(o))[None], len(k), 0)], 1); E = np.swapaxes(G["L"][k], 1, 2); z, Z, Y, l0 = read(c0, B, E); s = B.shape[1]; T = size(Z, Y); zz = np.c_[np.ones(len(z)), z]
        for v in xs:
            u = c0 @ W.T + v * X + b; U = np.concatenate([B @ W.T, np.broadcast_to(X / M, (len(k), 1, len(X)))], 1); Q = E @ W.T; w = size(U, Q); l, h = u - w, u + w; sl = np.where(l >= 0, 1., np.where(h <= 0, 0., h / np.maximum(h - l, 1e-300))); e = np.where((l < 0) & (h > 0), -sl * l / 2, 0.); hot = np.flatnonzero(e.max(0) > 0)
            c1 = (u * sl + e) @ V.T + o; B1 = np.concatenate([(U * sl[:, None]) @ V.T, e[:, hot, None] * V.T[hot][None]], 1); E1 = (Q * sl[:, None]) @ V.T; pw = v ** np.arange(4); dw = np.array([0, 1, 2 * v, 3 * v * v]) / M; bend = np.array([0, 0, 1, 3]) / M ** 2
            z1, Z1, Y1, l1 = read(c1, B1, E1); A, D, K = (np.concatenate([np.einsum("a,jab->jb", f, N_), (f @ O_)[None]]) for f, N_, O_ in ((pw, N, O), (dw, N, O), (bend, abs(N), abs(O))))
            z1 = np.c_[z1, c1 @ c + off]; Z1 = np.concatenate([Z1, (B1 @ c)[..., None]], 2); Y1 = np.concatenate([Y1, (E1 @ c)[..., None]], 2); l1 = np.c_[l1, np.zeros(len(z))]; Z1[:, :s] -= Z @ A[:, 1:].T; Z1[:, s] -= zz @ D.T; Y1 = Y1 - Y @ A[:, 1:].T
            far = np.maximum(far, (abs(z1 - zz @ A.T) + size(Z1, Y1) + l1 + l0 @ abs(A[:, 1:]).T + T @ abs(D[:, 1:]).T + np.c_[np.ones(len(z)), abs(z) + T + l0] @ K.T).max(0)); table = max(table, size((B1 @ c)[..., None], (E1 @ c)[..., None]).max())
    return far, table
def carried(q, far):
    N, O = q["powers"]; grid = np.linspace(-1, 1, 201)[:, None] ** np.arange(4); Aa = abs(np.einsum("ga,jab->gjb", grid, N))[:, :, 1:]; ca = abs(grid @ O)[:, 1:]; rho = far[:-1].copy()
    for _ in range(3000): rho = np.minimum(far[:-1] + (Aa @ rho).max(0), 1e9)
    return rho, far[-1] + (ca @ rho).max()
def go(a): os.environ["OPENBLAS_NUM_THREADS"] = "1"; n, G, j, Li = a; v = [reach(n, G, j[i:i + 32], Li) for i in range(0, len(j), 32)]; return max(x[0].max() for x in v), max(x[1].max() for x in v)
if __name__ == "__main__":
    from multiprocessing import Pool
    r = json.load(open(sys.argv[1]))[int(sys.argv[2])]; S = pickle.load(open(sys.argv[3], "rb")); ps = eval(sys.argv[4]); out = sys.argv[5]; procs = int(sys.argv[6]); depth = int(sys.argv[7]); n = raw(r["net"]); t0 = time.time(); say = lambda *a: print(*a, f"{time.time() - t0:.0f}s", flush=True)
    G = nodes(r["net"], S, depth); start_sets(n, G); L = G["L"]; say(r["seed"], "classes", len(L), r["text"]); f = G["first"][0:1]
    r20 = lambda v, q=2 ** 20: np.round(np.asarray(v, float) * q) / q
    G["C"][1:], G["g"], G["L"] = r20(G["C"][1:]), r20(G["g"]), r20(np.where(L.any((1, 2))[:, None, None], L, 2.0 ** -12 * np.eye(L.shape[1]))); G["A"] = r20(G["A"]); G["L"][0] = 0; Lx = G["L"].copy(); Lx[0] = np.eye(L.shape[1]); Li = np.linalg.inv(Lx); K = len(L); split = [np.arange(i, K, procs * 4) for i in range(procs * 4)]
    with Pool(procs) as pool:
        v = pool.map(go, [(n, G, j, Li) for j in split], chunksize=1); print('first classes', max(go((n, G, np.arange(a, b), Li))[0] for a, b in zip(G['first'], G['first'][1:]))); say("CLOSED" if max(x[0] for x in v) <= .999 else "not closed", "largest", max(x[0] for x in v), "sum of sizes", max(x[1] for x in v))
        fit = sas.fit(n, 2, 3); red = sas.reduce(fit)[1]; best = None; x = streams(np.random.default_rng(99), 2000, 100); y = visited(n, x)[:, 1:] @ n[5] + n[6]; flat = (y.max() - y.min()) / 2
        for p in ps:
            q = worst(n, fit, red[p]); v = pool.map(program, [(n, G, j, q, fit["R"], fit["m"], fit["M"]) for j in split], chunksize=1); far = np.max([a[0] for a in v], 0); rho, eps = carried(q, far); say("program of", p, "eps", round(eps, 4), "one step", far.round(4).tolist(), "table", round(max(a[1] for a in v), 4), "seen", round(float(abs(sas.alone(q, x) - y).max()), 4), "flat", round(float(flat), 3))
            if best is None or eps < best["eps"]: best = dict(q=q, rho=rho, eps=eps, far=far, F=fit["R"], fm=fit["m"], mon=fit["M"], net=r["net"], G=G, Li=Li, seed=r["seed"], text=r["text"], flat=flat)
    pickle.dump(best, open(out + ".pkl", "wb")); say("saved")
