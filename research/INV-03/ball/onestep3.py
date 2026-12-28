"""Exploratory, floats. ALL classes and ALL inputs, ONE step. Set of class v = c_v + line in the last q inputs + ellipse R_v (its own for each class).
Closed if from every class and every piece of the next input the image is inside the set of the class where it goes. The real start is not looked at here."""
import json, sys, time
import numpy as np
from mech import visited, streams, balanced
import os
FL = float(os.environ.get('FL', .1))
from tube import raw
sym = lambda A: (A + np.swapaxes(A, -1, -2)) / 2
def big(X, exact):
    if exact: return np.linalg.eigvalsh(sym(X))[..., -1]
    v = np.ones(X.shape[:-1]) + .1 * np.arange(X.shape[-1])
    for _ in range(6): v = np.einsum("...ij,...j->...i", X, v); s = np.sqrt((v ** 2).sum(-1, keepdims=True)) + 1e-300; v = v / s
    return s[..., 0] * 1.02
def check(tag, r, R, C, g, P, T, Ti, m, co, ep):
    n = raw(r["net"]); q = len(P); x = streams(np.random.default_rng(77), 5000, 60); H = visited(n, x); y = H[:, 1:] @ n[5]; worst = far = 0.; first = []
    for t in range(q, 20):
        z = x[:, t - q:t][:, ::-1]; i = np.minimum(((z + 1) / 2 * P).astype(int), P - 1); v = np.ravel_multi_index(tuple(i.T), P); a = (z - (2 * i + 1) / P + 1) * P; u = (H[:, t] - m) @ T.T - C[v] - np.einsum('pj,pjn->pn', a, g[v]); first.append(round(float(np.sqrt(np.einsum('pi,pi->p', u, np.linalg.solve(R[v], u[..., None])[..., 0]).max())), 2))
    for t in range(20, 60):
        z = x[:, t - q:t][:, ::-1]; i = np.minimum(((z + 1) / 2 * P).astype(int), P - 1); v = np.ravel_multi_index(tuple(i.T), P); a = (z - (2 * i + 1) / P + 1) * P; u = (H[:, t] - m) @ T.T - C[v] - np.einsum("pj,pjn->pn", a, g[v]); worst = max(worst, np.einsum("pi,pi->p", u, np.linalg.solve(R[v], u[..., None])[..., 0]).max()); far = max(far, abs(u @ co).max())
    h0 = T @ (n[7] - m); best = 1e9                                      # is the real start in the set of some class? then every stream is covered
    for v in np.argsort(((C - h0) ** 2).sum(1))[:200]:
        Li = np.linalg.inv(np.linalg.cholesky(R[v])); A = (Li @ g[v].T); a = np.zeros(q); L = np.linalg.norm(A, 2) ** 2; z = Li @ (h0 - C[v])
        for _ in range(300): a = np.clip(a + A.T @ (z - A @ a) / L, -1, 1)
        best = min(best, np.linalg.norm(z - A @ a))
    print(tag, f"START {'inside' if best <= 1 else 'OUTSIDE'} {best:.2f};", f"CLOSED for all classes and inputs. TABLE eps {ep.max():.3f}, seen {far:.3f}, flat {(y.max() - y.min()) / 2:.3f}; 200,000 real memories: furthest {np.sqrt(worst):.2f} of its ellipse; from the real start, after q, q+1.. steps: {first[:5]}", r["text"][:60], flush=True)
def main(net, P, rounds, tag, r_):
    t0 = time.time(); n = raw(net); W, X, b, V, o, co = n[:6]; W0 = W; N = len(o); q = len(P); P = np.array(P); K = int(np.prod(P)); M = P[0]      # newest first
    x = streams(np.random.default_rng(3), 1500, 40); H = visited(n, x)[:, 10:].reshape(-1, N); m = H.mean(0); w, Q = np.linalg.eigh(np.cov(H.T)); w = np.maximum(w, 1e-3 * w.max()); hh, xx = visited(n, x)[:, 10:31].reshape(-1, N), np.stack([x[:, 10 + i:31 + i].reshape(-1) for i in range(8)], 1); w, T = balanced(n, hh[::5], xx[::5]); T = T * np.maximum(np.maximum(w, 0) / w.max(), FL ** 4)[:, None] ** .25; Ti = np.linalg.inv(T)
    W, V, o, h0, co = W @ Ti, T @ V, T @ (o - m), T @ (n[7] - m), Ti.T @ co; b = b + n[0] @ m                                             # memory in the axes T, mean 0
    I = np.stack(np.unravel_index(np.arange(K), P), 1); d = 1 / P; mid = (2 * I + 1) * d - 1
    a = np.random.default_rng(1).uniform(-1, 1, (48, q)); a[::3] = np.sign(a[::3]); pin = np.linalg.pinv(np.c_[np.ones(48), a]); C = np.empty((K, N)); g = np.empty((K, q, N))
    for i in range(0, K, 1024):
        xs = mid[i:i + 1024, None] + a * d; h = np.zeros((*xs.shape[:2], N))
        for t in range(q - 1, -1, -1): h = np.maximum(h @ W.T + xs[..., t, None] * X + b, 0) @ V.T + o
        B = np.einsum("ij,vjn->vin", pin, h); C[i:i + 1024], g[i:i + 1024] = B[:, 0], B[:, 1:]
    J = np.concatenate([np.repeat(np.arange(M)[None], K, 0)[:, :, None], np.repeat((I[:, :-1] * P[1:] // P[:-1])[:, None], M, 1)], 2); to = np.ravel_multi_index(tuple(np.moveaxis(J, -1, 0)), P)      # K, M: class where it goes
    order = np.argsort(to.ravel(), kind="stable"); per = K * M // K; assert (np.bincount(to.ravel()) == per).all(); xm = (2 * np.arange(M) + 1) / M - 1; floor = 2e-3 * np.eye(N); R = np.repeat(floor[None], K, 0)
    print(tag, "memory", N, "classes", K, "looks", K * M, f"{time.time() - t0:.0f}s", flush=True); ans = None
    for it in range(rounds):
        out = np.empty((K * M, N, N), np.float32 if K > 5000 else float); size = np.empty((K, M)); last = 0
        for i in range(0, K, 256):
            j = slice(i, i + 256); Z = g[j] @ W.T; el = np.sqrt(np.maximum(np.einsum("ui,vij,uj->vu", W, R[j], W, optimize=True), 0)); u = (C[j] @ W.T)[:, None] + xm[:, None] * X + b; r = (abs(Z).sum(1) + el)[:, None] + abs(X) / M; l, hi = u - r, u + r
            s = np.where(l >= 0, 1., np.where(hi <= 0, 0., hi / np.maximum(hi - l, 1e-300))); e = np.where((l < 0) & (hi > 0), -s * l / 2, 0.); c1 = (u * s + e) @ V.T + o; A = np.einsum("nu,vxu,ui->vxni", V, s, W, optimize=True)
            t = to[j]; G = np.einsum("vxni,vji->vxjn", A, g[j], optimize=True); gx = np.einsum("nu,vxu,u->vxn", V, s, X / M, optimize=True); g1 = g[t]; md = mid[t]                      # the line of the class where it goes, taken away
            off = c1 - C[t] - np.einsum("vxj,vxjn->vxn", (np.concatenate([np.repeat(xm[None], len(c1), 0)[..., None], np.repeat(mid[j][:, None, :-1], M, 1)], 2) - md) / d, g1)
            seg = np.concatenate([(gx - g1[:, :, 0])[:, :, None], G[:, :, :-1] - g1[:, :, 1:] * (d[:-1] / d[1:])[:, None], G[:, :, -1:], off[:, :, None], e[..., None] * V.T], 2)
            ln = np.sqrt((seg ** 2).sum(-1)); RR = A @ R[j][:, None] @ np.swapaxes(A, -1, -2); tr = np.sqrt(np.trace(RR, axis1=-2, axis2=-1)); tot = ln.sum(-1) + tr
            sc = seg / np.sqrt(np.maximum(ln, 1e-12))[..., None]; new = tot[..., None, None] * (RR / np.maximum(tr, 1e-12)[..., None, None] + np.swapaxes(sc, -1, -2) @ sc); out[i * M:(i + len(c1)) * M] = new.reshape(-1, N, N)
        out = out[order].reshape(K, per, N, N); F = np.empty_like(R); worst = 0.
        for i in range(0, K, 512):                                      # one ellipse round those of the classes it comes from
            Y = out[i:i + 512].astype(float); wt = np.full(Y.shape[:2], 1 / per)
            for z in range(4):
                Mm = np.einsum("vp,vpij->vij", wt, Y) + 1e-9 * np.eye(N); Lc = np.linalg.inv(np.linalg.cholesky(Mm))[:, None]; lam = big(Lc @ Y @ np.swapaxes(Lc, -1, -2), z == 3)
                if z < 3: wt = wt * lam; wt /= wt.sum(1, keepdims=True)
            F[i:i + 512] = Mm * lam.max(1)[:, None, None]
        Lr = np.linalg.inv(np.linalg.cholesky(R)); q1 = np.linalg.eigvalsh(sym(Lr @ F @ np.swapaxes(Lr, -1, -2)))[:, -1]; half = np.sqrt(np.einsum("vii->vi", F)); ep = np.sqrt(np.einsum('i,vij,j->v', co, R, co)); sz = abs(g @ co).sum(1) + np.sqrt(np.einsum("i,vij,j->v", co, F, co))
        print(tag, "round", it, f"rest worst {half.max():.3f} median {np.median(half.max(1)):.3f} | TABLE eps worst {ep.max():.3f} median {np.median(ep):.3f}, answer +- {sz.max():.3f} | grows by {np.sqrt(q1.max()):.3f} in {(q1 > 1).mean():.3f} of classes {time.time() - t0:.0f}s", flush=True)
        if q1.max() <= 1: check(tag, r_, R, C, g, P, T, Ti, m, co, ep); return
        if half.max() > 50: print(tag, "blows up", flush=True); return
        R = F * 1.15 + floor
if __name__ == "__main__":
    r = json.load(open(sys.argv[1]))[int(sys.argv[2])]
    if len(sys.argv) > 4: r["net"][3] = (np.array(r["net"][3]) * float(sys.argv[4])).tolist()      # control: a network that does not forget
    main(r["net"], eval(sys.argv[3]), 30, f"{r['seed']} {sys.argv[3]}", r)
