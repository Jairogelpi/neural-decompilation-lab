"""Exploratory, floats. A: worst seen growth of a small change of the memory after T steps (metric: covariance of the memory).
B: tube round the network itself when each input is known only within +-d. Symbols are never thrown away, so what blows up here blows up in any box."""
import json, sys, time
import numpy as np
from mech import visited, streams
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
def grow(n, L, Li, h, x):
    """Largest growth after 1..T steps, for each run."""
    W, X, b, V, o = n[:5]; J = np.repeat(np.eye(len(o))[None], len(h), 0); out = []
    for t in range(x.shape[1]):
        u = h @ W.T + np.multiply.outer(x[:, t], X) + b; J = np.einsum("ij,pj,jkp->pik", V, (u > 0) * 1., np.einsum("jk,pkl->jlp", W, J), optimize=True); h = np.maximum(u, 0) @ V.T + o
        out.append(np.linalg.norm(Li @ J @ L, 2, (1, 2)))
    return np.stack(out, 1)
def tube(n, sd, h, x, d, stop=20.):
    """Half size of the tube over the spread of the memory, at the last step; half size of the answer. inf if it blows up."""
    W, X, b, V, o, c = n[:6]; G = np.zeros((0, len(o))); m = h.copy()
    for v in x:
        u = m @ W.T + v * X + b; U = np.concatenate([G @ W.T, d * X[None]]); w = abs(U).sum(0); l, hi = u - w, u + w
        s = np.where(l >= 0, 1., np.where(hi <= 0, 0., hi / np.maximum(hi - l, 1e-300))); e = np.where((l < 0) & (hi > 0), -s * l / 2, 0.); hot = np.flatnonzero(e > 0)
        m = (u * s + e) @ V.T + o; G = np.concatenate([(U * s) @ V.T, e[hot, None] * V.T[hot]]); r = (abs(G).sum(0) / sd).max()
        if r > stop: return np.inf, np.inf
    return r, abs(G @ c).sum()
if __name__ == "__main__":
    t0 = time.time()
    for r in json.load(open(sys.argv[1]))[int(sys.argv[2])::int(sys.argv[3])]:
        if r.get("kind", "relu") != "relu": continue
        n = raw(r["net"]); N = len(n[4]); rng = np.random.default_rng(1); x = streams(rng, 1500, 40); H = visited(n, x); y = H[:, 1:] @ n[5]; F = H[:, 10:].reshape(-1, N); C = np.cov(F.T); w, Q = np.linalg.eigh(C); w = np.maximum(w, 1e-3 * w.max()); L = Q * np.sqrt(w); Li = (Q / np.sqrt(w)).T
        T = 12; h = H[:, 20]; xs = x[:, 20:20 + T].copy(); g = grow(n, L, Li, h, xs); i = np.argsort(-g[:, 7])[:64]; a, xa, ga = h[i], xs[i], g[i]      # then look for worse inputs
        for _ in range(40):
            z = np.where(rng.random(xa.shape) < .25, rng.choice([-1., 1., 0.], xa.shape) + 0, xa); z = np.where(z == 0, rng.uniform(-1, 1, z.shape), z); q = grow(n, L, Li, a, z); b = q[:, 7] > ga[:, 7]; xa[b], ga[b] = z[b], q[b]
        out = []
        for d in (1/8, 1/16, 1/32, 1/64, 1/128, 1/256):
            q = np.array([tube(n, np.sqrt(np.diag(C)), H[p, 10], x[p, 10:30], d) for p in range(24)]); out.append(f"1/{round(1/d)}: ok {np.isfinite(q[:, 0]).mean():.2f} size {np.median(q[:, 0]):.2f} answer {np.median(q[:, 1]):.3f}")
        print(r["seed"], N, "A random", g.max(0)[[0, 1, 3, 5, 7, 11]].round(2).tolist(), "worse", ga.max(0)[[0, 1, 3, 5, 7, 11]].round(2).tolist(), "| B", " | ".join(out), f"| flat {(y.max() - y.min()) / 2:.2f} {time.time() - t0:.0f}s", r["text"][:46], flush=True)
