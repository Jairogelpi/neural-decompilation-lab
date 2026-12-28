"""As window.py, but the k inputs do not begin in one large box: they begin in a small box for each cell of the last inputs before them (class v).
It grows from what the network visits, until nothing goes out. Then the memory at any time is in the sets of (class, last k inputs). Floats: a search."""
import json, sys, time
import numpy as np, sas
from mech import visited, streams
from window import raw, step, windows
def many(rng, runs, long):
    x = streams(rng, runs, long); return x
def cls(x, Pv):
    """Class of the last inputs, x (.., len(Pv)), oldest first."""
    i = np.minimum(((x + 1) / 2 * np.array(Pv)).astype(int), np.array(Pv) - 1); return np.ravel_multi_index(tuple(np.moveaxis(i, -1, 0)), Pv)
def grow(net, Pv, Pw, big=1.05, rounds=15, chunk=400, say=False):
    n = raw(net); N = len(n[5]); q = len(Pv); K = int(np.prod(Pv)); x = many(np.random.default_rng(5), 40000, 40); H = visited(n, x)[:, 20:]; xx = np.stack([x[:, 20 - q + i:40 - q + i + 1] for i in range(q)], -1)[:, :H.shape[1]]; H = H[:, :xx.shape[1]].reshape(-1, N); v = cls(xx.reshape(-1, q), Pv)
    num = np.bincount(v, minlength=K); mid = np.stack([np.bincount(v, H[:, i], K) for i in range(N)], 1) / np.maximum(num, 1)[:, None]; r = H - mid[v]; w, Q = np.linalg.eigh(np.cov(r.T)); T = Q.T; Ti = Q      # axes: how the memory moves when the last inputs are known
    U = r @ T.T; hi = np.full((K, N), -np.inf); lo = np.full((K, N), np.inf); np.maximum.at(hi, v, U); np.minimum.at(lo, v, U); e = .02 * (hi - lo) + 1e-6; hi, lo = hi + e, lo - e; seen = hi - lo
    W = windows(Pw); back = cls(W[:, -q:], Pv); assert all(b % a == 0 for a, b in zip(Pv, Pw[-q:]))
    for it in range(rounds):
        nh, nl = np.full((K, N), -np.inf), np.full((K, N), np.inf)
        for i in range(0, K):
            c0 = mid[i] + Ti @ ((hi[i] + lo[i]) / 2); G0 = (Ti * ((hi[i] - lo[i]) / 2)).T
            for a in range(0, len(W), chunk):
                g = W[a:a + chunk]; c = np.repeat(c0[None], len(g), 0); G = np.broadcast_to(G0, (len(g), N, N))
                for t in range(len(Pw)): c, G = step(n, c, G, g[:, t], 1 / Pw[t])
                b = back[a:a + chunk]; u = (c - mid[b]) @ T.T; s = abs(G @ T.T).sum(1); np.maximum.at(nh, b, u + s); np.minimum.at(nl, b, u - s)
        ratio = float(((nh - nl) / seen).max()); out = float(max((nh - hi).max(), (lo - nl).max()))
        if say: print("   round", it, "out", round(out, 4), "size over seen", round(ratio, 2), "median", round(float(np.median((nh - nl).max(1) / seen.max(1))), 2), flush=True)
        if out <= 0: return dict(n=n, mid=mid, T=T, Ti=Ti, hi=nh, lo=nl, ratio=ratio, rounds=it)
        if ratio > 1e3 or not np.isfinite(ratio): return None
        hi, lo = np.maximum(hi, nh + .05 * (nh - nl)), np.minimum(lo, nl - .05 * (nh - nl))
    return None
if __name__ == "__main__":
    for r in json.load(open(sys.argv[1]))[int(sys.argv[2]):int(sys.argv[3])]:
        if r.get("kind", "relu") != "relu": continue
        for Pv, Pw in eval(sys.argv[4]): t0 = time.time(); q = grow(r["net"], Pv, Pw, say=True); print(r["seed"], "memory", len(r["net"][4]), Pv, Pw, "CLOSED" if q else "no", q and q["ratio"], f"{time.time() - t0:.0f}s", r["text"][:60], flush=True)
