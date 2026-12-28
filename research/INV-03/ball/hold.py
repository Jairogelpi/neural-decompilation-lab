# two pasts that the program does not tell apart (same z), then the same 3 inputs: how far the answers go; against two pasts at random. Seen, not proved.
import json, os, sys; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np, ball
from multiprocessing import Pool
from window import raw
from scipy.spatial import cKDTree
def one(a):
    f, i, r = a; n = raw(r["net"]); W, X, b, V, o, c, off, h0 = (np.array(v) for v in r["net"][:8]); g = np.random.default_rng(3); N = 60000
    step = lambda h, x: np.maximum(h @ W.T + x[:, None] * X + b, 0) @ V.T + o
    x = g.uniform(-1, 1, (N, 46)); x[::2] = np.sign(x[::2]); h = np.tile(h0, (N, 1))
    for t in range(40): h = step(h, x[:, t])
    y = h @ c + off; flat = (y.max() - y.min()) / 2; out = {}
    try: fit = ball.sas.fit(n, 2, 3); red = ball.sas.reduce(fit)[1]
    except Exception as e: return f, i, str(e)[:40]
    def follow(p):
        k = h[p]; q = h; d = {}
        for t in range(40, 46):
            q, k = step(q, x[:, t]), step(k, x[:, t]); d[t - 39] = abs((q - k) @ c).max() / flat
        return d
    d = follow(g.permutation(N)); out["any"] = [round(d[k], 3) for k in (1, 3, 6)]
    for p in (1, 2, 3):
        q = ball.worst(n, fit, red[p]); u = (h - fit["m"]) @ fit["R"].T; Z = np.stack([np.prod(u[:, list(mo)], 1) for mo in fit["M"]], 1) @ q["read"][1:].T; Z = Z.reshape(N, -1); Z = Z / Z.std(0); D, J = cKDTree(Z).query(Z, k=2); d = follow(J[:, 1]); out[p] = [round(d[k], 3) for k in (1, 3, 6)]
    return f, i, out
if __name__ == "__main__":
    jobs = [(f[:3], i, r) for f in ("big_eval", "second_eval", "third_eval") for i, r in enumerate(json.load(open(f + ".json")))]
    with Pool(16) as P:
        for v in P.imap(one, jobs): print(*v, flush=True)
