"""How many of the folds ("if" of the network) are needed: units are taken out one by one, and what is left is fitted again. The whole memory is kept. Seen error in closed loop, any stream."""
import sys, numpy as np
from evaluate import networks
from mech import visited, streams, balanced
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
def run(n):
    W, X, b, V, o, c, off, h0 = n; m = len(b); rng = np.random.default_rng(0); x = streams(rng, 1500, 60); H = visited(n, x); h = H[:, :-1].reshape(-1, 4); h1 = H[:, 1:].reshape(-1, 4); xs = x.reshape(-1)
    XX = np.stack([x[:, 10 + i:31 + i].reshape(-1) for i in range(8)], 1); w, R = balanced(n, H[:, 10:31].reshape(-1, 4)[::5], XX[::5]); S = np.linalg.cholesky(sum(np.outer(q, q) for q in np.diag(1 / np.sqrt(np.maximum(w, 1e-12) / w.max())) @ R if True) + 1e-9 * np.eye(4)) if False else np.eye(4)
    F = np.maximum(h @ W.T + np.multiply.outer(xs, X) + b, 0); L = np.c_[np.ones(len(h)), xs, h]; A = np.c_[F, L]; G = A.T @ A; B = A.T @ np.c_[h1, 3 * (h1 @ c)[:, None]]; yy = (np.c_[h1, 3 * (h1 @ c)[:, None]] ** 2).sum(); keep = list(range(m)); out = {}
    xt = streams(np.random.default_rng(99), 2000, 100); y = visited(n, xt)[:, 1:] @ c + off
    def fit(k): i = k + list(range(m, m + 6)); C = np.linalg.solve(G[np.ix_(i, i)] + 1e-9 * np.eye(len(i)), B[i]); return C, yy - (C * B[i]).sum()
    while True:
        C, e = fit(keep); q = len(keep); z = np.repeat(h0[None], 2000, 0); far = 0.
        for t in range(100): z = np.clip(np.c_[np.maximum(z @ W[keep].T + np.multiply.outer(xt[:, t], X[keep]) + b[keep], 0), np.ones(2000), xt[:, t], z] @ C[:, :4], -50, 50); far = max(far, abs(z @ c + off - y[:, t]).max())
        out[q] = far
        if not keep: break
        keep.pop(int(np.argmin([fit(keep[:i] + keep[i + 1:])[1] for i in range(q)])))
    return out, (y.max() - y.min()) / 2
for g in sys.argv[1].split(","):
    for r in networks(g):
        e, flat = run(raw(r["net"])); print(r["id"], f"flat {flat:.2f} |", " ".join(f"{k}:{e[k]:.2f}" for k in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20)), "| folds for .15:", min(k for k in e if all(e[j] <= .15 for j in e if j >= k)), flush=True)
