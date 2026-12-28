"""Program and address of one network, without the law of its task. The search is not trusted: only the check of Lean counts."""
import numpy as np
from mech import streams, visited, balanced, feats
from box import minimax

D = 80000                                                              # 4 decimals and pieces of 1/128 are whole

def round_net(net, q=D):
    f = lambda v: np.round(np.array(v, float) * q) / q
    W, X, b, V, o, c, off, first = net[:8]
    return [f(W), f(X), f(b), f(V), f(o), f(c), float(f(off)), f(first)]

def axes(R, n, k):
    """T: the k rows that read the numbers, and each cell of the memory by itself. G T = 1."""
    T = np.eye(n); piv = []
    for i in range(k):
        r = abs(R[i]).copy(); r[piv] = -1; piv.append(int(r.argmax()))
    T[piv] = R[:k]
    return T, piv

def fit(n, k, seed=0, runs=3000, long=40):
    rng = np.random.default_rng(seed); x = streams(rng, runs, long); HH = visited(n, x); N = HH.shape[2]
    H = HH[:, 10:31].reshape(-1, N); X = np.stack([x[:, 10 + i:31 + i].reshape(-1) for i in range(8)], 1)
    w, R = balanced(n, H[::7], X[::7]); m0 = H.mean(0)
    A0, A1, X0 = HH[:, :-1].reshape(-1, N), HH[:, 1:].reshape(-1, N), x.reshape(-1)
    s = abs((A0 - m0) @ R[:k].T).max(0); r = np.round(R[:k] / s[:, None] * 1000) / 1000           # what is read: three decimals
    T, piv = axes(r, N, k); m = m0 @ r.T
    rd = lambda h: h @ r.T - m
    z1 = rd(A1); start = np.round(rd(n[7]) * 1e4) / 1e4
    def alone(Cz):
        z = np.zeros((runs, long + 1, k)); z[:, 0] = start
        for t in range(long): z[:, t + 1] = np.clip(feats(z[:, t], x[:, t])[0] @ Cz.T, -2, 2)
        return z
    F, ix = feats(rd(A0), X0); Cz = np.stack([minimax(F, z1[:, i]) for i in range(k)])
    for _ in range(3):
        zp = alone(Cz)[:, :-1].reshape(-1, k); F, _ = feats(zp, X0); Cz = np.round(np.stack([minimax(F, z1[:, i]) for i in range(k)]) * 1e4) / 1e4
    z = alone(Cz); zp = z[:, :-1].reshape(-1, k); F, _ = feats(zp, X0); B, _ = feats(zp, 0 * X0)
    y = A1 @ n[5] + n[6]; Ca = np.round(minimax(F, y) * 1e4) / 1e4
    use = [i for i, (a, b) in enumerate(ix) if 1 not in (a, b)]
    Ce = np.zeros((N, len(ix))); Ce[:, use] = np.stack([minimax(B[:, use], A0[:, i]) if N <= 16 else np.linalg.lstsq(B[:, use], A0[:, i], rcond=None)[0] for i in range(N)])
    Ce = np.round(Ce * D) / D
    # the address of the number itself is exact: r E(z) = z + m
    want = np.zeros((k, len(ix))); want[:, ix.index((0, 0))] = m
    for i in range(k): want[i, ix.index((0, 2 + i))] = 1
    others = [i for i in range(N) if i not in piv]
    Ce[piv] = np.round(np.linalg.solve(r[:, piv], want - r[:, others] @ Ce[others]) * D) / D
    rest = abs((A0 - B @ Ce.T) @ T.T).max(0)
    return dict(prog=(Cz, Ca, Ce, ix), T=T, piv=piv, rest=rest, Z=abs(zp).max(0), start=start, eig=w / w.sum(), far=float(abs(F @ Ca - y).max()), sd=float(y.std()), flat=float(abs(y - (y.max() + y.min()) / 2).max()))
