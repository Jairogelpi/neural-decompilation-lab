"""ReLU networks h' = V relu(W h + X x + b) + o, answer c h' + off: their streams, their memories, and the directions that are moved and felt."""
import numpy as np

def step(n, h, x):
    W, X, b, V, o, c, off, first = n
    return np.maximum(h @ W.T + np.multiply.outer(x, X) + b, 0) @ V.T + o

def streams(rng, runs, long):
    x = rng.uniform(-1, 1, (runs, long))
    k = rng.integers(0, 4, runs)
    x[k == 1] = np.sign(x[k == 1])
    x[k == 2] = np.repeat(x[k == 2], 5, 1)[:, :long]
    x[k == 3] = np.where(rng.random((int((k == 3).sum()), long)) < .3, np.sign(x[k == 3]), x[k == 3])
    return x

def visited(n, x):
    h = np.repeat(n[7][None], len(x), 0); out = [h]
    for t in range(x.shape[1]):
        h = step(n, h, x[:, t]); out.append(h)
    return np.stack(out, 1)

def balanced(n, H, X, ahead=8):
    """S: how memories move. G: what later answers feel."""
    W, Xw, b, V, o, c, off, first = n
    S = np.cov(H.T)
    G = np.zeros_like(S)
    h = H.copy(); J = np.repeat(np.eye(len(S))[None], len(h), 0)
    for t in range(ahead):
        on = (h @ W.T + np.multiply.outer(X[:, t], Xw) + b > 0).astype(float)
        J = np.einsum("ij,pj,jk,pkl->pil", V, on, W, J, optimize=True)
        h = step(n, h, X[:, t])
        g = np.einsum("i,pij->pj", c, J)
        G += g.T @ g / len(g)
    L = np.linalg.cholesky(S + 1e-12 * np.trace(S) * np.eye(len(S)))
    w, U = np.linalg.eigh(L.T @ G @ L); w, U = w[::-1], U[:, ::-1]
    return w, np.linalg.solve(L.T, U).T    # rows read: z = R h, with variance 1

def feats(z, x, deg=2):
    v = [np.ones(len(z)), x] + [z[:, i] for i in range(z.shape[1])]
    ix = [(i, j) for i in range(len(v)) for j in range(i, len(v))]
    return np.stack([v[i] * v[j] for i, j in ix], 1), ix
