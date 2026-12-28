"""A network read as a LINEAR machine with matrices that depend on the input: z' = A(x) z, answer c(x) z, first number always 1.
Only linear algebra: monomials of the memory, least squares, and balanced truncation. No descent, no law, the network is not touched."""
import itertools, json, sys, time
import numpy as np
from mech import streams, visited, balanced
from cert import round_net

def monomials(n, d): return [c for q in range(d + 1) for c in itertools.combinations_with_replacement(range(n), q)]
def lift(u, M): return np.stack([np.prod(u[..., list(c)], -1) if c else np.ones(u.shape[:-1]) for c in M], -1)
def cheb(x, p): return np.polynomial.chebyshev.chebvander(x, p)

def fit(n, deg=3, p=5, r=None, runs=3000, long=50, seed=0, ridge=1e-9, frame=None, extra=None):
    rng = np.random.default_rng(seed); x = streams(rng, runs, long); HH = visited(n, x); N = HH.shape[2]; r = r or min(N, 4)
    H = HH[:, 10:31].reshape(-1, N); X = np.stack([x[:, 10 + i:31 + i].reshape(-1) for i in range(8)], 1); w, R = balanced(n, H[::7], X[::7]); R = R[:r]; m = H.mean(0)
    s = abs((HH.reshape(-1, N) - m) @ R.T).max(0); R = R / s[:, None]
    if frame: R, m = frame
    M = monomials(r, deg); P = lift((HH - m) @ R.T, M)
    A0, A1, X0 = P[:, :-1].reshape(-1, len(M)), P[:, 1:].reshape(-1, len(M)), x.reshape(-1); y = (HH[:, 1:] @ n[5] + n[6]).reshape(-1); T = cheb(X0, p)
    if extra is not None:                                              # points of all the cells that can be reached, not only of the runs
        h, xe = extra; from mech import step; h1 = step(n, h, xe); A0 = np.r_[A0, lift((h - m) @ R.T, M)]; A1 = np.r_[A1, lift((h1 - m) @ R.T, M)]; T = np.r_[T, cheb(xe, p)]; y = np.r_[y, h1 @ n[5] + n[6]]
    B = np.einsum("pi,pj->pij", T, A0).reshape(len(A0), -1); S = B.T @ B; S += ridge * np.trace(S) / len(S) * np.eye(len(S))
    C = np.linalg.solve(S, B.T @ np.c_[A1, y]).T; K = len(M); A = C[:-1].reshape(K, p + 1, K).transpose(1, 0, 2); c = C[-1].reshape(p + 1, K); A[:, 0] = 0; A[0, 0, 0] = 1
    return dict(A=A, c=c, R=R, m=m, M=M, P=A0.T @ A0 / len(A0), TT=T.T @ T / len(T), start=lift((n[7] - m) @ R.T, M))

def reduce(f, most=14):
    """What is reached (P) and what later answers feel (Q), of the linear machine. The number 1 is kept as it is."""
    A, c = f["A"], f["c"]; E = f["TT"]; Q0 = np.einsum("ij,ia,jb->ab", E, c, c); Q = Q0.copy()
    for _ in range(60): Q = Q0 + np.einsum("ij,iab,ac,jcd->bd", E, A, Q, A, optimize=True)
    K = len(Q); g = f["P"][0, 1:]; Pc = f["P"][1:, 1:] - np.outer(g, g); Qc = Q[1:, 1:]                      # around the mean
    L = np.linalg.cholesky(Pc + 1e-12 * np.trace(Pc) * np.eye(K - 1)); w, U = np.linalg.eigh(L.T @ Qc @ L); w, U = np.maximum(w[::-1], 0), U[:, ::-1]
    V = np.linalg.solve(L.T, U).T; W = L @ U; out = {}                                                       # V reads, W writes, V W = 1
    for k in range(1, min(most, K - 1) + 1):
        v = np.zeros((k + 1, K)); u = np.zeros((K, k + 1)); v[0, 0] = u[0, 0] = 1; v[1:, 1:] = V[:k]; v[1:, 0] = -V[:k] @ g; u[1:, 1:] = W[:, :k]; u[1:, 0] = g
        out[k] = dict(A=np.einsum("ab,ibc,cd->iad", v, A, u), c=c @ u, start=v @ f["start"], read=v)
    return w, out

def alone(q, x):
    z = np.repeat(q["start"][None], len(x), 0); T = cheb(x, len(q["A"]) - 1); out = []
    for t in range(x.shape[1]):
        out.append(np.einsum("pi,ia,pa->p", T[:, t], q["c"], z)); z = np.clip(np.einsum("pi,iab,pb->pa", T[:, t], q["A"], z, optimize=True), -50, 50)
    return np.stack(out, 1)

def look(a):
    r, deg = a; t0 = time.time(); n = round_net(r["net"]); f = fit(n, deg); w, S = reduce(f); x = streams(np.random.default_rng(99), 2000, 100); y = visited(n, x)[:, 1:] @ n[5] + n[6]
    e = {k: float(abs(alone(q, x) - y).max()) for k, q in S.items()}; t = {k: float(np.sqrt(((alone(S[k], x) - y) ** 2).mean())) for k in (max(S),)}
    rho = lambda q: max(abs(np.linalg.eigvals(np.tensordot(cheb(np.array([v]), len(q["A"]) - 1)[0], q["A"], 1)[1:, 1:])).max() for v in np.linspace(-1, 1, 21))
    return r["id"], deg, float(abs(y - (y.max() + y.min()) / 2).max()), e, t, {k: round(float(rho(S[k])), 2) for k in S if k in (2, 5, 9, 14)}, (w[:10] / w.sum()).round(4).tolist(), r["text"], time.time() - t0

if __name__ == "__main__":
    from multiprocessing import Pool
    from evaluate import networks
    R = [r for g in sys.argv[1].split(",") for r in networks(g)]; best = []
    with Pool(int(sys.argv[2])) as p:
        for q in p.imap(look, [(r, d) for r in R for d in (3,)]):
            print(q[0], "deg", q[1], f"flat {q[2]:.2f} | " + " ".join(f"{k}:{v:.3f}" for k, v in q[3].items()), "| rms", {k: round(v, 4) for k, v in q[4].items()}, "| rho", q[5], f"{q[8]:.0f}s |", q[7][:60], flush=True)
