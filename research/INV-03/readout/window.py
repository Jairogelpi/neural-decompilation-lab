"""Cells over the last k INPUTS, and not over the memory; the old ones coarse, because little is left of them. From any memory of a box B, k inputs lead to a small set, one for each cell of the inputs.
If all those sets are inside B, every memory from step k on is in one of them. Work: (product of the pieces) x size of the network. Floats: a search."""
import json, sys, time
import numpy as np, sas
from mech import visited, streams
raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]
def step(n, c, G, xc, xh):
    """Middle (N, n) and symbols (N, s, n), one step with the input in xc +- xh. The error of each unit that folds is a new symbol."""
    W, X, b, V, o = n[:5]; u = c @ W.T + np.multiply.outer(xc, X) + b; U = G @ W.T; U = np.concatenate([U, np.broadcast_to(xh * X, (len(c), 1, len(X)))], 1); w = abs(U).sum(1); l, h = u - w, u + w
    s = np.where(l >= 0, 1., np.where(h <= 0, 0., h / np.maximum(h - l, 1e-300))); e = np.where((l < 0) & (h > 0), -s * l / 2, 0.); hot = np.flatnonzero(e.max(0) > 0)
    return (u * s + e) @ V.T + o, np.concatenate([(U * s[:, None]) @ V.T, e[:, hot, None] * V.T[hot][None]], 1)
def times(a, A, b, B):
    """Product of two sums of symbols: middle, symbols, what is lost."""
    return a * b, A * b[:, None] + B * a[:, None], abs(A).sum(1) * abs(B).sum(1)
def windows(P): return (2 * np.stack(np.unravel_index(np.arange(int(np.prod(P))), P), 1) + 1) / np.array(P) - 1      # P: pieces of each input, the oldest first
def sets(n, c0, G0, P, chunk):
    """The sets of memories after inputs in all the cells P, from one set."""
    w = windows(P) if P else np.zeros((1, 0))
    for i in range(0, len(w), chunk):
        g = w[i:i + chunk]; c = np.repeat(c0[None], len(g), 0); G = np.broadcast_to(G0, (len(g),) + G0.shape)
        for t in range(len(P)): c, G = step(n, c, G, g[:, t], 1 / P[t])
        yield c, G
def starts(n, P, chunk=300):
    """The same from the real start, with fewer inputs."""
    for j in range(len(P)): yield from sets(n, n[7], np.zeros((1, len(n[7]))), P[len(P) - j:], chunk)
def close(n, T, m, beta, P, chunk=500):
    """Bound of |T (h - m)| after k inputs, from the box beta."""
    Ti = np.linalg.inv(T); w = windows(P); top = np.zeros(len(T))
    for i in range(0, len(w), chunk):
        q = w[i:i + chunk]; c = np.repeat(m[None], len(q), 0); G = np.broadcast_to((Ti * beta).T, (len(q), len(T), len(T)))
        for t in range(len(P)): c, G = step(n, c, G, q[:, t], 1 / P[t])
        top = np.maximum(top, (abs((c - m) @ T.T) + abs(G @ T.T).sum(1)).max(0))
    return top
def worst(n, f, q):
    """The machine fitted again for the smallest bound, as in readout.py, with memories of many streams."""
    from readout import least, carried
    rng = np.random.default_rng(12); x = streams(rng, 4000, 40); H = visited(n, x); i, t = rng.integers(0, 4000, 40000), rng.integers(8, 40, 40000); h, v, h1 = H[i, t], x[i, t], H[i, t + 1]; rd = lambda h: sas.lift((h - f["m"]) @ f["R"].T, f["M"]) @ q["read"].T
    z, z1 = rd(h), rd(h1)[:, 1:]; s = np.r_[1, abs(z1).max(0)]; z, z1 = z / s, z1 / s[1:]; k = len(s) - 1; X = np.stack([v ** j for j in range(4)], 1); G = (X[:, :, None] * z[:, None]).reshape(len(z), -1); y = h1 @ n[5] + n[6]; rho = np.zeros(k); big = 1e9
    for _ in range(6):
        got = [least(G, z1[:, j], rho) for j in range(k)]; new = np.array([g[1] for g in got])
        for _ in range(200): new = np.minimum(np.maximum(new, [abs(G @ g[0] - z1[:, j]).max() + carried(g[0].reshape(4, k + 1), new) for j, g in enumerate(got)]), 1e3)
        last = least(G, y, new)
        if last[1] >= big * .995: break
        big = last[1]; keep = got, last; rho = new
    N = np.stack([g[0].reshape(4, k + 1) for g in keep[0]]); C = keep[1][0].reshape(4, k + 1); A = np.zeros((4, k + 1, k + 1)); A[0, 0, 0] = 1; back = np.array([[1, 0, .5, 0], [0, 1, 0, .75], [0, 0, .5, 0], [0, 0, 0, .25]])      # power -> Chebyshev
    A[:, 1:] = np.einsum("ij,ajb->iab", back, N); return dict(q, A=A, c=back @ C, read=q["read"] / s[:, None], start=q["start"] / s, powers=(N, C))
def run(net, p, P, M, deg=2, big=1.3, chunk=300, plain=False, full=False):
    n = raw(net); t0 = time.time(); f = sas.fit(n, deg, 3); q = sas.reduce(f)[1][p]; q = worst(n, f, q) if full else q; c, off = n[5], n[6]; F, fm, mon = f["R"], f["m"], f["M"]
    x = streams(np.random.default_rng(5), 3000, 60); H = visited(n, x)[:, 1:].reshape(-1, len(c)); m = H.mean(0); w, Q = np.linalg.eigh(np.cov(H.T)); T = Q.T / np.sqrt(np.maximum(w, 1e-4 * w.max()))[:, None]; T = np.eye(len(c)) if plain else T; first = abs((H - m) @ T.T).max(0) * big + 1e-6; low = np.max([(abs((a - m) @ T.T) + abs(B @ T.T).sum(1)).max(0) for a, B in starts(n, P)], 0) * (1 + 1e-6); first = np.maximum(first, low); beta = first; out = None
    for it in range(12):
        new = close(n, T, m, beta, P)
        if (new <= beta).all(): out = new; break
        beta = np.maximum(beta, new) * 1.1
        if (beta > 60 * first).any(): break
    if out is None: return dict(closed=False, grow=float((new / beta).max()), seconds=time.time() - t0)
    for _ in range(6): new = close(n, T, m, out, P); done = (new > out * .98).all(); out = np.maximum(np.minimum(out, new), low); 
    beta = out; Ti = np.linalg.inv(T); W2 = windows(P); from itertools import chain; xs = (2 * np.arange(M) + 1) / M - 1; far = np.zeros(p + 1); rd = q["read"][1:]
    def read(c, G):
        """Phi of the sets: sums of products of two, (N, p), symbols (N, s, p), lost (N, p)."""
        u, U = (c - fm) @ F.T, G @ F.T; z = np.zeros((len(c), p)); Z = np.zeros((len(c), G.shape[1], p)); L = np.zeros((len(c), p))
        for w, mo in zip(rd.T, mon):
            if len(mo) == 0: z += w
            elif len(mo) == 1: z += u[:, mo[0], None] * w; Z += U[:, :, mo[0], None] * w
            else: a, A, l = times(u[:, mo[0]], U[:, :, mo[0]], u[:, mo[1]], U[:, :, mo[1]]); z += a[:, None] * w; Z += A[:, :, None] * w; L += l[:, None] * abs(w)
        return z, Z, L
    A, C = q["A"], q["c"]; cheb = lambda v: sas.cheb(v, len(A) - 1)
    for c0, G in chain(sets(n, m, (Ti * beta).T, P, chunk), starts(n, P)):
        g = c0
        z, Z, L = read(c0, G); s = G.shape[1]
        for v in xs:
            c1, G1 = step(n, c0, G, np.full(len(g), v), 1 / M); z1, Z1, L1 = read(c1, G1); B = np.tensordot(cheb(np.array([v]))[0], A, 1)[1:]; b = cheb(np.array([v]))[0] @ C; e = 1e-5 / M; dB = (np.tensordot(cheb(np.array([v + e]))[0] - cheb(np.array([v - e]))[0], A, 1) / 2e-5)[1:]; db = (cheb(np.array([v + e]))[0] - cheb(np.array([v - e]))[0]) @ C / 2e-5      # slope x 1/M
            bend = lambda D: sum(abs(D[j]) for j in range(2, len(D))) * 6 / M ** 2                # what a straight line loses in the piece
            zz = np.c_[np.ones(len(g)), z]; mid = z1 - zz @ B.T; S = Z1.copy(); S[:, :s] -= Z @ B[:, 1:].T; S[:, s] -= zz @ dB.T
            lost = L1 + L @ abs(B[:, 1:]).T + abs(Z).sum(1) @ abs(dB[:, 1:]).T + (1 + abs(zz).sum(1))[:, None] * bend(A)[1:].max(1)
            far[:p] = np.maximum(far[:p], (abs(mid) + abs(S).sum(1) + lost).max(0)); y = c1 @ c + off - zz @ b; S = (G1 @ c)[:, :, None]; S[:, :s, 0] -= Z @ b[1:]; S[:, s, 0] -= zz @ db
            far[p] = max(far[p], (abs(y) + abs(S).sum((1, 2)) + L @ abs(b[1:]) + abs(Z).sum(1) @ abs(db[1:]) + (1 + abs(zz).sum(1)) * bend(C).max()).max())
    Pg = cheb(np.linspace(-1, 1, 201)); Aa = abs(np.einsum("gi,iab->gab", Pg, A))[:, 1:, 1:]; ca = abs(Pg @ C)[:, 1:]; rho = far[:p].copy()
    for _ in range(3000): rho = np.minimum(far[:p] + (Aa @ rho).max(0), 1e9)
    x = streams(np.random.default_rng(99), 2000, 100); y = visited(n, x)[:, 1:] @ c + off; more = dict(q=q, F=F, fm=fm, mon=mon, mid=m, beta=beta, rho_=rho, P=P, M=M) if full else {}
    return dict(more, closed=True, eps=float(far[p] + (ca @ rho).max()), out=far.round(3).tolist(), rho=rho.round(3).tolist(), seen=float(abs(sas.alone(q, x) - y).max()), flat=float((y.max() - y.min()) / 2), box=float((beta / first * big).max()), windows=len(W2) * M, seconds=round(time.time() - t0))
if __name__ == "__main__":
    for r in json.load(open(sys.argv[1]))[int(sys.argv[2]):int(sys.argv[3])]:
        if r.get("kind", "relu") != "relu": continue
        for P, M in eval(sys.argv[4]):
            for p in eval(sys.argv[5]): print(r["seed"], "memory", len(r["net"][4]), "units", len(r["net"][2]), P, M, "p", p, run(r["net"], p, P, M), r["text"][:60], flush=True)
