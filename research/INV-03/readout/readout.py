"""From an ordinary network, not touched, to the theorem of Reach.lean: cells of the memory that it can reach, a linear program that reads them, and
the largest error for every stream. Here floats, with the same sums as Reach.lean and a small margin: a search. Only what Lean accepts counts."""
import json, math, os, sys, time
from fractions import Fraction as Fr
import numpy as np, numba as nb
from evaluate import networks
from mech import visited, streams
import sas
D, Q, POW = 2 ** 20, 64, np.linalg.inv(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [.5, 0, .5, 0], [0, .75, 0, .25]]))      # x^i in Chebyshev; the other way round

@nb.njit
def mul(a, b, o):
    s = len(a) - 1; F = H = 0.
    for i in range(1, s): F += abs(a[i]); H += abs(b[i])
    r = F * H + a[s] * (abs(b[0]) + H) + b[s] * (abs(a[0]) + F) + a[s] * b[s]; c = a[0] * b[0]
    for i in range(1, s): o[i] = a[0] * b[i] + b[0] * a[i]
    o[0] = c; o[s] = r
@nb.njit
def put(w, a, o):
    if w != 0:
        for e in range(len(a) - 1): o[e] += w * a[e]
        o[-1] += abs(w) * a[-1]
@nb.njit
def quad(R, v, o, t):
    """A sum of products of two, as `sumA`."""
    o[:] = 0
    for i in range(len(R)):
        for j in range(i, len(R)):
            if R[i, j] != 0: mul(v[i], v[j], t); put(R[i, j], t, o)
@nb.njit(parallel=True)
def look(cells, num, a, W, X, b, V, o, c, off, M, R, N, C, rho, full):
    """For each cell and piece: cells where it goes; how far the program goes from what it reads; and from the answer."""
    n, m = V.shape; k = len(R); S = 3 + n + k; q0 = len(cells)
    lo = np.empty((q0, M, n), np.int32); hi = np.empty((q0, M, n), np.int32); far = np.zeros((q0 if full else 1, M, k + 1)); top = np.zeros((q0, n))
    for q in nb.prange(q0):
        s = cells[q]; v = np.zeros((n + 1, S)); v1 = np.zeros((n + 1, S)); v[0, 0] = v1[0, 0] = 1; un = np.empty((m, S)); z = np.zeros((k + 1, S)); T = np.zeros((4, S)); T[0, 0] = 1; t = np.empty(S); d = np.empty(S)
        for i in range(n): v[1 + i, 0] = a[i] * (2 * (s % num[i]) + 1 - num[i]); s //= num[i]; v[1 + i, 2 + i] = a[i]
        z[0, 0] = 1
        for j in range(k): quad(R[j], v, z[1 + j], t); z[1 + j, 2 + n + j] += rho[j]
        for p in range(M):
            T[1] = 0; T[1, 0] = (2 * p + 1) / M - 1; T[1, 1] = 1 / M; mul(T[1], T[1], T[2]); mul(T[2], T[1], T[3])
            for j in range(m):
                u = un[j]; u[:] = 0; u[0] = b[j]; put(X[j], T[1], u)
                for i in range(n): put(W[j, i], v[1 + i], u)
                w = 0.
                for e in range(1, S): w += abs(u[e])
                l, h = u[0] - w, u[0] + w
                if l >= 0: pass
                elif h <= 0: u[:] = 0
                else:
                    g = np.floor(Q * h / (h - l)) / Q; g = max(0., g); B = max(-g * l, (1 - g) * h); u *= g; u[0] += B / 2; u[S - 1] += B / 2
            for i in range(n):
                f = v1[1 + i]; f[:] = 0; f[0] = o[i]
                for j in range(m): put(V[i, j], un[j], f)
                w = 1e-7
                for e in range(1, S): w += abs(f[e])
                top[q, i] = max(top[q, i], abs(f[0]) + w)
                lo[q, p, i] = max(0, int(np.floor((f[0] - w + num[i] * a[i]) / (2 * a[i])))); hi[q, p, i] = min(num[i] - 1, int(np.floor((f[0] + w + num[i] * a[i]) / (2 * a[i]))))
            if full:
                for j in range(k + 1):
                    if j < k: quad(R[j], v1, d, t)
                    else:
                        d[:] = 0; d[0] = off
                        for i in range(n): put(c[i], v1[1 + i], d)
                    G = N[j] if j < k else C
                    for i in range(4):
                        for e in range(k + 1):
                            if G[i, e] != 0: mul(T[i], z[e], t); put(-G[i, e], t, d)
                    w = 0.
                    for e in range(S): w += abs(d[e])
                    far[q, p, j] = w
    return lo, hi, far, top
@nb.njit
def one_box(ca, a, cx, hx, W, X, b, V, o, c, off, R, N, C, rho, La, v, v1, un, z, T, t, d, far, lo, hi):
    """One box of memories and one piece of the input: far, and the ends of where it goes. As `box` in Reach.lean."""
    n, m = V.shape; k = len(R); S = 3 + n + k; v[:] = 0; v1[:] = 0; v[0, 0] = v1[0, 0] = 1; T[:] = 0; T[0, 0] = 1; z[:] = 0; z[0, 0] = 1
    for i in range(n): v[1 + i, 0] = ca[i]; v[1 + i, 2 + i] = a[i]
    for j in range(k): quad(R[j], v, z[1 + j], t); z[1 + j, 2 + n + j] += rho[j]
    T[1, 0] = cx; T[1, 1] = hx; mul(T[1], T[1], T[2]); mul(T[2], T[1], T[3])
    for j in range(m):
        u = un[j]; u[:] = 0; u[0] = b[j]; put(X[j], T[1], u)
        for i in range(n): put(W[j, i], v[1 + i], u)
        w = 0.
        for e in range(1, S): w += abs(u[e])
        l, h = u[0] - w, u[0] + w
        if l >= 0: pass
        elif h <= 0: u[:] = 0
        else:
            g = max(0., np.floor(Q * h / (h - l)) / Q); B = max(-g * l, (1 - g) * h); u *= g; u[0] += B / 2; u[S - 1] += B / 2
    for i in range(n):
        f = v1[1 + i]; f[0] = o[i]
        for j in range(m): put(V[i, j], un[j], f)
        w = 1e-9
        for e in range(1, S): w += abs(f[e])
        lo[i] = f[0] - w; hi[i] = f[0] + w
    for j in range(k + 1):
        if j < k: quad(R[j], v1, d, t)
        else:
            d[:] = 0; d[0] = off
            for i in range(n): put(c[i], v1[1 + i], d)
        G = N[j] if j < k else C
        for i in range(4):
            for e in range(k + 1):
                if G[i, e] != 0: mul(T[i], z[e], t); put(-G[i, e], t, d)
        far[j] = 0.
        for e in range(S): far[j] += abs(d[e])
@nb.njit(parallel=True)
def deep(cells, num, a, W, X, b, V, o, c, off, M, R, N, C, rho, eps, turns, most):
    """Boxes looked at if each one that does not pass is cut in two, along `turns`; and how many pieces never pass."""
    n, m = V.shape; k = len(R); S = 3 + n + k; count = np.zeros(len(cells), np.int64); bad = np.zeros(len(cells), np.int64)
    for q in nb.prange(len(cells)):
        v = np.empty((n + 1, S)); v1 = np.empty((n + 1, S)); un = np.empty((m, S)); z = np.empty((k + 1, S)); T = np.empty((4, S)); t = np.empty(S); d = np.empty(S); far = np.empty(k + 1); lo = np.empty(n); hi = np.empty(n)
        st = np.empty((len(turns) + 2, 2 * n + 3)); s = cells[q]; c0 = np.empty(n)
        for i in range(n): c0[i] = a[i] * (2 * (s % num[i]) + 1 - num[i]); s //= num[i]
        for p in range(M):
            if count[q] > most: bad[q] += 1; continue
            st[0, :n] = c0; st[0, n:2 * n] = a; st[0, 2 * n] = (2 * p + 1) / M - 1; st[0, 2 * n + 1] = 1 / M; st[0, 2 * n + 2] = 0; top = 1
            while top > 0:
                top -= 1; B = st[top].copy(); count[q] += 1; one_box(B[:n], B[n:2 * n], B[2 * n], B[2 * n + 1], W, X, b, V, o, c, off, R, N, C, rho, 0., v, v1, un, z, T, t, d, far, lo, hi)
                ok = far[k] <= eps
                for j in range(k): ok = ok and far[j] <= rho[j]
                if ok: continue
                g = int(B[2 * n + 2])
                if g == len(turns) or count[q] > most: bad[q] += 1; top = 0; continue
                i = turns[g]; at, wide = (i, n + i) if i < n else (2 * n, 2 * n + 1); h = B[wide] / 2; B[wide] = h; B[2 * n + 2] = g + 1; st[top] = B; st[top, at] -= h; st[top + 1] = B; st[top + 1, at] += h; top += 2
    return count, bad
@nb.njit
def mark(lo, hi, num, seen):
    new = []
    for q in range(len(lo)):
        for p in range(lo.shape[1]):
            l, h = lo[q, p], hi[q, p]
            for e in range(l[3], h[3] + 1):
                for g in range(l[2], h[2] + 1):
                    for f in range(l[1], h[1] + 1):
                        for y in range(l[0], h[0] + 1):
                            t = y + num[0] * (f + num[1] * (g + num[2] * e))
                            if not seen[t]: seen[t] = True; new.append(t)
    return new

whole = lambda v: np.round(np.asarray(v) * D) / D
def program(f, k):
    """What is read (sums of products of two of (1, u)) and the machine (powers of x times (1, z)), in whole numbers over D."""
    q = sas.reduce(f)[1][k]; R = np.zeros((k, 5, 5)); s = [max(1e-9, abs(sas.lift(f["seen"], f["M"]) @ q["read"][1 + j]).max()) for j in range(k)]; s = np.array([1.] + s)      # every number of the program about 1
    for j in range(k):
        for w, mon in zip(q["read"][1 + j], f["M"]):
            i = [0] * (2 - len(mon)) + [1 + e for e in mon]; R[j, i[0], i[1]] += w / s[1 + j]
    A = q["A"] * s[None, None] / s[None, :, None]; c = q["c"] * s[None]
    return whole(R), whole(np.einsum("ip,iab->apb", POW, A)[1:]), whole(np.einsum("ip,ib->pb", POW, c))

raw = lambda net: [np.array(v, float) for v in net[:6]] + [float(net[6]), np.array(net[7], float)]      # as it was saved, nothing rounded
def least(F, y, rho, rounds=10, G=17):
    """The sum of the columns of F with the smallest BOUND: largest error in one step + what it lets through of the errors `rho` that were there.
    Both are what is proved later, and both are linear: a linear program, only with the points that press."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, bmat
    k = len(rho); K = F.shape[1]; xs = np.linspace(-1, 1, G); P = np.stack([xs ** i for i in range(4)], 1); T = np.zeros((G * k, K)); S = np.zeros((G, G * k))      # T: the size of each number, at each x
    for g in range(G):
        for i in range(k): T[g * k + i, np.arange(4) * (k + 1) + 1 + i] = P[g]; S[g, g * k + i] = rho[i]
    through = lambda v: (S @ abs(T @ v)).max(); v = np.linalg.lstsq(F, y, rcond=None)[0]; e = abs(F @ v - y); best = v, e.max() + through(v); on = np.argsort(-e)[:500]; I, O = np.eye(G * k), np.ones
    for _ in range(rounds):
        A, b = F[on], y[on]; m = len(on)
        L = bmat([[csr_matrix(A), csr_matrix(-O((m, 1))), None, None], [csr_matrix(-A), csr_matrix(-O((m, 1))), None, None], [csr_matrix(T), None, None, csr_matrix(-I)], [csr_matrix(-T), None, None, csr_matrix(-I)], [None, None, csr_matrix(-O((G, 1))), csr_matrix(S)]], format="csr")
        r = linprog(np.r_[np.zeros(K), 1, 1, np.zeros(G * k)], L, np.r_[b, -b, np.zeros(2 * G * k + G)], bounds=[(None, None)] * K + [(0, None)] * (2 + G * k), method="highs")
        if r.x is None: break
        v = r.x[:K]; e = abs(F @ v - y)
        if e.max() + through(v) < best[1]: best = v, e.max() + through(v)
        if e.max() < r.x[K] * 1.01 + 1e-9: break
        on = np.unique(np.r_[on, np.argsort(-e)[:300]])
    return best
def sharpen(q, n, k):
    """What is read does not change; the machine is fitted again for the worst memory of all the cells."""
    W, X, b, V, o, c, off = q["w"]; R = q["R"]; rng = np.random.default_rng(11); P = 60_000; pick = rng.integers(0, len(q["cells"]), P); num, a = q["num"], q["a"]
    u = a * (2 * (np.stack(np.unravel_index(q["cells"][pick], num, order="F"), 1) + rng.random((P, 4))) - num); x = rng.uniform(-1, 1, P); one = lambda u: np.c_[np.ones(len(u)), u]
    read = lambda u: np.c_[np.ones(len(u)), np.einsum("pi,aij,pj->pa", one(u), R, one(u), optimize=True)]; u1 = np.maximum(u @ W.T + np.multiply.outer(x, X) + b, 0) @ V.T + o; z, z1 = read(u), read(u1)[:, 1:]
    F = (np.stack([x ** i for i in range(4)], 1)[:, :, None] * z[:, None]).reshape(P, -1); rho = np.zeros(k); y = u1 @ c + off; big = 1e9
    for _ in range(6):
        got = [least(F, z1[:, j], rho) for j in range(k)]; new = np.array([g[1] for g in got])
        for _ in range(200): new = np.maximum(new, [abs(F @ g[0] - z1[:, j]).max() + carried(g[0].reshape(4, k + 1), new) for j, g in enumerate(got)]); new = np.minimum(new, 1e3)
        last = least(F, y, new)
        if last[1] < big * .995: big = last[1]; keep = got, last
        else: break
        rho = new
    got, last = keep; return whole(np.stack([g[0].reshape(4, k + 1) for g in got])), whole(last[0].reshape(4, k + 1))
def carried(M, rho): xs = np.linspace(-1, 1, 33); return (abs(np.stack([xs ** i for i in range(4)], 1) @ M)[:, 1:] @ rho).max()

def search(net, k, num, M, limit=200_000, refit=60000, worst=True):
    n = raw(net); f = sas.fit(n, 2, 3); W, X, b, V, o, c, off, h0 = n; F, m = np.round(f["R"] * 1024) / 1024, np.round(f["m"] * 1024) / 1024; G = np.linalg.inv(F); num = np.array(num); asc = np.ascontiguousarray
    w = [asc(q) for q in (W @ G, X, b + W @ m, F @ V, F @ (o - m), c @ G)] + [float(off + c @ m)]; u0 = F @ (h0 - m); empty = np.zeros((k, 5, 5)), np.zeros((k, 4, k + 1)), np.zeros((4, k + 1)), np.zeros(k)
    L = np.maximum(abs(u0), 1.) * 1.1
    for grow in range(20):
        a = np.ceil(L / num * D) / D; seen = np.zeros(int(np.prod(num)), bool); i0 = np.floor((u0 + num * a) / (2 * a)).astype(int); s = int(np.ravel_multi_index(i0, num, order="F")); seen[s] = True; front = np.array([s]); top = np.zeros(4)
        while len(front):
            lo, hi, _, t = look(front, num, a, *w, M, *empty, False); top = np.maximum(top, t.max(0))
            if (top >= num * a).any() or seen.sum() > limit: break
            front = np.array(mark(lo, hi, num, seen))
        if not (top >= num * a).any() or L.max() > 40: break
        L = np.where(top >= num * a, top * 1.05, L)
    if (top >= num * a).any() or seen.sum() > limit: return None
    cells = np.flatnonzero(seen); rng = np.random.default_rng(3); pick = rng.integers(0, len(cells), refit)
    u = a * (2 * (np.stack(np.unravel_index(cells[pick], num, order="F"), 1) + rng.random((refit, 4))) - num); f = sas.fit(n, 2, 3, frame=(F, m), extra=(m + u @ G.T, rng.uniform(-1, 1, refit))); f["seen"] = u
    R, N, C = program(f, k); rho = np.zeros(k); N, C = sharpen(dict(w=w, R=R, cells=cells, num=num, a=a), n, k) if worst else (N, C)
    for it in range(500):
        far = look(cells, num, a, *w, M, R, N, C, rho, True)[2].max((0, 1)); new = np.maximum(rho, far[:k] * (1 + 1e-3))
        if (new - rho).max() < 1e-4 * new.max(): break
        rho = new
        if rho.max() > 1e3: return None
    rho = np.ceil(rho * 1.002 * D) / D; far = look(cells, num, a, *w, M, R, N, C, rho, True)[2].max((0, 1))
    if (far[:k] > rho * (1 - 1e-6)).any(): return None
    return dict(net=net, F=F, m=m, w=w, u0=u0, a=a, num=num, cells=cells, M=M, R=R, N=N, C=C, rho=rho, eps=float(np.ceil(far[k] * D * (1 + 1e-6)) / D), i0=i0, k=k, z0=np.array([whole(np.einsum("ij,i,j", r, np.r_[1, u0], np.r_[1, u0])) for r in R]))

def alone(q, x):
    z = np.repeat(np.r_[1., q["z0"]][None], len(x), 0); out = []
    for v in x.T:
        T = np.stack([v ** i for i in range(4)], 1); out.append(np.einsum("pi,ib,pb->p", T, q["C"], z)); z = np.c_[np.ones(len(x)), np.clip(np.einsum("aib,pi,pb->pa", q["N"], T, z), -50, 50)]
    return np.stack(out, 1)

def exact(q):
    """The network and the same one in the other axes, with fractions, and a D that makes them all whole."""
    f = lambda v: [f(a) for a in v] if isinstance(v, (list, np.ndarray)) else Fr(float(v)); W, X, b, V, o, c, off, h0 = f(q["net"][:8]); T, m = f(q["F"]), f(q["m"]); n = len(T)
    A = [r + [Fr(i == j) for j in range(n)] for i, r in enumerate(T)]                                    # Gauss, exact
    for i in range(n):
        p = next(j for j in range(i, n) if A[j][i] != 0); A[i], A[p] = A[p], A[i]; A[i] = [v / A[i][i] for v in A[i]]
        for j in range(n):
            if j != i: A[j] = [v - A[j][i] * u for v, u in zip(A[j], A[i])]
    G = [r[n:] for r in A]; dot = lambda a, v: sum((x * y for x, y in zip(a, v)), Fr(0)); by = lambda M, N: [[dot(r, col) for col in zip(*N)] for r in M]
    new = [by(W, G), X, [u + dot(r, m) for u, r in zip(b, W)], by(T, V), [dot(r, [u - v for u, v in zip(o, m)]) for r in T], by([c], G)[0], off + dot(c, m)]
    out = dict(old=[W, X, b, V, o, c, off], new=new, T=T, t=[-dot(r, m) for r in T], h0=h0, u0=[dot(r, [u - v for u, v in zip(h0, m)]) for r in T]); L = 2 ** 20
    def walk(v):
        nonlocal L
        if isinstance(v, list): [walk(a) for a in v]
        else: L = math.lcm(L, v.denominator)
    walk(list(out.values())); return dict(out, D=L)

def writer(D):
    I = lambda v: int(Fr(float(v)) * D) if not isinstance(v, Fr) else int(v * D)
    row = lambda v: "[" + ", ".join(str(I(q)) for q in v) + "]"; rows = lambda v: "[" + ", ".join(row(q) for q in v) + "]"
    terms = lambda G, at: "[" + ", ".join(f"({I(G[i, j])}, {i}, {at(j)})" for i in range(G.shape[0]) for j in range(G.shape[1]) if I(G[i, j])) + "]"
    def machine(N, C): t = lambda G: terms(G, lambda j: j + 3 if j else 0); return f"[{', '.join(t(g) for g in N)}]", t(C)
    return I, row, rows, terms, machine
def lean(q):
    e = exact(q); D = e["D"]; I, row, rows, terms, machine = writer(D); marks = sum(1 << int(s) for s in q["cells"]); nx, out = machine(q["N"], q["C"]); ints = lambda v: str([int(a) for a in v])
    net = lambda name, w: f"def {name} : Net := ⟨{D}, {rows(w[0])}, {row(w[1])}, {row(w[2])}, {rows(w[3])}, {row(w[4])}, {row(w[5])}, {I(w[6])}⟩\n"
    return ("/-- As it was saved after training. -/\n" + net("original", e["old"]) + "/-- The same in other axes. -/\n" + net("net", e["new"]) + f"def T : List (List ℤ) := {rows(e['T'])}\ndef t : List ℤ := {row(e['t'])}\ndef h0 : List ℤ := {row(e['h0'])}\ndef u0 : List ℤ := {row(e['u0'])}\n"
        f"def marks : ℕ := 0x{marks:x}\ndef prog : Map := ⟨{row(q['a'])}, {ints(q['num'])}, marks, [{', '.join(terms(r, lambda j: j) for r in up(q['R']))}],\n  {nx},\n  {out}, {row(q['rho'])}, {q['M']}, {D // q['M']}, {Q}, {I(q['eps'])}⟩\n"
        f"def z0 : List ℤ := {row(q['z0'])}\ndef first : List ℕ := {ints(q['i0'])}\n"), machine
def up(R):
    """`vars h 0` is (1, 0, h...): one place more."""
    out = np.zeros((len(R), 6, 6)); at = [0, 2, 3, 4, 5]
    for i in range(5):
        for j in range(5): out[:, at[i], at[j]] = R[:, i, j]
    return out

if __name__ == "__main__":
    nb.set_num_threads(int(sys.argv[2]))
    for r in [r for g in sys.argv[1].split(",") for r in networks(g)][int(sys.argv[4]):int(sys.argv[5])]:
        for num, M in eval(sys.argv[3]):
            for k in eval(sys.argv[6]):
                t0 = time.time(); q = search(r["net"], k, num, M)
                if q is None: print(r["id"], num, M, k, "no", flush=True); continue
                n = raw(r["net"]); x = streams(np.random.default_rng(99), 2000, 100); y = visited(n, x)[:, 1:] @ n[5] + n[6]; W, X, b, V, o, c, off = q["w"]; y1 = visited([W, X, b, V, o, c, off, q["u0"]], x)[:, 1:] @ c + off
                print(r["id"], num, M, "k", k, "cells", len(q["cells"]), f"PROVED {q['eps']:.3f} seen {abs(alone(q, x) - y).max():.3f} flat {abs(y - (y.max() + y.min()) / 2).max():.2f} other axes {abs(y - y1).max():.1e} rho {q['rho'].round(3).tolist()} {time.time() - t0:.0f}s", flush=True)
