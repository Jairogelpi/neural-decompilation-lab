"""INV-03 (theory/WIDE_NIGHT.md): proof for every length with the last inputs as the coordinates of a wide memory.
In each cell of the last j inputs the memory is  a + A e + B diag(r) s  with e (place inside the cell) and s in [-1, 1]. After k steps, for all the inputs, it has to be there again.
Usage: python window.py '{"task": "lag", "seed": 0, "j": 2, "k": 2, "n": 16}'. The samples only propose a, A, B and r; `images` and `outputs` check."""
import itertools
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numba as nb
import numpy as np

import hidden as Hd

EPS, ROUND, SHORT = .15, 1e-12, 2. ** 30
BACK = {"lag": 1, "two back": 2}                                       # y = q x(t) x(t - back)
RESULTS = Path(__file__).parent / "results"


def network(task, seed):
    rows = json.loads((RESULTS / ("hidden_train.json" if task == "lag" else "hidden_eval_train.json")).read_text(encoding="utf8"))
    p = {k: np.array(v) for k, v in next(r["net"] for r in rows if (r["task"], r["seed"]) == (task, seed)).items()}
    return p["W"][:-1].T.copy(), p["W"][-1].copy(), p["b"].copy(), p["V"].T.copy(), p["c"].copy(), p["r"].copy(), float(p["d"][0]), p["u"].copy()


@nb.njit(cache=True)
def block(W, X, b, V, c0, r0, d0, h, G, rho, used, mid, half, first, back, q, apart, most):
    """The zonotope h + G e (+- rho, rounding) through the inputs first, first + 1, ... The symbol i < len(mid) is the place of input i in its cell.
    most[t]: how far output and program can be apart at each step. Returns the last centre, directions, rounding and how many symbols are used."""
    m, n, T = W.shape[0], W.shape[1], len(mid)
    for t in range(first, T):
        size = np.abs(h) + rho
        for g in range(used):
            for i in range(n):
                size[i] += abs(G[i, g])
        v, P = W @ h + X * mid[t] + b, W @ G[:, :used].copy()
        P[:, t] += X * half[t]
        err = np.abs(W) @ (rho + ROUND * size) + ROUND * (np.abs(X) + np.abs(b))
        z, Z, new = np.zeros(m), np.zeros((m, used + m)), used
        small = np.zeros(m)
        for i in range(m):
            w = 0.
            for g in range(used):
                w += abs(P[i, g])
            w = w * (1 + ROUND) + err[i]
            low, high = v[i] - w, v[i] + w
            if low >= 0:
                z[i], small[i] = v[i], err[i]
                Z[i, :used] = P[i]
            elif high > 0:                                               # relu(v) - s v is between 0 and max(-s low, (1 - s) high), for any s in [0, 1]
                s = high / (high - low)
                e = max(-s * low, (1 - s) * high) / 2 * (1 + ROUND)
                z[i], small[i] = s * v[i] + e, s * err[i] + ROUND * (abs(v[i]) + w)
                Z[i, :used] = s * P[i]
                Z[i, new] = e
                new += 1
        size = np.abs(z) + small
        for g in range(new):
            for i in range(m):
                size[i] += abs(Z[i, g])
        h, used = V @ z + c0, new
        G = V @ Z[:, :used].copy()
        rho = np.abs(V) @ (small + ROUND * size) + ROUND * np.abs(c0)
        # output minus q x(t) x(t - back)
        y, D = r0 @ h + d0, r0 @ G
        size = np.abs(h) + rho
        for g in range(used):
            for i in range(n):
                size[i] += abs(G[i, g])
        slack = np.abs(r0) @ (rho + ROUND * size) + ROUND * (abs(d0) + 4 * abs(q))
        old = t - back
        if old >= 0:
            y -= q * mid[t] * mid[old]
            slack += abs(q) * half[t] * half[old]
            if apart:
                slack += abs(q) * (abs(mid[old]) * half[t] + abs(mid[t]) * half[old])
            else:
                D[t] -= q * mid[old] * half[t]
                D[old] -= q * mid[t] * half[old]
        most[t] = (abs(y) + np.abs(D).sum() + slack) * (1 + ROUND)
    return h, G, rho, used


@nb.njit(cache=True)
def rest(h, G, rho, used, T, j, a, A, C, bad):
    """How large the rest is, in the axes, from the straight function of the cell of arrival. C is nearly the inverse of the axes, and `bad` bounds what is lost by that."""
    n = len(h)
    D = G.copy()
    D[:, T - j:T] -= A
    v = h - a
    size = np.abs(h) + np.abs(a) + rho
    for g in range(used):
        for i in range(n):
            size[i] += abs(D[i, g])
    for g in range(j):
        for i in range(n):
            size[i] += abs(A[i, g])
    out, E = np.abs(C @ v) + np.abs(C) @ (rho + ROUND * size), C @ D
    for g in range(used):
        for i in range(n):
            out[i] += abs(E[i, g])
    return out * (1 + ROUND) + bad * size.max()


@nb.njit(cache=True)
def digits(number, n, T):
    out = np.zeros(T, nb.int64)
    for t in range(T - 1, -1, -1):
        out[t] = number % n
        number //= n
    return out


@nb.njit(cache=True, parallel=True)
def images(net, grid, a, A, B, C, bad, r, j, k, n, back, q, apart):
    """For each combination of cells of the j + k inputs: the rest at the end and the bound of each output."""
    W, X, b, V, c0, r0, d0, _ = net
    N, T, m = n ** (j + k), j + k, W.shape[1]
    far, most = np.zeros((N, m)), np.zeros((N, T))
    for job in nb.prange(N):
        cell = digits(job, n, T)
        old, new = 0, 0
        for t in range(j):
            old, new = old * n + cell[t], new * n + cell[k + t]
        G = np.zeros((m, T + m))
        G[:, :j] = A[old]
        G[:, T:] = B * r[old]
        h, G, rho, used = block(W, X, b, V, c0, r0, d0, a[old].copy(), G, ROUND * (np.abs(B) @ r[old]), T + m, grid[cell], np.full(T, 1. / n), j, back, q, apart, most[job])
        far[job] = rest(h, G, rho, used, T, j, a[new], A[new], C, bad)
    return far, most


@nb.njit(cache=True, parallel=True)
def begin(net, grid, a, A, C, bad, j, n, back, q, apart):
    """The first j steps, from the real start."""
    W, X, b, V, c0, r0, d0, u = net
    N, m = n ** j, W.shape[1]
    far, most = np.zeros((N, m)), np.zeros((N, j))
    for job in nb.prange(N):
        cell = digits(job, n, j)
        h, G, rho, used = block(W, X, b, V, c0, r0, d0, u.copy(), np.zeros((m, j)), np.zeros(m), j, grid[cell], np.full(j, 1. / n), 0, back, q, apart, most[job])
        far[job] = rest(h, G, rho, used, j, j, a[job], A[job], C, bad)
    return far, most


def play(net, h, x):
    W, X, b, V, c0, r0, d0, _ = net
    y = []
    for t in range(x.shape[1]):
        h = np.maximum(h @ W.T + x[:, t:t + 1] * X + b, 0) @ V.T + c0
        y.append(h @ r0 + d0)
    return h, np.array(y).T


def propose(net, grid, j, n, straight, rng, runs=300, axes="pca"):
    """From real sequences: a straight function for each cell, the axes, and a first size of the rests."""
    u, N = net[-1], n ** j
    x = rng.uniform(-1, 1, (N * runs, 10 + j))
    x = np.where(rng.random(x.shape) < rng.choice([0, .5, 1], (len(x), 1)), np.sign(x), x)
    e = rng.uniform(-1, 1, (N * runs, j)); e = np.where(rng.random(e.shape) < .5, np.sign(e), e)
    cell = np.array(list(itertools.product(range(n), repeat=j))).repeat(runs, 0)
    x[:, -j:] = grid[cell] + e / n
    h = play(net, np.tile(u, (len(x), 1)), x)[0].reshape(N, runs, -1)
    F = np.concatenate([np.ones((N, runs, 1)), e.reshape(N, runs, j)], 2)
    S = np.linalg.pinv(F) @ h
    a, A = S[:, 0], S[:, 1:].transpose(0, 2, 1).copy() * straight
    d = h - a[:, None] - np.einsum("cia,cra->cri", A, F[:, :, 1:])
    middle = (d.max(1) + d.min(1)) / 2
    d = d - middle[:, None]
    B = np.eye(len(u)) if axes == "eye" else np.linalg.eigh(np.einsum("cri,crk->ik", d, d))[1].copy()
    a, A, B = (np.round(v * SHORT) / SHORT for v in (a + middle, A, B))  # short numbers: other code reads the same certificate
    C = np.round(np.linalg.inv(B) * SHORT) / SHORT
    return a, A, B, C, np.abs(d @ C.T).max(1)


def prove(net, j, k, n, back, q=1., straight=True, apart=False, axes="pca", rounds=40, seed=0, say=print):
    grid = (2 * np.arange(n) + 1) / n - 1                               # cells [m - 1/n, m + 1/n]: exact when n is a power of 2
    assert n & (n - 1) == 0 and j >= back
    a, A, B, C, r = propose(net, grid, j, n, straight, np.random.default_rng(seed), axes=axes)
    gap = abs(np.eye(len(B)) - C @ B).sum(1).max() + 1e-12               # |B^-1 v - C v| <= |C| gap / (1 - gap) |v|
    bad = abs(C).sum(1).max() * gap / (1 - gap)
    arrive = np.arange(n ** (j + k)) % n ** j
    f0, m0 = begin(net, grid, a, A, C, bad, j, n, back, q, apart)
    up = lambda r: np.ceil(r * SHORT) / SHORT
    r = up(np.maximum(np.maximum(r, f0) * 1.05, 1e-6))
    for turn in range(rounds):
        far, most = images(net, grid, a, A, B, C, bad, r, j, k, n, back, q, apart)
        new = np.zeros_like(r)
        np.maximum.at(new, arrive, far)
        grows, out = float((new / r).max()), float(max(most[:, j:].max(), m0.max())) / EPS
        say(f"  turn {turn}: new rest over rest {grows:.4f}, output {out:.3f} of the limit, largest rest {r.max():.4f}")
        closed = bool((new <= r).all() and (f0 <= r).all())
        if closed or not grows < 1e3 or out > 100:
            break
        r = up(np.where(new > r, new * 1.03, r))
    return dict(j=j, k=k, n=n, q=q, straight=straight, apart=apart, axes=axes, closed=closed, turns=turn + 1, output=out, proved=closed and out <= 1, rest=float(r.max()), grows=grows, combinations=len(far)), (grid, a, A, B, r, most, m0)


def exact(net, x, back, q):
    """The largest error along a sequence, with fractions: other code, no rounding."""
    W, X, b, V, c0, r0, d0, u = [[[Fraction(float(v)) for v in row] for row in np.atleast_2d(m)] for m in net]
    x, q, h, worst = [Fraction(float(v)) for v in x], Fraction(q), u[0], Fraction(0)
    dot = lambda p, s: sum(map(lambda f, g: f * g, p, s))
    for t in range(len(x)):
        z = [max(dot(W[i], h) + X[0][i] * x[t] + b[0][i], Fraction(0)) for i in range(len(W))]
        h = [dot(V[i], z) + c0[0][i] for i in range(len(V))]
        worst = max(worst, abs(dot(r0[0], h) + d0[0][0] - (q * x[t] * x[t - back] if t >= back else 0)))
    return worst


def refute(net, found, j, k, n, back, q):
    """A real sequence that breaks the program, looked for only in the combinations whose bound is over the limit. None: not known."""
    grid, *_, most, m0 = found
    bad = np.argsort(-most[:, j:].max(1))[:2000]
    bad = bad[most[bad, j:].max(1) > EPS]
    if not len(bad):
        return None
    cells = np.array(np.unravel_index(bad, (n,) * (j + k))).T
    x = np.concatenate([grid[cells] + s / n for s in (0, 1, -1)] + [grid[cells] + np.sign(grid[cells]) / n])
    y = play(net, np.tile(net[-1], (len(x), 1)), x)[1]
    old = np.concatenate([np.zeros((len(x), back)), x], 1)[:, :x.shape[1]]
    e = abs(y - q * x * old).max(1)
    best = x[e.argmax()]
    sure = exact(net, best, back, q)
    return dict(sequence=best.tolist(), error=float(sure), broken=sure > Fraction(3, 20))


def inside(net, found, j, k, n, rng, runs=200000):
    """Real sequences: is each memory in the set of its cell? A bug would show here."""
    grid, a, A, B, r, *_ = found
    x = rng.uniform(-1, 1, (runs, j + 5 * k)); x[::2] = np.where(rng.random(x[::2].shape) < .5, np.sign(x[::2]), x[::2])
    h, worst = play(net, np.tile(net[-1], (runs, 1)), x[:, :j])[0], 0.
    for i in range(6):
        w = x[:, i * k:i * k + j]
        cell = np.minimum(((w + 1) / 2 * n).astype(int), n - 1)
        c = np.ravel_multi_index(cell.T, (n,) * j)
        e = (w - grid[cell]) * n
        worst = max(worst, float((abs((h - a[c] - np.einsum("cia,ca->ci", A[c], e)) @ np.linalg.inv(B).T) / r[c]).max()))
        if i < 5:
            h = play(net, h, x[:, j + i * k:j + (i + 1) * k])[0]
    return worst


def lipschitz(net, rng, longest=8, tries=4000):
    """Idea D: one number for all the states. A product of norms from above, and from below the worst pattern of units found on real sequences."""
    W, X, b, V, *_ , u = net
    above = float(np.linalg.norm(V, 2) * np.linalg.norm(W, 2))
    x = rng.uniform(-1, 1, (tries, 10 + longest)); x[::2] = np.sign(x[::2])
    h = play(net, np.tile(u, (tries, 1)), x[:, :10])[0]
    J, real = np.tile(np.eye(len(u)), (tries, 1, 1)), []
    for t in range(10, 10 + longest):
        v = h @ W.T + x[:, t:t + 1] * X + b
        J = np.einsum("im,cm,mk,ckl->cil", V, v > 0, W, J, optimize=True)
        h = np.maximum(v, 0) @ V.T + net[4]
        real.append(float(np.linalg.norm(J, 2, (1, 2)).max()))
    return dict(one_step_above=above, real_worst=real)


def run(task="lag", seed=0, j=2, k=2, n=16, back=None, **more):
    t0, net, back = time.perf_counter(), network(task, seed), back or BACK[task]
    out, found = prove(net, j, k, n, back, **more)
    if out["closed"]:
        out["inside"] = inside(net, found, j, k, n, np.random.default_rng(7))
    out["answer"] = "proved" if out["proved"] else "not known"
    if out["output"] > 1:
        found_out = refute(net, found, j, k, n, back, out["q"])
        out["answer"] = "refuted" if found_out and found_out["broken"] else "not known"
        out["largest_error_found"] = found_out
    return dict(task=task, seed=seed, back=back) | out | dict(seconds=round(time.perf_counter() - t0, 1)), found


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        job = json.loads(arg)
        keep = job.pop("keep", None)
        if job.pop("lipschitz", False):
            print(json.dumps(lipschitz(network(job["task"], job["seed"]), np.random.default_rng(0))), flush=True)
            continue
        out, (_, a, A, B, r, *_) = run(**job)
        print(json.dumps(out), flush=True)
        if keep and out["proved"]:                                     # whole numbers, in units of 2^-30
            whole = lambda v: np.round(v * SHORT).astype(np.int64).tolist()
            (RESULTS / keep).write_text(json.dumps(dict(result=out, unit="2^-30", a=whole(a), A=whole(A), B=whole(B), r=whole(r))), encoding="utf8")
