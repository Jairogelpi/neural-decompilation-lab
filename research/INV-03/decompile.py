"""INV-03 (theory/UNIVERSAL.md): first a certificate of what a network keeps of its past, without any program; then the program is read from it.
A memory is, in each cell of the last j inputs, a + A e + B diag(r) s, with e the place in the cell and s in [-1, 1]. An input of age i has cells[i] cells: old inputs need few.
Usage: python decompile.py '{"file": "hidden_train", "task": "lag", "seed": 0}'"""
import itertools
import json
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

ROUND = 1e-12
RESULTS = Path(__file__).parent / "results"


# ---------------------------------------------------------------- the network

def load(file, task, seed):
    rows = json.loads((RESULTS / f"{file}.json").read_text(encoding="utf8"))
    return arrays(next(r["net"] for r in rows if (r["task"], r["seed"]) == (task, seed)))


def arrays(net):
    p = {k: np.array(v, float) for k, v in net.items()}
    return p["W"][:-1].T.copy(), p["W"][-1].copy(), p["b"].copy(), p["V"].T.copy(), p["c"].copy(), p["r"].copy(), float(p["d"][0]), p["u"].copy()


def play(net, h, x):
    W, X, b, V, c0, r0, d0, _ = net
    y = []
    for t in range(x.shape[1]):
        h = np.maximum(h @ W.T + x[:, t:t + 1] * X + b, 0) @ V.T + c0
        y.append(h @ r0 + d0)
    return h, np.array(y).T


def answers(net, x):
    return play(net, np.tile(net[-1], (len(x), 1)), x)[1]


def inputs(shape, rng):
    x = rng.uniform(-1, 1, shape)
    return np.where(rng.random(shape) < rng.choice([0, .5, 1], (len(x), 1)), np.sign(x), x)


# ---------------------------------------------------------------- the certificate

@nb.njit(cache=True)
def through(net, h, G, rho, used, mid, half, first, y0, D, slack):
    """The zonotope h + G e (+- rho) through the inputs first, first + 1, ... At each step the output is y0 + D e +- slack, with e the places of the inputs in their cells."""
    W, X, b, V, c0, r0, d0, _ = net
    m, n, T = W.shape[0], W.shape[1], len(mid)
    for t in range(first, T):
        size = np.abs(h) + rho
        for g in range(used):
            for i in range(n):
                size[i] += abs(G[i, g])
        v, P = W @ h + X * mid[t] + b, W @ G[:, :used].copy()
        P[:, t] += X * half[t]
        err = np.abs(W) @ (rho + ROUND * size) + ROUND * (np.abs(X) + np.abs(b))
        z, Z, new, small = np.zeros(m), np.zeros((m, used + m)), used, np.zeros(m)
        for i in range(m):
            w = 0.
            for g in range(used):
                w += abs(P[i, g])
            w = w * (1 + ROUND) + err[i]
            low, high = v[i] - w, v[i] + w
            if low >= 0:
                z[i], small[i] = v[i], err[i]
                Z[i, :used] = P[i]
            elif high > 0:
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
        d = r0 @ G
        size = np.abs(h) + rho
        for g in range(used):
            for i in range(n):
                size[i] += abs(G[i, g])
        y0[t], D[t] = r0 @ h + d0, d[:T]
        slack[t] = (np.abs(d[T:]).sum() + np.abs(r0) @ (rho + ROUND * size) + ROUND * abs(d0)) * (1 + ROUND)
    return h, G, rho, used


@nb.njit(cache=True)
def rest(h, G, rho, used, T, j, a, A, C, bad):
    """How large the rest is, in the axes, from the straight function a + A e of the cell of arrival."""
    n = len(h)
    D = G.copy()
    D[:, T - j:T] -= A
    size = np.abs(h) + np.abs(a) + rho
    for i in range(n):
        size[i] += np.abs(D[i, :used]).sum() + np.abs(A[i]).sum()
    out, E = np.abs(C @ (h - a)) + np.abs(C) @ (rho + ROUND * size), C @ D[:, :used].copy()
    for i in range(n):
        out[i] += np.abs(E[i]).sum()
    return out * (1 + ROUND) + bad * size.max()


@nb.njit(cache=True)
def digits(number, base):
    out = np.zeros(len(base), nb.int64)
    for t in range(len(base) - 1, -1, -1):
        out[t] = number % base[t]
        number //= base[t]
    return out


@nb.njit(cache=True)
def arrival(cell, base, cells, j):
    """The cell of the last j inputs, that can be wider than the ones of the combination: its number, and place and size of each small cell inside it."""
    T, number = len(base), 0
    at, scale = np.zeros(j), np.zeros(j)
    for q in range(j):
        t, n = T - j + q, cells[j - 1 - q]
        f = base[t] // n
        c = cell[t] // f
        number = number * n + c
        scale[q] = 1. / f
        at[q] = ((2 * cell[t] + 1) / base[t] - (2 * c + 1) / n) * n                  # place of the small middle in the wide cell: exact, powers of 2
    return number, at, scale


@nb.njit(cache=True, parallel=True)
def images(net, jobs, base, cells, a, A, B, C, bad, r, j, start):
    """For each combination of cells: the cell of arrival, the rest there, and the outputs. start: from the real first memory, only the first j steps."""
    T, m, N = len(base), a.shape[1], len(jobs)
    far, to = np.zeros((N, m)), np.zeros(N, nb.int64)
    y0, D, slack = np.zeros((N, T)), np.zeros((N, T, T)), np.zeros((N, T))
    half = 1. / base
    for job in nb.prange(N):
        cell = digits(jobs[job], base)
        mid = (2 * cell + 1) / base - 1
        if start:
            h, G, rho, used = through(net, net[7].copy(), np.zeros((m, T)), np.zeros(m), T, mid, half, 0, y0[job], D[job], slack[job])
        else:
            old = 0
            for t in range(j):
                old = old * cells[j - 1 - t] + cell[t]
            G = np.zeros((m, T + m))
            G[:, :j] = A[old]
            G[:, T:] = B * r[old]
            h, G, rho, used = through(net, a[old].copy(), G, ROUND * (np.abs(B) @ r[old]), T + m, mid, half, j, y0[job], D[job], slack[job])
        to[job], at, scale = arrival(cell, base, cells, j)
        far[job] = rest(h, G, rho, used, T, j, a[to[job]] + A[to[job]] @ at, A[to[job]] * scale, C, bad)
    return far, to, y0, D, slack


def cell_of(x, cells):
    """x: the last j inputs, the oldest first. The number of the cell and the place in it."""
    n = np.array(cells[::-1], float)
    c = np.clip(((x + 1) / 2 * n).astype(int), 0, (n - 1).astype(int))
    return np.ravel_multi_index(c.T, cells[::-1]), (x - ((2 * c + 1) / n - 1)) * n


def fit(h, x, cells):
    """In each cell of real memories: a straight function and the rests."""
    j, N = len(cells), int(np.prod(cells))
    number, e = cell_of(x, cells)
    order = np.argsort(number, kind="stable")
    number, e, h = number[order], e[order], h[order]
    cut = np.searchsorted(number, np.arange(N + 1))
    a, A, d = np.zeros((N, h.shape[1])), np.zeros((N, h.shape[1], j)), np.zeros_like(h)
    for c in range(N):
        s = slice(cut[c], cut[c + 1])
        S = np.linalg.lstsq(np.column_stack([np.ones(s.stop - s.start), e[s]]), h[s], rcond=1e-6)[0]
        q = h[s] - S[0] - e[s] @ S[1:]
        middle = (q.max(0) + q.min(0)) / 2
        a[c], A[c], d[s] = S[0] + middle, S[1:].T, q - middle
    return a, A, d, cut


def propose(net, cells, rng, per_cell=200, before=30):
    """The same number of real memories in each cell."""
    j, N = len(cells), int(np.prod(cells))
    runs = max(per_cell, 12 * j)
    x = inputs((N * runs, before + j), rng)
    base = np.array(cells[::-1])
    c = np.array(np.unravel_index(np.arange(N).repeat(runs), cells[::-1])).T
    e = rng.uniform(-1, 1, (N * runs, j))
    e = np.where(rng.random(e.shape) < .5, np.sign(e), e)
    x[:, -j:] = (2 * c + 1 + e * (1 - 1e-9)) / base - 1
    h = play(net, np.tile(net[-1], (len(x), 1)), x)[0]
    return fit(h, x[:, -j:], cells)


def axes(net, d, x_runs, k, rng):
    """Directions in which the rests come: those of the data."""
    B = np.linalg.eigh(d.T @ d)[1].copy()
    return B, np.linalg.inv(B)


def certify(net, cells, k, rng, turns=60, say=None, seconds=600.):
    """A set of memories that holds the real start after j inputs and comes back to itself every k steps, for every input. None of it knows a program."""
    t0, j = time.perf_counter(), len(cells)
    cells = np.array(cells)
    assert (cells[:-1] >= cells[1:]).all() and all(n & (n - 1) == 0 for n in cells) and k <= j
    a, A, d, cut = propose(net, list(cells), rng)
    B, C = axes(net, d, None, k, rng)
    gap = abs(np.eye(len(B)) - C @ B).sum(1).max() + 1e-12
    bad = abs(C).sum(1).max() * gap / (1 - gap)
    r = np.array([abs(d[cut[c]:cut[c + 1]] @ C.T).max(0) for c in range(len(a))])
    first = cells[::-1].copy()
    base = np.concatenate([first, cells[:k][::-1]])
    f0, to0, *band0 = images(net, np.arange(np.prod(first)), first, cells, a, A, B, C, bad, r, j, True)
    r = np.maximum(np.maximum(r, f0) * 1.05, 1e-7)
    jobs, closed, grows = np.arange(np.prod(base)), False, np.inf
    for turn in range(turns):
        far, to, *band = images(net, jobs, base, cells, a, A, B, C, bad, r, j, False)
        new = np.zeros_like(r)
        np.maximum.at(new, to, far)
        grows, wide = float((new / r).max()), float(band[2][:, j:].max())
        if say:
            say(f"  turn {turn}: grows {grows:.4f}, largest rest {r.max():.4f}, slack of the output {wide:.4f}")
        closed = bool((new <= r).all() and (f0 <= r).all())
        if closed or not wide < 3 or time.perf_counter() - t0 > seconds:
            break
        r = np.where(new > r, new * 1.02, r)
    return dict(cells=cells.tolist(), k=k, closed=closed, turns=turn + 1, grows=grows, slack=wide, combinations=len(jobs), seconds=round(time.perf_counter() - t0, 1)), \
        dict(j=j, k=k, base=base, first=first, band0=band0, band=band, a=a, A=A, B=B, r=r, cells=cells)


def choose(net, j, k, rng, most=2 ** 20, runs=200000):
    """Which ages to cut: the one that takes away most of the rest for the work it adds. From real memories only."""
    x = inputs((runs, 40), rng)
    h = play(net, np.tile(net[-1], (runs, 1)), x)[0]
    s = h.std(0).max()
    size = lambda cells: float((fit(h, x[:, -j:], cells)[2] ** 2).sum(1).mean() ** .5) / s
    work = lambda cells: int(np.prod(cells) * np.prod(cells[:k]))
    cells = [1] * j
    path, now = [], size(cells)
    path.append((list(cells), now))
    while True:
        found = []
        for i in range(j):
            more = list(cells)
            more[i] *= 2
            if (i == 0 or more[i] <= cells[i - 1]) and work(more) <= most and runs / np.prod(more) > 3 * j + 10:
                q = size(more)
                found.append((np.log(now / q) / np.log(work(more) / work(cells)), more, q))
        if not found:
            return path
        _, cells, now = max(found, key=lambda f: f[0])
        path.append((list(cells), now))


def inside(net, cert, rng, runs=100000, far=60):
    """Real memories against the set, and real outputs against the bands: a mistake of the code would show here."""
    j, k = cert["j"], cert["k"]
    x = inputs((runs, j + far * k), rng)
    h, worst = play(net, np.tile(net[-1], (runs, 1)), x[:, :j])[0], 0.
    C = np.linalg.inv(cert["B"])
    for i in range(far + 1):
        number, e = cell_of(x[:, i * k:i * k + j], cert["cells"].tolist())
        worst = max(worst, float((abs((h - cert["a"][number] - np.einsum("cia,ca->ci", cert["A"][number], e)) @ C.T) / cert["r"][number]).max()))
        if i < far:
            h = play(net, h, x[:, j + i * k:j + (i + 1) * k])[0]
    return worst


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        job = json.loads(arg)
        net, rng = load(job["file"], job["task"], job["seed"]), np.random.default_rng(0)
        j, k = job.get("j", 2), job.get("k", 2)
        path = [(job["cells"], None)] if "cells" in job else choose(net, j, k, rng, job.get("most", 2 ** 18))
        for cells, left in path:
            out, cert = certify(net, cells, k, rng, say=print if job.get("say") else None)
            if out["closed"]:
                out["inside"] = inside(net, cert, rng, 20000)
            print(json.dumps(dict(task=job["task"], seed=job["seed"], left=left) | out), flush=True)
            if out["closed"] and out["slack"] < job.get("enough", .05):
                break
