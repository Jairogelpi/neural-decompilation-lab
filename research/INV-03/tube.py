"""INV-03 (theory/UNIVERSAL.md): program and proof together, for wide memories that forget at once or slowly.
Coordinates: the variables z of a program as they were j steps ago, and the last j inputs. In each cell of them the memory of the network is a + A e + B diag(r) s, with e the place in the cell.
After k steps, for every input, the memory has to be there again; the new place is known, because z follows its own law. With no variables it is window.py.
The program can come from anywhere (hidden.discover finds it from answers): it only proposes, and it is what is proved.
Usage: python tube.py '{"file": "hidden_train", "tasks": ["lag"], "seeds": [0]}'"""
import itertools
import json
import sys
import time

import numba as nb
import numpy as np

import decompile as D
import hidden as H

EPS, ROUND = .15, 1e-12


@nb.njit(cache=True)
def follow(law, left, right, c, Z, rem, mid, half, at):
    """One step of a law of degree 2 on z = c + Z e +- rem, with the input mid + half e[at]. Returns the next values; the last one is the output."""
    d, S, out = len(c), Z.shape[1], law.shape[1]
    q, Q, w, size = np.zeros(d + 1), np.zeros((d + 1, S)), np.zeros(d + 1), np.zeros(d + 1)
    q[:d], Q[:d], w[:d] = c, Z, rem
    q[d], Q[d, at] = mid, half
    for i in range(d + 1):
        size[i] = np.abs(Q[i]).sum()
    n, N, m = np.zeros(out), np.zeros((out, S)), np.zeros(out)
    for t in range(len(left)):
        i, o = left[t], right[t]
        if not np.any(law[t]):
            continue
        if i < 0:
            p, P, e = 1., np.zeros(S), 0.
        elif o < 0:
            p, P, e = q[i], Q[i].copy(), w[i]
        elif i == o:
            p, P = q[i] ** 2 + size[i] ** 2 / 2, 2 * q[i] * Q[i]
            e = size[i] ** 2 / 2 + 2 * w[i] * (abs(q[i]) + size[i]) + w[i] ** 2
        else:
            p, P = q[i] * q[o], q[i] * Q[o] + q[o] * Q[i]
            e = size[i] * size[o] + w[i] * (abs(q[o]) + size[o]) + w[o] * (abs(q[i]) + size[i]) + w[i] * w[o]
        e += ROUND * (1 + abs(p) + np.abs(P).sum() + e)
        for v in range(out):
            if law[t, v]:
                n[v] += law[t, v] * p
                N[v] += law[t, v] * P
                m[v] += abs(law[t, v]) * e
    return n, N, m


FAST = {"reassoc", "contract"}                                          # sums in any order: the margin for rounding holds for all of them


@nb.njit(cache=True, fastmath=FAST)
def mix(M, i, G, used, row):
    """row = M[i] @ G. Returns the sum of its absolute values."""
    row[:used] = 0.
    for q in range(G.shape[0]):
        c = M[i, q]
        if c:
            for g in range(used):
                row[g] += c * G[q, g]
    s = 0.
    for g in range(used):
        s += abs(row[g])
    return s


@nb.njit(cache=True, fastmath=FAST)
def step(net, h, G, rho, used, mid, half, at, score, weight, row, S, part, q0):
    """One step of the network on h + G e +- rho, in place, and its output (centre, directions, rounding). score: how much each symbol makes the units doubtful.
    q0: if given, what each unit gets from the rests (their part of h is `part`, their symbols come after S) is known to be at most that."""
    W, X, b, V, c0, r0, d0, _ = net
    m, n = W.shape
    size = np.zeros(n)
    for i in range(n):
        size[i] = abs(h[i]) + rho[i]
        for g in range(used):
            size[i] += abs(G[i, g])
    new, H1, R1 = used, c0.copy(), ROUND * np.abs(c0)
    G1 = np.zeros((n, G.shape[1]))
    for u in range(m):
        v, err = X[u] * mid + b[u], ROUND * (abs(X[u]) + abs(b[u]))
        for q in range(n):
            v += W[u, q] * h[q]
            err += abs(W[u, q]) * (rho[q] + ROUND * size[q])
        mix(W, u, G, used, row)
        row[at] += X[u] * half
        w = 0.
        for g in range(used):
            w += abs(row[g])
        w = w * (1 + ROUND) + err
        low, high = v - w, v + w
        if len(q0):
            c, t = 0., 0.
            for q in range(n):
                c += W[u, q] * part[q]
                t += abs(row[S + q])
            t += ROUND * (abs(c) + t + 1)
            low, high = v - c - (w - t) + max(c - t, -q0[u]), v - c + (w - t) + min(c + t, q0[u])
        if high <= 0:
            continue
        s, e = 1., 0.
        if low < 0:
            s = high / (high - low)
            e = max(-s * low, (1 - s) * high) / 2 * (1 + ROUND)
            for g in range(len(score)):
                score[g] += abs(row[g]) * (e * weight[u] / w)
        z, small = s * v + e, s * err + (ROUND * (abs(v) + w) if e else 0.)
        total = abs(z) + small + s * w + e + abs(v)
        for i in range(n):
            c = V[i, u]
            H1[i] += c * z
            R1[i] += abs(c) * (small + ROUND * total)
            for g in range(used):
                G1[i, g] += c * s * row[g]
            if e:
                G1[i, new] = c * e
        if e:
            new += 1
    h[:], G[:], rho[:] = H1, G1, R1
    y, slack, Y = d0, ROUND * abs(d0), np.zeros(new)
    for i in range(n):
        t = abs(h[i]) + rho[i]
        for g in range(new):
            Y[g] += r0[i] * G[i, g]
            t += abs(G[i, g])
        y += r0[i] * h[i]
        slack += abs(r0[i]) * (rho[i] + ROUND * t)
    return new, y, Y, slack


@nb.njit(cache=True)
def one(net, law, left, right, low, wide, nz, cells, base, place, e0, e1, a, A, B, C, bad, r, start, weight, score, far, rests, where):
    """C: the inverse of the axes and, under it, the weights of the units; r: for each cell, the largest rest in each of them.
    One box of places: e = e0 + e1 * symbol, for the variables, the inputs and the rests. Gives how many cells of arrival there are, and in `rests` and `where` the rest in each and its number.
    far[t]: the largest distance of the outputs. The last value is how far out of their range the variables go."""
    d, j, T, m = len(nz), len(cells), len(base), len(net[7])
    k, S = (0 if start else T - j), d + T
    c, Z, rem, old = np.zeros(d), np.zeros((d, S)), np.zeros(d), 0
    for i in range(d):
        old = old * nz[i] + place[i]
        if not start:
            g = wide[i] / nz[i] / 2
            c[i], Z[i, i] = low[i] + wide[i] * (2 * place[i] + 1) / nz[i] / 2 + g * e0[i], g * e1[i]
            rem[i] = ROUND * (abs(low[i]) + wide[i])
    G, row = np.zeros((m, S + m + (T if start else k) * len(net[2]))), np.zeros(S + m + T * len(net[2]))
    if start:
        h, rho, part, q0 = net[7].copy(), np.zeros(m), np.zeros(m), np.zeros(0)
    else:
        for t in range(j):
            old = old * cells[t] + place[d + t]
        own = r[old, :m]
        part, q0 = B @ (own * e0[S:]), r[old, m:].copy()
        h, rho = a[old] + A[old] @ e0[:d + j] + part, ROUND * (np.abs(a[old]) + np.abs(B) @ own + 1)
        for q in range(d + j):
            G[:, q] = A[old][:, q] * e1[q]
        G[:, S:S + m] = B * (own * e1[S:])
    used = S + m
    cs, Zs, rs = c.copy(), Z.copy(), rem.copy()                           # the variables go through all the inputs; the network, j steps ahead, only through the new ones
    for t in range(T):
        half = e1[d + t] / base[t]
        mid = (2 * place[d + t] + 1.) / base[t] - 1 + e0[d + t] / base[t]
        n, Q, w = follow(law, left, right, c, Z, rem, mid, half, d + t)
        c, Z, rem = n[:d], Q[:d].copy(), w[:d]
        if t == k - 1:
            cs, Zs, rs = c.copy(), Z.copy(), rem.copy()
        if start or t >= j:
            used, y, Y, slack = step(net, h, G, rho, used, mid, half, d + t, score, weight, row, S, part, q0 if t == j else q0[:0])
            far[t] = abs(y - n[d]) + np.abs(Y[:S] - Q[d]).sum() + np.abs(Y[S:]).sum() + slack + w[d] + ROUND
    # arrival: the place of the inputs is known; that of the variables is cs + Zs e +- rs, in one or more cells
    first, last, many, out = np.zeros(d, nb.int64), np.zeros(d, nb.int64), 1, 0.
    for i in range(d):
        g = np.abs(Zs[i]).sum() + rs[i]
        u, v = (cs[i] - g - low[i]) / wide[i] * nz[i], (cs[i] + g - low[i]) / wide[i] * nz[i]
        if u < -1e-9 or v > nz[i] + 1e-9:
            out = max(out, -u, v - nz[i])
        first[i], last[i] = min(max(int(np.floor(u - 1e-9)), 0), nz[i] - 1), min(max(int(np.floor(v + 1e-9)), 0), nz[i] - 1)
        many *= last[i] - first[i] + 1
    if many > len(where):
        return 0, 1e9
    tail, at, scale = 0, np.zeros(j), np.zeros(j)
    for q in range(j):
        t = T - j + q
        f = base[t] // cells[q]
        p = place[d + t] // f
        tail = tail * cells[q] + p
        scale[q], at[q] = e1[d + t] / f, (2 * (place[d + t] - p * f) + 1. + e0[d + t]) / f - 1
    pick, size = first.copy(), np.abs(h) + rho
    for i in range(m):
        size[i] += np.abs(G[i, :used]).sum()
    for number in range(many):
        to = 0
        for i in range(d):
            to = to * nz[i] + pick[i]
        for q in range(j):
            to = to * cells[q]
        to += tail
        v, E, extra, more = h - a[to], G[:, :used].copy(), np.zeros(len(C)), np.abs(a[to]).copy()
        for i in range(d):
            g = wide[i] / nz[i] / 2
            v -= A[to][:, i] * ((cs[i] - (low[i] + wide[i] * (2 * pick[i] + 1) / nz[i] / 2)) / g)
            for q in range(S):
                if Zs[i, q]:
                    E[:, q] -= A[to][:, i] * (Zs[i, q] / g)
            extra += np.abs(C @ A[to][:, i]) * (rs[i] / g)
            more += np.abs(A[to][:, i]) * (4 + 2 * abs(low[i]) / g)
        for q in range(j):
            v -= A[to][:, d + q] * at[q]
            E[:, d + T - j + q] -= A[to][:, d + q] * scale[q]
            more += np.abs(A[to][:, d + q])
        R = np.abs(C @ v) + np.abs(C) @ (rho + 4 * ROUND * (size + more)) + extra
        for i in range(len(C)):
            R[i] += mix(C, i, E, used, row)
        rests[number], where[number] = R * (1 + ROUND) + bad * (size + more).max() * 4, to
        for i in range(d - 1, -1, -1):                                  # the next cell
            pick[i] += 1
            if pick[i] <= last[i]:
                break
            pick[i] = first[i]
    return many, out


@nb.njit(cache=True, parallel=True)
def images(net, law, left, right, low, wide, nz, cells, base, jobs, a, A, B, C, bad, r, start, threads, leaves, good, sure):
    """Every combination of cells. One that does not arrive inside is cut in two, by the place that makes most units doubtful, up to `leaves` pieces. good: the distance of the outputs that is asked.
    Gives, for each cell, the largest rest that arrives; the largest distance of the outputs; how many pieces were used; and how far the variables go out of their range."""
    d, m, N, T = len(nz), len(net[7]), a.shape[0], len(base)
    S, n = d + T, d + T + (0 if start else m)
    new, far, used, out = np.full((threads, N, len(C)), -1.), np.zeros((threads, T)), np.zeros(len(jobs), nb.int64), np.zeros(threads)
    grid, weight = np.concatenate((nz, base)), np.sqrt((net[3] ** 2).sum(0))
    for job in nb.prange(len(jobs)):
        th, place = nb.get_thread_id(), D.digits(jobs[job], grid)
        E0, E1, top, made = np.zeros((leaves + 1, S + m)), np.ones((leaves + 1, S + m)), 1, 1
        rests, where = np.zeros((512, len(C))), np.zeros(512, nb.int64)
        while top:
            top -= 1
            e0, e1 = E0[top].copy(), E1[top].copy()
            score, apart = np.zeros(S + m), np.zeros(T)
            many, gone = one(net, law, left, right, low, wide, nz, cells, base, place, e0, e1, a, A, B, C, bad, r, start, weight, score, apart, rests, where)
            gone = 0. if sure and gone < 1e8 else gone
            fine = gone == 0 and apart.max() <= good
            for q in range(many):
                fine = fine and np.all(rests[q] <= r[where[q]])
            if start:
                score[:d] = 0.
            g = int(score[:n].argmax())
            if not fine and made < leaves and score[g] > 0:
                made += 1
                for side in (-1., 1.):
                    E0[top], E1[top] = e0, e1
                    E0[top, g] += side * e1[g] / 2
                    E1[top, g] /= 2
                    top += 1
                continue
            out[th] = max(out[th], gone)
            far[th] = np.maximum(far[th], apart)
            for q in range(many):
                new[th, where[q]] = np.maximum(new[th, where[q]], rests[q])
        used[job] = made
    most, wide_out = np.full((N, len(C)), -1.), np.zeros(T)
    for th in range(threads):
        most, wide_out = np.maximum(most, new[th]), np.maximum(wide_out, far[th])
    return most, wide_out, used, out.max()


def parts(terms):
    return np.array([t[0] if len(t) else -1 for t in terms]), np.array([t[1] if len(t) > 1 else -1 for t in terms])


def variables(law, x):
    """The variables of the program after each input, from zero."""
    d, z, out = law.shape[1] - 1, np.zeros((len(x), law.shape[1] - 1)), []
    for t in range(x.shape[1]):
        z = (H.features(z, x[:, t]) @ law)[:, :d]
        out.append(z)
    return np.array(out).transpose(1, 0, 2) if d else np.zeros((len(x), x.shape[1], 0))


def pasts(shape, rng):
    """Real sequences of every kind: loose, at the limits, and long pushes to one side, that take the variables to the ends of their range."""
    x, (runs, long) = D.inputs(shape, rng), shape
    push = np.clip(rng.uniform(-1.3, 1.3, (runs, 1)) + rng.choice([0, .05, .3], (runs, 1)) * rng.normal(size=shape), -1, 1)
    turn = np.where(np.arange(long) >= rng.integers(0, long, (runs, 1)), rng.choice([-1, 1], (runs, 1)), 1)
    return np.where(np.arange(runs)[:, None] % 2 == 0, x, push * turn)


def span(law, d):
    """A box of the variables that the law never leaves from zero, for every input in [-1, 1]; None if it does not stop growing. Interval arithmetic, and a last check outwards."""
    terms, lo, hi = H.powers(d), np.zeros(d), np.zeros(d)

    def move(lo, hi):
        lo, hi = np.append(lo, -1.), np.append(hi, 1.)
        a, b = np.zeros(d), np.zeros(d)
        for t, c in zip(terms, law[:, :d]):
            if not t:
                u, v = 1., 1.
            elif len(t) == 1:
                u, v = lo[t[0]], hi[t[0]]
            else:
                q = [p * r for p in (lo[t[0]], hi[t[0]]) for r in (lo[t[1]], hi[t[1]])]
                u, v = min(q), max(q)
                if t[0] == t[1]:
                    u = 0. if lo[t[0]] <= 0 <= hi[t[0]] else min(lo[t[0]] ** 2, hi[t[0]] ** 2)
            a, b = a + np.minimum(c * u, c * v), b + np.maximum(c * u, c * v)
        return a, b
    for _ in range(400):
        a, b = move(lo, hi)
        lo, hi = np.minimum(lo, a), np.maximum(hi, b)
        if max(-lo.min(initial=0), hi.max(initial=0)) > 20:
            return None
    for more in (0., 1e-12, 1e-9, 1e-6):
        u, v = lo - more, hi + more
        a, b = move(u, v)
        if (a >= u).all() and (b <= v).all():                             # rounding: far below the 1e-12 that is added to every bound, and noted in UNIVERSAL.md
            return u, v
    return None


def play1(net, h, x):
    W, X, b, V, c0, *_ = net
    return np.maximum(h @ W.T + x[:, None] * X + b, 0) @ V.T + c0


class Tube:
    def __init__(self, net, law, j, k, seed=0, runs=200000, before=30):
        self.net, self.law, self.j, self.k, self.d = net, np.array(law, float), j, k, len(law[0]) - 1
        self.left, self.right = parts(H.powers(self.d))
        rng = np.random.default_rng(seed)
        self.lives = self.living()
        x = pasts((runs, before), rng)
        length = rng.integers(0, before + 1, runs)                        # the first steps count too
        x = np.where(np.arange(before) < (before - length)[:, None], np.nan, x)
        h, z = np.tile(net[-1], (runs, 1)), np.zeros((runs, self.d))
        for t in range(before):
            on, v = ~np.isnan(x[:, t]), np.nan_to_num(x[:, t])
            z = np.where(on[:, None], (H.features(z, v) @ self.law)[:, :self.d], z)
            h = np.where(on[:, None], play1(net, h, v), h)
        self.pool, self.poolz, self.rng = h, z, rng                      # real memories j steps ago, with their variables
        self.z = z
        lo, hi = np.minimum(self.z.min(0), 0), np.maximum(self.z.max(0), 0)
        box = span(self.law, self.d) if self.d else None
        self.sure = bool(box and ((box[1] - box[0]) <= 1.6 * (hi - lo) + 1e-9).all())    # the variables are proved to stay in this range
        self.low, self.wide = (box[0], box[1] - box[0]) if self.sure else (lo - .02 * (hi - lo), 1.04 * (hi - lo))
        self.wide = np.maximum(self.wide, 1e-6)
        self.net_scale = h.std(0).max()
        self.x = pasts((runs, j), rng)
        for t in range(j):
            h = play1(net, h, self.x[:, t])
        self.h = h

    def living(self):
        """Which variables still count j steps later: in a delay the old ones do not, and to cut them is a waste."""
        d, terms = self.d, H.powers(self.d)
        uses = np.array([[any(self.law[t, v] and i in terms[t] for t in range(len(terms))) for v in range(d + 1)] for i in range(d)], int).reshape(d, d + 1)
        after = np.eye(d, dtype=int)
        for _ in range(self.j):
            after = ((after @ uses[:, :d]) > 0).astype(int)
        return after.any(1)

    def cell(self, shape):
        """shape: cells of the variables, then of the inputs, the oldest first."""
        shape = np.array(shape)
        q = np.column_stack([(self.z - self.low) / self.wide * 2 - 1, self.x])
        c = np.clip(((q + 1) / 2 * shape).astype(int), 0, shape - 1)
        return np.ravel_multi_index(c.T, tuple(shape)), (q - ((2 * c + 1) / shape - 1)) * shape

    def fit(self, shape):
        """A straight function in each cell, helped where there are few memories by the one of all of them."""
        number, e = self.cell(shape)
        N, p, m = int(np.prod(shape)), self.d + self.j, self.h.shape[1]
        F = np.column_stack([np.ones(len(e)), e])
        whole = np.linalg.lstsq(np.column_stack([np.ones(len(e)), self.place()]), self.h, rcond=None)[0]
        c = np.array(np.unravel_index(np.arange(N), tuple(shape))).T
        middle = (2 * c + 1) / np.array(shape) - 1
        near = np.concatenate([(whole[0] + middle @ whole[1:])[:, None], np.repeat(whole[None, 1:], N, 0) / np.array(shape)[None, :, None]], 1)
        order = np.argsort(number, kind="stable")
        FF, FH = np.zeros((N, p + 1, p + 1)), np.zeros((N, p + 1, m))
        cut = np.searchsorted(number[order], np.arange(N + 1))
        for i in np.flatnonzero(np.diff(cut)):
            s = order[cut[i]:cut[i + 1]]
            FF[i], FH[i] = F[s].T @ F[s], F[s].T @ self.h[s]
        few = 1e-2 * np.eye(p + 1)
        S = np.linalg.solve(FF + few, FH + few @ near)
        rest = self.h - np.einsum("rp,rpm->rm", F, S[number]) if len(e) * p * m < 3e7 else np.concatenate([self.h[s] - np.einsum("rp,rpm->rm", F[s], S[number[s]]) for s in np.array_split(np.arange(len(e)), 40)])
        return S[:, 0], S[:, 1:].transpose(0, 2, 1).copy(), rest, number, cut, order

    def even(self, shape, each=60):
        """Real memories for every cell, the same number in each: a real past of that cell of the variables, and then inputs of the cell."""
        shape, rng, d = np.array(shape), self.rng, self.d
        N, each = int(np.prod(shape)), max(each, 6 * (d + self.j))
        nz = shape[:d]
        c = np.clip(((self.poolz - self.low) / self.wide * nz).astype(int), 0, nz - 1)
        number = np.ravel_multi_index(c.T, tuple(nz)) if d else np.zeros(len(self.pool), int)
        order = np.argsort(number, kind="stable")
        cut = np.searchsorted(number[order], np.arange(int(np.prod(nz)) + 1))
        want = np.arange(N).repeat(each)
        place = np.array(np.unravel_index(want, tuple(shape))).T
        zone = want // int(np.prod(shape[d:]))
        have = cut[zone + 1] - cut[zone]
        keep = have > 0
        place, zone, have = place[keep], zone[keep], have[keep]
        pick = order[cut[zone] + (rng.random(len(zone)) * have).astype(int)]
        e = rng.uniform(-1, 1, (len(zone), self.j))
        e = np.where(rng.random(e.shape) < .5, np.sign(e), e) * (1 - 1e-9)
        x, h = (2 * place[:, d:] + 1 + e) / shape[d:] - 1, self.pool[pick]
        for t in range(self.j):
            h = play1(self.net, h, x[:, t])
        self.z, self.x, self.h = self.poolz[pick], x, h

    def place(self):
        return np.column_stack([(self.z - self.low) / self.wide * 2 - 1, self.x])

    def work(self, shape):
        return int(np.prod(shape)) * int(np.prod(shape[self.d:][max(self.j - self.k, 0):]))

    def path(self, most, top=16):
        """Which coordinates to cut, in order: the one that takes away most of the rest for the work it adds."""
        shape = [1] * (self.d + self.j)
        left = lambda s: float((self.fit(s)[2] ** 2).sum(1).mean() ** .5) / self.net_scale
        now, out = left(shape), []
        while True:
            out.append((shape, now))
            found = []
            for i in range(len(shape)):
                s = list(shape)
                s[i] *= 2
                newer = i >= self.d and any(s[q] > s[q + self.k] for q in range(self.d, len(s) - self.k))     # an input never needs a finer place when it is older
                if (i >= self.d or self.lives[i]) and self.work(s) <= most and np.prod(s) <= 2 ** 14 and not newer and s[i] <= top:
                    q = left(s)
                    found.append((np.log(now / q) / np.log(self.work(s) / self.work(shape)), s, q))
            if not found:
                return out
            _, shape, now = max(found, key=lambda f: f[0])

    def prove(self, shape, leaves=64, loose=4, room=1.5, floor=1e-3, turns=40, seconds=300., good=EPS, say=None):
        t0, d, j, k, threads = time.perf_counter(), self.d, self.j, self.k, nb.get_num_threads()
        shape = np.array(shape)
        self.even(shape)
        a, A, rest, number, cut, order = self.fit(shape)
        B = np.linalg.eigh(rest.T @ rest)[1].copy()
        C = np.linalg.inv(B)
        gap = abs(np.eye(len(B)) - C @ B).sum(1).max() + 1e-12
        bad = abs(C).sum(1).max() * gap / (1 - gap)
        C = np.vstack([C, self.net[0]])                                  # the box, and what each unit gets from the rests
        seen = np.zeros((len(a), len(C)))
        np.maximum.at(seen, number, abs(rest @ C.T))
        nz, cells = shape[:d], shape[d:]
        r = room * np.maximum(seen, .5 * np.quantile(seen, .9, 0)) + floor * self.net_scale
        fixed, more = (self.net, self.law, self.left, self.right, self.low, self.wide), (a, A, B, C, bad)
        one = np.ones(d, int)                                           # the start: the real first memory, variables at zero, the first j inputs
        begin = np.maximum(cells, 2 ** int(min(12 / j, 6)))
        zero = np.clip(((0 - self.low) / self.wide * nz).astype(int), 0, nz - 1)
        base = np.concatenate([cells, np.full(max(k - j, 0), loose), cells[max(j - k, 0):]])   # the inputs that will be inside the variables need no place
        grid = np.concatenate([nz, base])
        every = np.arange(int(np.prod(grid)))
        coarse = every // int(np.prod(base[j:]))
        on, closed, why = np.diff(cut) > 0, False, "turns"
        first = np.arange(int(np.prod(begin))) + int(np.ravel_multi_index(tuple(zero), tuple(nz)) if d else 0) * int(np.prod(begin))
        for turn in range(turns):
            f0, soon, p0, o0 = images(*fixed, nz, cells, begin, first, *more, r, True, threads, leaves, good, self.sure)
            top, far, pieces, out = images(*fixed, nz, cells, base, every[on[coarse]], *more, r, False, threads, leaves, good, self.sure)
            top = np.maximum(top, f0)
            fresh = (top[:, 0] >= 0) & ~on
            hit = on & (top[:, 0] >= 0)
            over = (top > r).any(1) & hit
            grows, worst = float((top / r)[hit].max()), float(max(far.max(), soon.max()))
            if say:
                say(f"  turn {turn}: {on.sum()} cells, {fresh.sum()} new, {over.sum()} not inside, grows {grows:.3f}, largest rest {r[on].max():.4f}, output {worst:.4f}, pieces {pieces.mean():.1f} each, {(pieces >= leaves).sum()} at the limit, out of range {max(out, o0):.2g}, {time.perf_counter() - t0:.0f}s")
            closed = bool(not over.any() and not fresh.any() and max(out, o0) == 0)
            if closed or not (worst < 20 and grows < 1e4) or time.perf_counter() - t0 > seconds:
                why = "" if closed else "grows" if not (worst < 20 and grows < 1e4) else "time"
                break
            on |= fresh
            r = np.where(top > r, top * 1.05, r)
        return dict(shape=shape.tolist(), j=j, k=k, leaves=leaves, closed=closed, why=why, proved=closed and worst <= EPS, output=worst, turns=turn + 1, grows=grows,
                    cells=int(on.sum()), combinations=int(on[coarse].sum()), pieces=int(pieces.sum()), seconds=round(time.perf_counter() - t0, 1)), dict(a=a, A=A, B=B, r=r, on=on)


def program(net, seed=0):
    """A program for the network from its answers only (hidden.discover): nobody says the law. None if none is found."""
    W, X, b, V, c0, r0, d0, u = net
    system = (u, lambda h, x: np.maximum(h @ W.T + np.outer(x, X) + b, 0) @ V.T + c0, lambda h: h @ r0 + d0)
    out, _ = H.discover(system, np.random.default_rng(seed))
    return (out["tried"][-1]["law"], out["tried"][-1]["words"]) if out["found"] else (None, None)


def inside(tube, shape, cert, rng, runs=20000, far=40):
    """Real sequences against the certificate, in every cell and every k steps: a mistake of the code would show here. At most 1."""
    net, d, j, k, shape = tube.net, tube.d, tube.j, tube.k, np.array(shape)
    x, worst = pasts((runs, j + far * k), rng), 0.
    C = np.vstack([np.linalg.inv(cert["B"]), net[0]])
    h, z = np.tile(net[-1], (runs, 1)), np.zeros((runs, d))
    old = [z]
    for t in range(x.shape[1]):
        h, z = play1(net, h, x[:, t]), (H.features(z, x[:, t]) @ tube.law)[:, :d]
        old.append(z)
        if t + 1 >= j and (t + 1 - j) % k == 0:
            tube.z, tube.x = old[t + 1 - j], x[:, t + 1 - j:t + 1]
            number, e = tube.cell(shape)
            assert cert["on"][number].all()
            q = abs((h - cert["a"][number] - np.einsum("cia,ca->ci", cert["A"][number], e)) @ C.T) / cert["r"][number]
            worst = max(worst, float(q.max()))
    return worst


def far_from(net, law, rng, runs=200000, long=30):
    """The largest distance found between network and program, and the sequence: over the limit, the program is refuted."""
    x = pasts((runs, long), rng)
    e = abs(H.run_alone(np.array(law, float), x)[1] - D.answers(net, x))
    i, t = np.unravel_index(e.argmax(), e.shape)
    return float(e.max()), x[i, :t + 1]


PLANS = [(2, 2, 4, 16), (2, 3, 4, 16), (3, 2, 4, 16), (3, 3, 4, 16), (2, 2, 4, 32), (2, 4, 2, 16), (4, 2, 4, 16)]      # j, k, cells of the inputs in the middle, cells of the newest input


def attempt(net, law, seconds=600., most=2 ** 23, say=None):
    """Several ways to cut, from cheap to dear, until one proves the program."""
    t0, tried = time.perf_counter(), []
    for j, k, loose, newest in PLANS:
        tube = Tube(net, law, j, k)
        middle = loose ** max(k - j, 0)
        path = tube.path(most // middle, top=newest)
        for level in (2 ** 16, 2 ** 19, most):                          # from cheap to dear
            shape = [p for p, _ in path if tube.work(p) * middle <= level][-1]
            if tried and tried[-1]["shape"] == shape and (tried[-1]["j"], tried[-1]["k"]) == (j, k):
                continue
            left_time = seconds - (time.perf_counter() - t0)
            if left_time < 5:
                return dict(proved=False, tried=tried), None
            out, cert = tube.prove(shape, 4, loose, seconds=min(left_time, seconds / 3), say=say)
            tried.append({q: out[q] for q in ("shape", "j", "k", "closed", "why", "output", "grows", "turns", "seconds")})
            if out["proved"]:
                return out | dict(tried=tried), (tube, shape, cert)
    return dict(proved=False, tried=tried), None


def both(net, seed=0, seconds=600., say=None):
    """Search and proof, one after the other: the program is not given."""
    t0 = time.perf_counter()
    law, words = program(net, seed)
    out = dict(found=law is not None, program=words, law=law, search=round(time.perf_counter() - t0, 1))
    if law is None:
        return out
    out["largest_seen"] = far_from(net, law, np.random.default_rng(1))[0]
    if out["largest_seen"] > EPS:
        return out | dict(answer="refuted")
    got, cert = attempt(net, law, seconds, say=say)
    out |= dict(answer="proved" if got["proved"] else "not known") | got
    if cert:
        tube, shape, c = cert
        out["inside"] = inside(tube, shape, c, np.random.default_rng(2))
        law = np.array(law, float)
        out["wrong"] = []
        for name, change in (("output x 1.25", 1.25), ("output x -1", -1.)):    # the same verifier and the same cells: it must not accept them
            bad = law.copy()
            bad[:, -1] *= change
            tube.law = bad
            w, _ = tube.prove(shape, 1, seconds=60)
            e, x = far_from(net, bad, np.random.default_rng(3))
            out["wrong"].append(dict(name=name, accepted=w["proved"], really_wrong=e > EPS, error=e, sequence=x.tolist()[-6:]))
    return out


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    if "law" in job:
        net = D.load(job["file"], job["task"], job["seed"])
        tube = Tube(net, job["law"], job["j"], job["k"])
        out, cert = tube.prove(job["shape"], job.get("leaves", 4), job.get("loose", 4), seconds=job.get("seconds", 300.), say=lambda s: print(s, flush=True))
        print(json.dumps(out | (dict(inside=inside(tube, job["shape"], cert, np.random.default_rng(2))) if out["closed"] else {})), flush=True)
    else:
        rows = [r for r in json.loads((D.RESULTS / f"{job['file']}.json").read_text(encoding="utf8")) if r["task"] in job.get("tasks", [r["task"]]) and r["seed"] in job.get("seeds", [r["seed"]])]
        for r in rows:
            t0 = time.perf_counter()
            out = both(D.arrays(r["net"]), r["seed"], job.get("seconds", 600.), say=(lambda s: print(s, flush=True)) if job.get("say") else None)
            print(json.dumps(dict(task=r["task"], seed=r["seed"], trained=r["error"]) | out | dict(total=round(time.perf_counter() - t0, 1))), flush=True)
