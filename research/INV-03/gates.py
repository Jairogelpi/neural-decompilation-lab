"""INV-03 (theory/UNIVERSAL.md): one step of a network of any of four kinds, with numbers and with sets. tube.py proves with it.
net = (W, X, b, V, c, r, d, u, kind): W, X, b give what each unit gets from the memory and the input, u is the first memory, the output is r h + d.
kind 0: h' = V relu(W h + X x + b) + c;  1: the same with tanh;  2: GRU, rows of W = reset, keep, new;  3: LSTM, memory (h, c), rows = forget, in, out, new."""
import numba as nb
import numpy as np

KINDS = ["relu", "tanh", "gru", "lstm"]
ROUND = 1e-12


def full(net):
    return tuple(net) if len(net) == 9 else tuple(net) + (0,)


def play1(net, h, x):
    W, X, b, V, c0, _, _, _, kind = full(net)
    s = lambda v: 1 / (1 + np.exp(-v))
    if kind < 2:
        v = h @ W.T + x[:, None] * X + b
        return (np.tanh(v) if kind else np.maximum(v, 0)) @ V.T + c0
    if kind == 2:
        n = h.shape[1]
        v = h @ W[:2 * n].T + x[:, None] * X[:2 * n] + b[:2 * n]
        reset, keep = s(v[:, :n]), s(v[:, n:])
        new = np.tanh((reset * h) @ W[2 * n:].T + x[:, None] * X[2 * n:] + b[2 * n:])
        return new + keep * (h - new)
    n = h.shape[1] // 2
    v = h @ W.T + x[:, None] * X + b
    cell = s(v[:, :n]) * h[:, n:] + s(v[:, n:2 * n]) * np.tanh(v[:, 3 * n:])
    return np.column_stack([s(v[:, 2 * n:3 * n]) * np.tanh(cell), cell])


@nb.njit(cache=True)
def line(W, X, b, h, G, rho, used, mid, half, at):
    v, P, err = X * mid + b, np.zeros((len(b), G.shape[1])), ROUND * (np.abs(X) + np.abs(b))
    for u in range(len(b)):
        for q in range(len(h)):
            c, t = W[u, q], abs(h[q])
            if c:
                v[u] += c * h[q]
                for g in range(used):
                    P[u, g] += c * G[q, g]
                    t += abs(G[q, g])
                err[u] += abs(c) * (rho[q] + ROUND * (t + rho[q]))
        P[u, at] += X[u] * half
    return v, P, err


@nb.njit(cache=True)
def share(P, w, e, score):
    """How much of a doubt of size e comes from each place."""
    for g in range(len(score)):
        score[g] += abs(P[g]) * (e / w)


@nb.njit(cache=True)
def squash(v, P, err, used, soft, score):
    """tanh, or the logistic function if soft, between two parallel lines; in place."""
    for u in range(len(v)):
        w = 0.
        for g in range(used):
            w += abs(P[u, g])
        w = w * (1 + ROUND) + err[u]
        z = 2. if soft else 1.                                            # logistic(v) = (1 + tanh(v / 2)) / 2
        lo, hi = (v[u] - w) / z, (v[u] + w) / z
        fl, fh = np.tanh(lo), np.tanh(hi)
        s = (fh - fl) / (hi - lo) if hi - lo > 1e-7 else 1 - np.tanh(v[u] / z) ** 2
        s = min(max(s, 0.), 1.)
        a, c = fl - s * lo, fh - s * hi
        top, low = max(a, c), min(a, c)
        t = np.sqrt(1 - s)
        if t < 1:
            p = np.arctanh(t)
            for q in (-p, p):
                if lo <= q <= hi:
                    y = np.tanh(q) - s * q
                    top, low = max(top, y), min(low, y)
        if hi - lo <= 1e-7:
            top, low = top + (hi - lo), low - (hi - lo)
        e, middle = (top - low) / 2 + 4 * ROUND * (1 + abs(lo) + abs(hi)), (top + low) / 2
        s /= z
        if soft:
            s, e, middle = s / 2, e / 2, (1 + middle) / 2
        old = used + u
        if w > 0:
            share(P[u], w, e, score)
        v[u] = s * v[u] + middle
        for g in range(used):
            P[u, g] *= s
        P[u, old] = e
        err[u] = s * err[u] + ROUND * (1 + abs(v[u]) + s * w)
    return used + len(v)


@nb.njit(cache=True)
def times(v, P, e, w, Q, f, used, score):
    """The product of two sets, one symbol more for each."""
    n = len(v)
    y, Y, err = v * w, np.zeros(P.shape), np.zeros(n)
    for u in range(n):
        a, b, same, half = 0., 0., 0., 0.
        for g in range(used):
            a, b = a + abs(P[u, g]), b + abs(Q[u, g])
            t = P[u, g] * Q[u, g]
            same, half = same + abs(t), half + t / 2
            Y[u, g] = v[u] * Q[u, g] + w[u] * P[u, g]
        y[u] += half
        size = max(a * b - same, 0.) + same / 2                          # the square of a symbol is between 0 and 1
        Y[u, used + u] = size
        err[u] = e[u] * (abs(w[u]) + b + f[u]) + f[u] * (abs(v[u]) + a) + 4 * ROUND * (1 + (abs(v[u]) + a) * (abs(w[u]) + b))
        if size > 0:
            share(P[u], a, size / 2, score)
            share(Q[u], b, size / 2, score)
    return y, Y, err, used + n


@nb.njit(cache=True)
def gated(net, h, G, rho, used, mid, half, at, score):
    """The kinds with tanh. h, G and rho change in place."""
    W, X, b, V, c0, _, _, _, kind = net
    m, cap = len(h), G.shape[1]
    if kind == 1:
        v, P, e = line(W, X, b, h, G, rho, used, mid, half, at)
        used = squash(v, P, e, used, False, score)
        y, Y, f = line(V, np.zeros(m), c0, v, P, e, used, 0., 0., 0)
        h[:], G[:], rho[:] = y, Y, f
        return used
    if kind == 2:
        v, P, e = line(W[:2 * m], X[:2 * m], b[:2 * m], h, G, rho, used, mid, half, at)
        used = squash(v, P, e, used, True, score)
        y, Y, f, used = times(v[:m], P[:m], e[:m], h, G, rho, used, score)
        y, Y, f = line(W[2 * m:], X[2 * m:], b[2 * m:], y, Y, f, used, mid, half, at)
        used = squash(y, Y, f, used, False, score)
        t, T, g, used = times(v[m:], P[m:], e[m:], h - y, G - Y, rho + f + ROUND * (np.abs(h) + np.abs(y) + 1), used, score)
        h[:], G[:], rho[:] = y + t, Y + T, f + g + ROUND * (np.abs(y) + np.abs(t) + 1)
        return used
    n = m // 2
    v, P, e = line(W, X, b, h, G, rho, used, mid, half, at)
    used = squash(v[:3 * n], P[:3 * n], e[:3 * n], used, True, score)
    used = squash(v[3 * n:], P[3 * n:], e[3 * n:], used, False, score)
    a, A, ea, used = times(v[:n], P[:n], e[:n], h[n:], G[n:], rho[n:], used, score)
    y, Y, f, used = times(v[n:2 * n], P[n:2 * n], e[n:2 * n], v[3 * n:], P[3 * n:], e[3 * n:], used, score)
    a, A, ea = a + y, A + Y, ea + f + ROUND * (np.abs(a) + np.abs(y) + 1)
    h[n:], G[n:], rho[n:] = a, A, ea
    used = squash(a, A, ea, used, False, score)                           # a, A and ea are new arrays; the memory keeps its copy
    y, Y, f, used = times(v[2 * n:3 * n], P[2 * n:3 * n], e[2 * n:3 * n], a, A, ea, used, score)
    h[:n], G[:n], rho[:n] = y, Y, f
    return used


@nb.njit(cache=True)
def symbols(net):
    """New symbols that one step can add."""
    return len(net[2]) * (1 if net[8] < 2 else 2)


def limits(net):
    """The largest size that each number of the memory can ever have, for every input in [-1, 1] and every length, from the weights only. A relu has none."""
    W, X, b, V, c0, _, _, u, kind = full(net)
    n, first = len(u), np.abs(u)
    if kind == 0:
        return np.full(n, np.inf)
    if kind == 1:
        return np.maximum(first, np.abs(V).sum(1) + np.abs(c0)) * (1 + 1e-9)
    if kind == 2:                                                        # the new memory is between the old one and a tanh
        return np.maximum(first, 1.) * (1 + 1e-9)
    n //= 2                                                              # c' = forget c + in new, with forget under 1 because h, the input and what it gets from c are bounded
    if np.abs(W[:, n:]).max() > 0:
        return np.full(2 * n, np.inf)
    h = np.maximum(first[:n], 1.)
    s = lambda v: 1 / (1 + np.exp(-v))
    keep, enter = (s(np.abs(W[i:i + n, :n]) @ h + np.abs(X[i:i + n]) + b[i:i + n]) for i in (0, n))
    return np.concatenate([h, np.maximum(first[n:], enter / (1 - keep))]) * (1 + 1e-9)


def check(kind, rng, n=3, points=2000):
    """Random networks and boxes: real points must be inside the set of a step, with the symbols they came from."""
    m = 2 * n if kind == 3 else n
    rows = {0: 8, 1: 8, 2: 3 * n, 3: 4 * n}[kind]
    net = (rng.normal(size=(rows, m)), rng.normal(size=rows), rng.normal(size=rows), rng.normal(size=(m, rows)), rng.normal(size=m), rng.normal(size=m), 0., np.zeros(m), kind)
    k = m + 1
    G = np.zeros((m, k + symbols(net)))
    h, G[:, :m], rho = rng.normal(size=m), rng.normal(size=(m, m)) * rng.choice([.01, .1, .5]), np.zeros(m)
    e = np.clip(rng.uniform(-1.5, 1.5, (points, k)), -1, 1)
    real = play1(net, h + e[:, :m] @ G[:, :m].T, .2 + .3 * e[:, m])
    used = gated(net, h, G, rho, k, .2, .3, m, np.zeros(k))
    gap = abs(real - h - e @ G[:, :k].T) - rho - abs(G[:, k:used]).sum(1)
    return float(gap.max()), float((abs(real - h) / (abs(G).sum(1) + rho)).max())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for kind in (1, 2, 3):
        got = np.array([check(kind, rng) for _ in range(60)])
        print(KINDS[kind], "largest point outside (must be under 0):", got[:, 0].max(), "| how much of the set real points fill:", np.median(got[:, 1]).round(2))
        assert got[:, 0].max() <= 0
    for kind in (1, 2, 3):                                                # pushes to one side, that take the memory to its ends
        n = 3
        m, rows = (6, 12) if kind == 3 else (3, 3 if kind == 1 else 9)
        for _ in range(60):
            W = rng.normal(size=(rows, m)) * 2
            W[:, 3:] = 0
            net = (W, rng.normal(size=rows), rng.normal(size=rows), np.eye(m, rows), np.zeros(m), np.zeros(m), 0., rng.normal(size=m), kind)
            h, most = np.tile(net[7], (200, 1)), np.abs(net[7])
            push = rng.uniform(-2, 2, 200).clip(-1, 1)
            for _ in range(300):
                h = play1(net, h, np.where(rng.random(200) < .9, push, rng.uniform(-1, 1, 200)))
                most = np.maximum(most, np.abs(h).max(0))
            assert (most <= limits(net)).all()
    print("the limits of the memory hold")
