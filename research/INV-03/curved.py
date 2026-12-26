"""INV-03 (theory/UNIVERSAL.md): n steps of any of the four kinds with sets that keep the products of two inputs.
A set is v + P e +- err, every e in [-1, 1]: first the S places that can be cut, then one e for each product of two of the first `act` places, then the errors. In `gates.py` a product is an error, and nothing can cancel it: with memories of gates the doubt was up to 600 times the real one.
The square of a place is between 0 and 1, so its e is 2 square - 1."""
import numba as nb
import numpy as np

ROUND, FAR = 1e-12, 4                                                   # FAR: the last inputs that have products in a nest


@nb.njit(cache=True)
def line(W, X, b, h, G, rho, used, mid, half, at):
    v, P, err = X * mid + b, np.zeros((len(b), G.shape[1])), ROUND * (np.abs(X * mid) + np.abs(X * half) + np.abs(b))
    size = np.abs(h) + rho
    for q in range(len(h)):
        for g in range(used):
            size[q] += abs(G[q, g])
    for u in range(len(b)):
        for q in range(len(h)):
            c = W[u, q]
            if c:
                v[u] += c * h[q]
                for g in range(used):
                    P[u, g] += c * G[q, g]
                err[u] += abs(c) * (rho[q] + ROUND * size[q])
        P[u, at] += X[u] * half
    return v, P, err


@nb.njit(cache=True)
def size(p, used):
    a = 0.
    for g in range(used):
        a += abs(p[g])
    return a


@nb.njit(cache=True)
def blame(p, w, share, much):
    """Which part of a new error comes from each place that can be cut."""
    if w > 0:
        for g in range(share.shape[0]):
            share[g] += abs(p[g]) * (much / w)


@nb.njit(cache=True)
def pairs(p, q, k, act, S, y):
    """Adds k times the product of the first `act` places of p and q to y; returns what goes to its centre."""
    g, middle = S, 0.
    for i in range(act):
        half = k * p[i] * q[i] / 2
        middle += half
        y[g] += half
        g += 1
        for j in range(i + 1, act):
            y[g] += k * (p[i] * q[j] + p[j] * q[i])
            g += 1
    return middle


@nb.njit(cache=True)
def third(lo, hi):
    """The largest third derivative of tanh in [lo, hi]."""
    a, b = np.tanh(lo) ** 2, np.tanh(hi) ** 2
    if lo <= 0 <= hi:
        return 2.
    top = max(2 * (1 - a) * abs(1 - 3 * a), 2 * (1 - b) * abs(1 - 3 * b))
    return max(top, 2 / 3) if min(a, b) <= 2 / 3 + 1e-9 and max(a, b) >= 2 / 3 - 1e-9 else top


@nb.njit(cache=True)
def bend(v, P, err, used, kind, act, S, who):
    """0 relu, 1 tanh, 2 logistic, of each unit, in place: between two parallel lines, or two parallel parabolas if they are nearer."""
    for u in range(len(v)):
        p = P[u]
        w = size(p, used) * (1 + ROUND) + err[u] + 1e-15
        if kind == 0:
            low, high = v[u] - w, v[u] + w
            if high <= 0:
                v[u], err[u] = 0., 0.
                p[:] = 0.
                continue
            if low >= 0:
                continue
            s = high / (high - low)
            e = max(-s * low, (1 - s) * high) / 2
            blame(p, w, who[used + u], 1.)
            v[u] = s * v[u] + e
            p[:used] *= s
            p[used + u] = e
            err[u] = s * err[u] + 4 * ROUND * (abs(v[u]) + w)
            continue
        z = 2. if kind == 2 else 1.                                      # logistic(v) = (1 + tanh(v / 2)) / 2
        x, r = v[u] / z, w / z
        lo, hi = x - r, x + r
        fl, fh = np.tanh(lo), np.tanh(hi)
        s = min(max((fh - fl) / (hi - lo), 0.), 1.) if r > 1e-7 else 1 - np.tanh(x) ** 2
        a, c = fl - s * lo, fh - s * hi
        top, low = max(a, c), min(a, c)
        t = np.sqrt(1 - s)
        if t < 1:
            at = np.arctanh(t)
            for q in (-at, at):
                if lo <= q <= hi:
                    y = np.tanh(q) - s * q
                    top, low = max(top, y), min(low, y)
        if r <= 1e-7:
            top, low = top + 2 * r, low - 2 * r
        e, middle, bow = (top - low) / 2, (top + low) / 2 + s * x, 0.
        known = size(p, act) / z
        if known > 1e-5:
            d = np.sqrt(3.) / 2 * r                                       # the parabola through three points: the remainder is at most f''' r^3 / 24
            up, down, here = np.tanh(x + d), np.tanh(x - d), np.tanh(x)
            curve = (up + down - 2 * here) / (2 * d * d)
            rest = r - known
            other = third(lo, hi) * r ** 3 / 24 + abs(curve) * rest * (2 * known + rest)
            if other < .8 * e:
                s, e, middle, bow = (up - down) / (2 * d), other, here, curve
        scale = .5 if kind == 2 else 1.
        e = e * scale + 8 * ROUND * (1 + abs(x) + r)
        blame(p, w, who[used + u], 1.)
        more = np.zeros(S + act * (act + 1) // 2)
        extra = pairs(p, p, bow * scale / (z * z), act, S, more) if bow else 0.
        v[u] = (.5 if kind == 2 else 0.) + scale * middle + extra
        p[:used] *= s * scale / z
        if bow:
            p[S:len(more)] += more[S:]
        p[used + u] = e
        err[u] *= s * scale / z
    return used + len(v)


@nb.njit(cache=True)
def times(v, P, e, w, Q, f, used, act, S, who):
    """The product of two sets."""
    n = len(v)
    y, Y, err = v * w, np.zeros(P.shape), np.zeros(n)
    for u in range(n):
        a, b, a1, b1 = size(P[u], used) + e[u], size(Q[u], used) + f[u], size(P[u], act), size(Q[u], act)
        for g in range(used):
            Y[u, g] = v[u] * Q[u, g] + w[u] * P[u, g]
        y[u] += pairs(P[u], Q[u], 1., act, S, Y[u])
        t = max(a * b - a1 * b1, 0.) + 8 * ROUND * (1 + (abs(v[u]) + a) * (abs(w[u]) + b))
        Y[u, used + u] = t
        err[u] = e[u] * abs(w[u]) + f[u] * abs(v[u])
        blame(P[u], a, who[used + u], .5)
        blame(Q[u], b, who[used + u], .5)
    return y, Y, err, used + n


@nb.njit(cache=True)
def step(net, h, G, rho, used, mid, half, at, act, S, who):
    """One step. Returns the new memory and how many places are used."""
    W, X, b, V, c0, _, _, _, kind = net
    m = len(h)
    if kind < 2:
        v, P, e = line(W, X, b, h, G, rho, used, mid, half, at)
        used = bend(v, P, e, used, kind, act, S, who) if kind else relu(v, P, e, used, act, S, who)
        y, Y, f = line(V, np.zeros(m), c0, v, P, e, used, 0., 0., 0)
        return y, Y, f, used
    if kind == 2:
        v, P, e = line(W[:2 * m], X[:2 * m], b[:2 * m], h, G, rho, used, mid, half, at)
        used = bend(v, P, e, used, 2, act, S, who)
        y, Y, f, used = times(v[:m], P[:m], e[:m], h, G, rho, used, act, S, who)
        y, Y, f = line(W[2 * m:], X[2 * m:], b[2 * m:], y, Y, f, used, mid, half, at)
        used = bend(y, Y, f, used, 1, act, S, who)
        t, T, g, used = times(v[m:], P[m:], e[m:], h - y, G - Y, rho + f + ROUND * (np.abs(h) + np.abs(y) + 1), used, act, S, who)
        return y + t, Y + T, f + g + ROUND * (np.abs(y) + np.abs(t) + 1), used
    n = m // 2
    v, P, e = line(W, X, b, h, G, rho, used, mid, half, at)
    used = bend(v[:3 * n], P[:3 * n], e[:3 * n], used, 2, act, S, who)
    used = bend(v[3 * n:], P[3 * n:], e[3 * n:], used, 1, act, S, who)
    a, A, ea, used = times(v[:n], P[:n], e[:n], h[n:], G[n:], rho[n:], used, act, S, who)
    y, Y, f, used = times(v[n:2 * n], P[n:2 * n], e[n:2 * n], v[3 * n:], P[3 * n:], e[3 * n:], used, act, S, who)
    a, A, ea = a + y, A + Y, ea + f + ROUND * (np.abs(a) + np.abs(y) + 1)
    z, Z, ez = a.copy(), A.copy(), ea.copy()
    used = bend(z, Z, ez, used, 1, act, S, who)
    y, Y, f, used = times(v[2 * n:3 * n], P[2 * n:3 * n], e[2 * n:3 * n], z, Z, ez, used, act, S, who)
    return np.append(y, a), np.vstack((Y, A)), np.append(f, ea), used


@nb.njit(cache=True)
def relu(v, P, e, used, act, S, who):
    bend(v, P, e, used, 0, act, S, who)
    return used + len(v)


@nb.njit(cache=True)
def known_part(x, X, sign, box, mid, half, n, t, act, S):
    """Adds to x + X e, in place, what a nest says of the memories after the new input t: its centre, a straight function of the last inputs, and the products of the last four. The inputs: the n new ones as they come, then the old ones, the last first. t = -1: before the new ones."""
    c, A, P, B, r = box
    x += sign * c
    for lag in range(A.shape[1]):
        j = t - lag if lag <= t else n + lag - t - 1
        x += sign * A[:, lag] * mid[j]
        if half[j]:
            X[:, j] += sign * A[:, lag] * half[j]
    g = 0
    for l1 in range(FAR):
        j1 = t - l1 if l1 <= t else n + l1 - t - 1
        for l2 in range(l1, FAR):
            j2 = t - l2 if l2 <= t else n + l2 - t - 1
            v, g = sign * P[:, g], g + 1
            x += v * mid[j1] * mid[j2]
            if half[j1]:
                X[:, j1] += v * half[j1] * mid[j2]
            if half[j2]:
                X[:, j2] += v * half[j2] * mid[j1]
            both = half[j1] * half[j2]
            if both:
                i, j = min(j1, j2), max(j1, j2)
                at = S + i * act - i * (i - 1) // 2 + j - i
                if i == j:
                    x += v * both / 2
                    X[:, at] += v * both / 2
                else:
                    X[:, at] += v * both


@nb.njit(cache=True)
def rests(h, G, rho, used, box, mid, half, n, t, act, S):
    """What is left of the memories after the new input t, in the directions of the box of a nest, without its known part: centre, places, rounding."""
    c, A, P, B, r = box
    big = np.abs(h).max() + 10
    h, G = h.copy(), G.copy()
    known_part(h, G, -1., box, mid, half, n, t, act, S)
    m = len(c)
    a, Q, e = np.zeros(m), np.zeros(G.shape), np.zeros(m)
    for i in range(m):
        for q in range(m):
            if B[q, i]:
                a[i] += B[q, i] * h[q]
                e[i] += abs(B[q, i]) * (rho[q] + ROUND * big)
                for g in range(used):
                    Q[i, g] += B[q, i] * G[q, g]
    return a, Q, e


@nb.njit(cache=True)
def hold(h, G, rho, used, box, mid, half, n, t, loose, act, S, who):
    """The network is in a nest that is already proved, at every moment: where the set is `loose` times wider than the nest, the nest takes its place. Not at once: a set that is a little wider still knows where it comes from, and can shrink later."""
    c, A, P, B, r = box
    m = len(c)
    a, Q, e = rests(h, G, rho, used, box, mid, half, n, t, act, S)
    wide = np.zeros(m, np.bool_)
    for i in range(m):
        wide[i] = size(Q[i], used) + e[i] > loose * r[i]
    if not wide.any():
        return h, G, rho, used
    for i in range(m):
        if wide[i]:
            blame(Q[i], size(Q[i], used), who[used + i], 1.)
            a[i], e[i] = 0., 1e-10 * r[i]
            Q[i] = 0.
            Q[i, used + i] = r[i]
    x, X, err = np.zeros(m), np.zeros(G.shape), np.zeros(m)
    known_part(x, X, 1., box, mid, half, n, t, act, S)
    for q in range(m):
        for i in range(m):
            if B[q, i]:
                x[q] += B[q, i] * a[i]
                err[q] += abs(B[q, i]) * (e[i] + ROUND * (10 + abs(a[i]) + r[i]))
                for g in range(used + m):
                    X[q, g] += B[q, i] * Q[i, g]
    return x, X, err, used + m


@nb.njit(cache=True)
def follow(net, h0, G0, S, mid, half, act, n, known, loose):
    """The n first inputs of mid + half e after the memories h0 + G0 e (the places of G0: the n inputs, what is in the memories, S in all; then the products), in the nest `known` at every moment: the memory at the end as a set, its output as a set, and for each error what part of it comes from each place."""
    kind, m = net[8], len(h0)
    units = len(net[2])
    each = m + (units if kind < 2 else 5 * m if kind == 2 else 9 * m // 2 + units)
    used = S + act * (act + 1) // 2
    h, G, rho, who = h0.copy(), np.zeros((m, used + n * each)), 1e-12 * (np.abs(h0) + 1), np.zeros((used + n * each, S))
    G[:, :G0.shape[1]] = G0
    for t in range(n):
        h, G, rho, used = step(net, h, G, rho, used, mid[t], half[t], t, act, S, who)
        if loose < np.inf:
            h, G, rho, used = hold(h, G, rho, used, known, mid, half, n, t, loose, act, S, who)
    y, Y, e = line(net[5].reshape(1, -1).copy(), np.zeros(1), np.full(1, net[6]), h, G, rho, used, 0., 0., 0)
    return h, G, rho, y[0], Y[0], e[0], who


@nb.njit(cache=True)
def cause(V, who, act, S, cuts, bent):
    """How much of the size of V would go if each of the first `cuts` places were cut: errors go down more than straight parts. bent: the straight parts and products count too."""
    score = np.zeros(cuts)
    first = S + act * (act + 1) // 2
    for k in range(first, len(V)):
        if V[k]:
            for g in range(cuts):
                score[g] += 1.5 * abs(V[k]) * who[k, g]
    if bent:
        for g in range(cuts):
            score[g] += abs(V[g])
        k = S
        for i in range(act):
            for j in range(i, act):
                score[i] += abs(V[k])
                score[j] += abs(V[k])
                k += 1
    return score


def value(Y, S, act, e):
    """What the known part of a set adds at the places e."""
    act = min(act, S)
    i, j = np.triu_indices(act)
    return Y[:S] @ e + Y[S:S + len(i)] @ np.where(i == j, 2 * e[i] * e[j] - 1, e[i] * e[j])
