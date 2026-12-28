"""A rule: at each of the last places a letter that has to be there, or -1 for any letter. `Bound` says how much room is left to the next letter for every text of every length with those letters: more than 0, and the rule is right.
Layer 1 is c + P . xi, the same xi in [-1, 1] for all of layer 2, and r1, what is too small to be followed. Layer 2 is c2 + G . xi and a rest r2 for each unit; a unit of layer 2 only depends on itself and on layer 1, so nothing is lost there.
Floats, with TINY added to each rest. Not a proof in Lean."""
import numpy as np
TINY, ANY = 1e-9, -1
sig = lambda q: 1 / (1 + np.exp(-q))
def line(f, slope, lo, hi):
    """f is increasing, and its slope is least at one of the ends: f(q) is in s q + m ± d for every q between lo and hi."""
    a, b = f(lo), f(hi); s = np.minimum(slope(a), slope(b)); return s, (a + b - s * (lo + hi)) / 2, (b - a - s * (hi - lo)) / 2 + TINY, a, b
class Bound:
    def __init__(s, N, wide=1.5, small=1e-4, groups=8):
        """wide: the interval is taken when the line is more than `wide` times as large. small: unknowns under it go to the rest. groups: at most so many groups of 256 unknowns are followed, the largest."""
        s.wide, s.small, s.groups = wide, small, groups; (W, b), (W2, b2), (WO, bO) = N; m = s.m = len(b) // 2; K = s.K = W.shape[1] // 2; now, last = W[:, :K], np.hstack([W[:, K:], np.zeros((2 * m, 1))]) # the last column: no letter before
        q = now[:, :, None] + last[:, None, :] + b[:, None, None]; s.Z, s.F = np.tanh(q[:m]), sig(q[m:]); s.A, s.B, s.b2 = W2[:, :m], W2[:, m:], b2; s.U, s.V, s.bO = WO[:, :m], WO[:, m:], bO
        flat = s.Z.reshape(m, -1); s.one = np.minimum(flat.min(1), 0), np.maximum(flat.max(1), 0); c, r = (s.one[0] + s.one[1]) / 2, (s.one[1] - s.one[0]) / 2     # 0: the memory at the start of a text
        q, d = (s.A + s.B) @ c + b2, (abs(s.A) + abs(s.B)) @ r; s.two = np.minimum(np.tanh(q - d)[:m], 0), np.maximum(np.tanh(q + d)[:m], 0)
    def start(s):
        (a, b), (l, h), m = s.one, s.two, s.m; return ((a + b) / 2, ((b - a) / 2)[None], np.zeros(m)), ((l + h) / 2, np.zeros((m, 1, m)), (h - l) / 2, l, h)
    def first(s, st, now, last, begin):
        """Layer 1. A letter that is free is each one of the 96; before the first place there can also be none."""
        c, P, r = st
        if now != ANY and last != ANY: f, z = s.F[:, now, last], s.Z[:, now, last]; return f * c + (1 - f) * z, f * P, f * r + TINY
        i, j = slice(None) if now == ANY else slice(now, now + 1), slice(None if begin else s.K) if last == ANY else slice(last, last + 1); F, Z = s.F[:, i, j].reshape(s.m, -1), s.Z[:, i, j].reshape(s.m, -1); d = abs(P).sum(0) + r
        at = F * c[:, None] + (1 - F) * Z; f = (F.min(1) + F.max(1)) / 2; mid = (at.min(1) + at.max(1)) / 2; new = (abs(at - mid[:, None]) + abs(F - f[:, None]) * d[:, None]).max(1) + TINY
        lo, hi = (at - F * d[:, None]).min(1), (at + F * d[:, None]).max(1); cut = f * d + new > s.wide * (hi - lo) / 2; f = np.where(cut, 0, f)
        return np.where(cut, (lo + hi) / 2, mid), np.vstack([f * P, np.where(cut, (hi - lo) / 2 + TINY, new)]), f * r
    def tidy(s, one, two):
        """The unknowns that are small in all of layer 1 and layer 2 go to the rest."""
        c, P, r = one; c2, G, r2, lo, hi = two; size = P.sum(1) + abs(G).sum((0, 2)); size[-1] = np.inf; go = size < s.small * s.m
        if len(size) - go.sum() > s.groups: go |= size < np.sort(size)[-s.groups]
        if not go.any(): return one, two
        return (c, P[~go], r + P[go].sum(0)), (c2, G[:, ~go], r2 + abs(G[:, go]).sum((1, 2)), lo, hi)
    def second(s, st, old, new):
        c, G, r, lo, hi = st; (a, P, p), (b, Q, q) = new, old; m, k = s.m, len(P); Q = np.vstack([Q, np.zeros((k - len(Q), m))]); G = np.concatenate([G, np.zeros((m, k - G.shape[1], m))], 1)
        at = s.A @ a + s.B @ b + s.b2; D = s.A[:, None] * P + s.B[:, None] * Q; e = abs(s.A) @ p + abs(s.B) @ q + TINY; d = abs(D).sum((1, 2)) + e
        sz, mz, dz, zl, zh = line(np.tanh, lambda y: 1 - y * y, at[:m] - d[:m], at[:m] + d[:m]); sf, mf, df, fl, fh = line(sig, lambda y: y * (1 - y), at[m:] - d[m:], at[m:] + d[m:])
        f0, half = (fl + fh) / 2, (fh - fl) / 2; Gz = sz[:, None, None] * D[:m]; cz = sz * at[:m] + mz; rz = sz * e[:m] + dz; cf = sf * at[m:] + mf; rf = sf * e[m:] + df
        y0 = c - cz; dy = abs(G - Gz).sum((1, 2)) + r + rz; yl, yh = np.maximum(y0 - dy, lo - zh), np.minimum(y0 + dy, hi - zl); y0, dy = (yl + yh) / 2, (yh - yl) / 2   # h - z, between the line and the interval
        c1 = f0 * c + (1 - f0) * cz + y0 * (cf - f0); G1 = f0[:, None, None] * G + (1 - f0)[:, None, None] * Gz + (y0 * sf)[:, None, None] * D[m:]; r1 = f0 * r + (1 - f0) * rz + abs(y0) * rf + half * abs(dy) + TINY
        l1, h1 = np.minimum(fl * lo + (1 - fl) * zl, fh * lo + (1 - fh) * zl) - TINY, np.maximum(fl * hi + (1 - fl) * zh, fh * hi + (1 - fh) * zh) + TINY; R = abs(G1).sum((1, 2)) + r1
        cut = R > s.wide * (h1 - l1) / 2; c1, r1 = np.where(cut, (l1 + h1) / 2, c1), np.where(cut, (h1 - l1) / 2, r1); G1[cut] = 0; R = np.where(cut, r1, R); return c1, G1, r1, np.maximum(l1, c1 - R), np.minimum(h1, c1 + R)
    def read(s, x, states=None, begin=0):
        """The two layers after each place; `states`, if a longer part of the same rule was already read."""
        states = [s.start()] if states is None else states[:begin + 1]
        for t in range(begin, len(x)): one, two = states[-1]; new = s.first(one, int(x[t]), int(x[t - 1]) if t else ANY, t == 0); states.append(s.tidy(new, s.second(two, one, new)))
        return states
    def room(s, state, top):
        """The least that the logit of `top` is over any other, for every text with the rule."""
        (c, P, p), (d, G, r, *_) = state; u, v = s.U[top] - s.U, s.V[top] - s.V; e = (v @ G.reshape(s.m, -1)).reshape(s.K, *P.shape) + u[:, None] * P
        return float(np.delete(u @ c + v @ d + s.bO[top] - s.bO - abs(e).sum((1, 2)) - abs(u) @ p - abs(v) @ r - TINY, top).min())
def suffix(B, x, top):
    """The fewest last letters that are enough, all of them kept; None if not even all."""
    ok = lambda n: B.room(B.read(x[len(x) - n:])[-1], top) > 0
    if not ok(len(x)): return None
    a, b = 0, len(x)
    while b - a > 1: n = (a + b) // 2; a, b = (a, n) if ok(n) else (n, b)
    return b
def smallest(B, x, top, extra=(0, 8)):
    """From the last letters that are enough, and from some more, letters are made free: first those that cost the least room. The rule with fewest letters, and the length of the suffix."""
    n = suffix(B, x, top); best = None
    if n is None: return None, None
    for m in sorted({min(len(x), n + k) for k in extra}):
        rule = np.array(x[len(x) - m:], int); st = B.read(rule); cost = []
        for i in range(m): q = rule.copy(); q[i] = ANY; cost.append(B.room(B.read(q, st, i)[-1], top))
        for i in np.argsort(-np.array(cost), kind="stable"):
            if cost[i] <= 0: break
            q = rule.copy(); q[i] = ANY; new = B.read(q, st, i)
            if B.room(new[-1], top) > 0: rule, st = q, new
        rule = rule[np.flatnonzero(rule != ANY)[0]:] if (rule != ANY).any() else rule[:0]
        if B.room(B.read(rule)[-1], top) > 0 and (best is None or (rule != ANY).sum() < (best != ANY).sum()): best = rule
    return best, n
