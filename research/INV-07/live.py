"""The copy that says how far it can be from the network while it reads, without the network. Each number of the copy has a form: |network - (c + g . xi)| <= r, the same unknown xi in [-1, 1] for all the nodes.
With the signs in g, errors that cancel do cancel. The rules are those of theory/Theory/Live.lean; here with floats, and U for what they round. Lean does the same sums with whole numbers."""
import math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "INV-06"))
from nets import LOOK, LIN, MUL, RELU, TANH, SIG, MIX, CELL, MEAN, NORM, numbers  # noqa: E402
U = 2. ** -40
def grow(a, m): return a if len(a) == m else np.append(a, np.zeros(m - len(a)))
def add(a, b, w=1.): m = max(len(a), len(b)); return grow(a, m) + w * grow(b, m)
class Live:
    """N: the operations of the network. C: the copy (`nets.Copy`). Of N it only takes which operations lost nothing, as Lean does; in the others a number can be wrong by half a unit of the last digit. keep: how many of the last steps have unknowns of their own. mint: also one unknown for each sum."""
    def __init__(s, N, C, keep=32, mint=False, chip=0.):
        P = C.net; s.P, s.keep, s.mint, s.chip = P, keep, mint, chip; s.h = [.5 * 10. ** -C.k * (1 + 1e-9) * any((a != b).any() for a, b in zip(numbers(o), numbers(p))) for o, p in zip(N.ops, P.ops)]
        s.c, s.g, s.r = np.zeros(P.m), [np.zeros(0)] * P.m, np.zeros(P.m); s.unknowns = 0; s.hint = None
    def step(s, x):
        P, n0 = s.P, s.P.m; n = n0 + len(P.ops); c, r, mag = np.zeros(n), np.zeros(n), np.zeros(n); g = [*s.g, *[None] * len(P.ops)]; c[:n0], r[:n0] = s.c, s.r; G = None
        for i in range(n0): mag[i] = abs(g[i]).sum() + r[i]
        def sig(i, k=1.): t = 1 / (1 + math.exp(-k * c[i])); q = k * t * (1 - t); return t, q * g[i], q * r[i] + (k * mag[i]) ** 2 / 20
        def mul(a, b): return a[0] * b[0], add(a[0] * b[1], a[1], b[0]), abs(a[0]) * b[2] + abs(b[0]) * a[2] + (abs(a[1]).sum() + a[2]) * (abs(b[1]).sum() + b[2])
        def form(i): return c[i], g[i], r[i]
        def plus(a, b, z=1.): return a[0] + z * b[0], add(a[1], b[1], z), a[2] + b[2]
        def weigh(w, j):
            k = [len(g[q]) for q in j]; m = max(k, default=0); out = np.zeros(m)
            if len(j) and min(k) == m: return w @ stack(j)
            for a, q in zip(w, j): out[:len(g[q])] += a * g[q]
            return out
        memo = {}
        def stack(j):
            k = j.tobytes()
            if k not in memo: memo.clear(); memo[k] = np.array([g[q] for q in j])
            return memo[k]
        for i, (op, h) in enumerate(zip(P.ops, s.h)):
            n, t = n0 + i, op[0]
            if t == LOOK: f = op[2][x[op[1]]], np.zeros(0), h
            elif t == LIN: j = op[1]; f = op[2] @ c[j] + op[3], weigh(op[2], j), abs(op[2]) @ r[j] + h * ((abs(c[j]) + mag[j]).sum() + 1)
            elif t == MUL: f = mul(form(op[1]), form(op[2]))
            elif t == SIG: f = sig(op[1])
            elif t == TANH: a = sig(op[1], 2.); f = 2 * a[0] - 1, 2 * a[1], 2 * a[2]
            elif t == MIX: d = form(op[3]); f = plus(mul(sig(op[1]), plus(form(op[2]), d, -1.)), d)
            elif t == CELL: f = plus(mul(sig(op[1]), form(op[3])), mul(sig(op[2]), form(op[4])))
            elif t == RELU: f = form(op[1]) if c[op[1]] >= mag[op[1]] else (0., np.zeros(0), 0.) if c[op[1]] <= -mag[op[1]] else (max(c[op[1]], 0.), np.zeros(0), mag[op[1]])
            elif t == MEAN:
                a, u = op[1], op[2]; p = np.exp(c[a] - c[a].max()); p /= p.sum(); m = p @ c[u]; v = p * (c[u] - m); d, e = min(mag[a].max(), 50.), mag[u].max(); al = math.expm1(d) - d
                f = m, add(weigh(p, u), weigh(v, a)), p @ r[u] + abs(v) @ r[a] + 2 * d * e + (al * (2 + 2 * d) + 2 * d * d) * math.exp(d) * (abs(v).sum() + e)
            elif t == NORM:
                a, k = op[1], op[2]; z = math.sqrt(op[3] + (c[a] ** 2).mean()); M = mag[a].max(); W = abs(c[k]) / z; y = c[a] / len(a) * c[k] / z ** 3
                if M > z / 2: f = c[k] / z, np.zeros(0), (mag[k] + W * M) / math.sqrt(op[3])
                else: f = c[k] / z, add(g[k] / z, weigh(y, a), -1.), r[k] / z + abs(y) @ r[a] + (W * M * M / (2 * (z - M)) + W * M * M / z + mag[k] * M / z) / (z - M)
            else: raise ValueError(t)
            c[n], g[n], r[n] = f[0], f[1], f[2] + s.chip + U * (len(f[1]) + 2)
            if s.mint and t == LIN and h > 0: g[n] = np.append(grow(g[n], s.unknowns), r[n]); r[n] = 0.; s.unknowns += 1
            mag[n] = abs(g[n]).sum() + r[n]
        if P.m:
            s.hint = None; k = P.next; m = max(len(g[q]) for q in k); s.c, s.r = c[k], np.zeros(P.m); s.g = np.hstack([np.array([grow(g[q], m) for q in k]), np.diag(r[k])])
            if s.g.shape[1] > (s.keep + max(1, s.keep // 4)) * P.m: s.recast(s.keep * P.m)
            s.g = list(s.g)
        return c[P.out], mag[P.out]
    def recast(s, keep):
        """The oldest unknowns become as many as there are numbers in the memory, a little larger: axes along the largest errors. The others stay."""
        old, new = s.g[:, :-keep], s.g[:, -keep:]; q, _ = np.linalg.qr(old[:, np.argsort(-(old ** 2).sum(0))]); C = q.T @ old; d = abs(C).sum(1); s.r = abs(old - q @ C).sum(1) + U; s.g = np.hstack([q * d, new]); s.hint = (C / np.maximum(d, 1e-300)[:, None], q * d)
