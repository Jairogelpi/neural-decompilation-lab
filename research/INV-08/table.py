"""The rival: a table of n-grams with backoff, contexts of up to 5 letters, cut to a number of numbers. It keeps the entries that matter most: count * log(p / what the shorter context says), three times, each time with the table that was left."""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parent / "INV-04"))
import text  # noqa: E402
K, MOST, OFF = text.K, 5, .5
class Table:
    def __init__(s, v, floor=6):
        v = v.astype(np.int64); s.first = (np.bincount(v, minlength=K) + .5) / (len(v) + .5 * K); s.entries = []; low = None
        for n in range(1, MOST + 1):                                          # code of context and letter; an absolute discount, and what is taken out goes to the shorter context
            c = np.zeros(len(v) - n, np.int64)
            for j in range(n + 1): c = c * K + v[j:len(v) - n + j]
            e, k = np.unique(c, return_counts=True); ctx = e // K; start = np.flatnonzero(np.r_[True, ctx[1:] != ctx[:-1]]); tot = np.add.reduceat(k, start); kinds = np.diff(np.r_[start, len(ctx)]); size = np.repeat(tot, kinds); many = np.repeat(kinds, kinds)
            back = s.first[e % K] if low is None else low[1][np.searchsorted(low[0], e % K ** n)]; p = (k - OFF) / size + OFF * many / size * back; low = e, p; ok = k >= floor; s.entries.append((ctx[ok], e[ok] % K, k[ok], p[ok]))
    def cut(s, numbers, times=3):
        s.kept = {}; order = np.concatenate([np.full(len(e[0]), n + 1) for n, e in enumerate(s.entries)]); ctx, x, k, p = (np.concatenate([e[j] for e in s.entries]) for j in range(4))
        if len(k) > 400000:                                                   # those that can matter: the largest counts times how far from the letter alone
            i = np.argsort(-k * abs(np.log(p / s.first[x])))[:400000]; order, ctx, x, k, p = order[i], ctx[i], x[i], k[i], p[i]
        for _ in range(times):
            where = {}; rows = [s.first]; inv = []
            for o, c in zip(order.tolist(), ctx.tolist()):
                q = s.near(o - 1, c % K ** (o - 1)); q = q if q in s.kept else None
                if q not in where: where[q] = len(rows); rows.append(s.first if q is None else s.kept[q])
                inv.append(where[q])
            gain = k * np.log(p / np.array(rows)[inv, x]); i = np.argsort(-abs(gain)); key = order[i] * K ** (MOST + 1) + ctx[i]; new = np.zeros(len(i), int); new[np.unique(key, return_index=True)[1]] = 1; n = int(np.searchsorted(np.cumsum(1 + new) + K, numbers, side="right")); s.fill(order[i[:n]], ctx[i[:n]], x[i[:n]], p[i[:n]])
        s.numbers = int(n + new[:n].sum() + K); return s
    def near(s, n, c):
        while n and (n, c) not in s.kept: n -= 1; c %= K ** n
        return n, c
    def fill(s, order, ctx, x, p):
        s.kept = {}; by = {}
        for o, c, a, q in zip(order.tolist(), ctx.tolist(), x.tolist(), p.tolist()): by.setdefault((o, c), []).append((a, q))
        for (o, c), l in sorted(by.items()):
            low = s.kept.get(s.near(o - 1, c % K ** (o - 1)), s.first); a = np.array([q[0] for q in l]); q = np.array([q[1] for q in l]); rest = max(1 - low[a].sum(), 1e-9); d = low * max(1 - q.sum(), 1e-9) / rest; d[a] = q; s.kept[o, c] = d / d.sum()
    def loss(s, v, most=400 * 512):
        v = v[:most + 1].astype(int).tolist(); tot = 0.
        for t in range(1, len(v)):
            n = min(t, MOST); c = 0
            for a in v[t - n:t]: c = c * K + a
            tot -= np.log(s.kept.get(s.near(n, c), s.first)[v[t]])
        return tot / (len(v) - 1)
if __name__ == "__main__":
    tr, va, te = text.data(); t = time.time(); T = Table(tr); r = []
    for n in map(int, sys.argv[1:]): T.cut(n); r.append(dict(numbers=T.numbers, contexts=len(T.kept), test=T.loss(te), seconds=time.time() - t)); print(r[-1], flush=True)
    (HERE / "results/table.json").write_text(json.dumps(r, indent=1))
