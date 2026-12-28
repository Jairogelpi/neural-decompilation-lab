"""python read.py letters_0.json.pt qrnncheck out.json : how many units of a letter model of INV-05 are a constant and 3 terms, in the drive and in the gate, while the whole stays within .5 in every logit for every text.
Lean says the last yes (`Qrnn.sound_open`). Then, without proof, how many while the test loss goes up by .05 or less. The program that comes out is exact in the units that were not changed."""
import itertools, json, sys
from pathlib import Path
import numpy as np
for d in ("INV-04", "INV-05"): sys.path.insert(0, str(Path(__file__).resolve().parents[1] / d))
import qcert  # noqa: E402
TERMS, LIMIT, RISE = 3, .5, .05
def table(w, b, K, k=TERMS):
    """First layer: one letter now and one before. Each block is a constant but for k letters in all, the ones that leave the narrowest rest."""
    order = [np.argsort(w[:K]), np.argsort(w[K:])]; best = None
    for lo, hi, lo2, hi2 in itertools.product(range(k + 1), repeat=4):
        if lo + hi + lo2 + hi2 > k: continue
        rest = order[0][lo:K - hi], order[1][lo2:K - hi2]; v = w[:K][rest[0]], w[K:][rest[1]]; e = (np.ptp(v[0]) + np.ptp(v[1])) / 2
        if best is None or e < best[0]: best = e, rest, [(q.max() + q.min()) / 2 for q in v]
    out = w.copy(); out[best[1][0]] = best[2][0]; out[K + best[1][1]] = best[2][1]; return out, b
def largest(w, b, k=TERMS): out = np.zeros_like(w); i = np.argsort(-abs(w))[:k]; out[i] = w[i]; return out, b
def fast(N, P, m, K):
    """The bound of `checkOpen` with floats. inf if a gate can move by more than 1."""
    (W1, b1), (W2, b2), (WO, bO) = N; (V1, c1), (V2, c2), (VO, cO) = P; d = abs(W1 - V1); one = d[:, :K].max(1) + d[:, K:].max(1) + abs(b1 - c1)
    if one[m:].max() > 1: return np.inf
    E1 = one[:m] + 2 * (one[m:] + one[m:] ** 2); two = abs(V2) @ np.r_[E1, E1] + abs(W2 - V2).sum(1) + abs(b2 - c2)
    if two[m:].max() > 1: return np.inf
    E2 = two[:m] + 2 * (two[m:] + two[m:] ** 2); return float((abs(VO) @ np.r_[E1, E2] + abs(WO - VO).sum(1) + abs(bO - cO)).max())
def change(N, rows, units, m):
    P = [(W.copy(), b.copy()) for W, b in N]
    for u in units:
        L, i = divmod(int(u), m)
        for r in (i, m + i): P[L][0][r], P[L][1][r] = rows[L][r]
    return P
def most(good, n):
    lo, hi = 0, n                                                             # the longest beginning of the list that is good
    while lo < hi: c = (lo + hi + 1) // 2; lo, hi = (c, hi) if good(c) else (lo, c - 1)
    return lo
def proved(N, m, K):
    rows = [[table(w, b, K) for w, b in zip(*N[0])], [largest(w, b) for w, b in zip(*N[1])]]; cost = np.array([fast(N, change(N, rows, [u], m), m, K) for u in range(2 * m)]); order = np.argsort(cost, kind="stable")
    n = most(lambda c: fast(N, change(N, rows, order[:c], m), m, K) <= LIMIT, 2 * m); return n, order, rows, cost
def left_out(N, rows, m, K):
    """The weight that the best 3 terms leave out in each row: `Short.short_iff`, exact for the second layer, whose inputs are a box."""
    d = [np.array([abs(w - v) for w, (v, _) in zip(N[L][0], rows[L])]) for L in (0, 1)]; w = [d[0][:, :K].max(1) + d[0][:, K:].max(1), d[1].sum(1)]
    return {f"layer {L + 1} {name}": [round(float(f(w[L][s])), 2) for f in (np.min, np.median)] for L in (0, 1) for name, s in (("drives", slice(0, m)), ("gates", slice(m, 2 * m)))}
def main(path, check, out):
    import torch, text, open as old
    T = torch.load(path); N = [(W.numpy(), b.numpy()) for W, b in T]; m = N[1][0].shape[1] // 2; K = N[2][0].shape[0]; g = np.random.default_rng(7); r = dict(units=2 * m)
    n, order, rows, cost = proved(N, m, K); r["left_out"] = left_out(N, rows, m, K); P = change(N, rows, order[:n], m); E, eps = old.bounds(N, P, m, K); yes = qcert.ask(check, N, P, m, K, E, eps); r.update(proved=n, eps=float(eps), lean=yes[0], cheapest=np.sort(cost)[:8].tolist(), units_read=order[:n].tolist())
    if n: Q = change(N, rows, order[:n], m); L, i = divmod(int(order[0]), m); Q[L][0][i][np.argmax(abs(Q[L][0][i]))] += 3.; r["wrong_accepted"] = qcert.ask(check, N, Q, m, K, E, eps)[0]
    print(json.dumps(r), flush=True); C = []                                 # control: numbers by chance, the same weight in each row
    for W, b in N: R = g.normal(size=W.shape); C.append((R * (abs(W).sum(1) / abs(R).sum(1))[:, None], b))
    r["proved_control"] = proved(C, m, K)[0]
    # the measured part: the best formula on real text and not on all texts
    tr, va, te = text.data(); net = text.Net("qrnn", m).double(); mats = [*net.l, net.o]
    def put(P):
        for q, (W, b) in zip(mats, P): q.weight.data, q.bias.data = torch.tensor(W), torch.tensor(b)
    def states(P, x):
        put(P); y = torch.nn.functional.one_hot(x, K).double(); keep = []
        for l in net.l:
            z, f = l(torch.cat([y, torch.nn.functional.pad(y[:, :-1], (0, 0, 1, 0))], -1)).chunk(2, -1); z, f = torch.tanh(z).unbind(1), torch.sigmoid(f).unbind(1); h = torch.zeros_like(z[0]); a = []
            for p, q in zip(f, z): h = torch.lerp(q, h, p); a.append(h)
            y = torch.stack(a, 1); keep.append(y)
        return [k.detach().numpy() for k in keep]
    x = torch.tensor(tr[g.integers(0, len(tr) - 512, 64)[:, None] + np.arange(512)]).long(); H = states(N, x); freq = np.bincount(x.numpy().ravel(), minlength=K) / x.numel(); mean, sd = H[0].mean((0, 1)), H[0].std((0, 1)); p2 = np.r_[freq, freq]; mu2, sd2 = np.r_[mean, mean], np.r_[sd, sd]
    def seen(w, b, first, pick=None):
        s = abs(w - (np.r_[np.full(K, freq @ w[:K]), np.full(K, freq @ w[K:])] if first else 0)) * (np.sqrt(p2) if first else sd2); i = np.argsort(-s)[:TERMS] if pick is None else pick.choice(len(w), TERMS, replace=False); o = np.zeros_like(w)
        if first:
            for a in (0, K): q = np.ones(K); q[[j - a for j in i if a <= j < a + K]] = 0; q = q * freq; o[a:a + K] = q @ w[a:a + K] / q.sum()
            o[i] = w[i]; return o, b
        o[i] = w[i]; return o, b + (w - o) @ mu2
    base = text.loss((put(N), net)[1], te)
    for name, pick in (("measured", None), ("measured_control", np.random.default_rng(3))):
        rows = [[seen(w, b, L == 0, pick) for w, b in zip(*N[L])] for L in (0, 1)]; h1 = states(change(N, rows, range(m), m), x)[0]; h2 = states(change(N, rows, range(m, 2 * m), m), x)[1]
        cost = np.r_[abs(h1 - H[0]).mean((0, 1)) * (abs(N[2][0][:, :m]).mean(0) + abs(N[1][0][:, :m]).mean(0) + abs(N[1][0][:, m:]).mean(0)), abs(h2 - H[1]).mean((0, 1)) * abs(N[2][0][:, m:]).mean(0)]; order = np.argsort(cost)
        lose = lambda c: text.loss((put(change(N, rows, order[:c], m)), net)[1], te); n = most(lambda c: lose(c) <= base + RISE, 2 * m); r.update({name: n, name + "_first_layer": int((order[:n] < m).sum())}); print(name, n, flush=True)
    r["loss"] = base; json.dump(r, open(out, "w"), indent=0); print(json.dumps({k: v for k, v in r.items() if k != "units_read"}), flush=True)
if __name__ == "__main__": main(*sys.argv[1:])
