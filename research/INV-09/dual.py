"""The bound seen from the answer. In layer 2 a unit only depends on itself and on its two drives, and all the drives are lines in the memory of layer 1. So the drives are priced: for ANY prices a,
    +-h(n) >= least over the unit alone of [ +-h(n) - a . drives ]  +  a . drives(memory of layer 1 at the start),
1. The first part is done from the last letter to the first. With a line after a step, the least before it is concave in h, so it is over the line between its two ends. In each step the least over the two drives is exact for the
   tanh, and for the gate it is over a grid, with what can be lost between two points taken away.
2. What is left is one line in the memory that layer 1 had. Its least is looked for over TEXTS and not over a box where each unit is at its worst: the last letters before the rule are tried, all of them, and behind them the box.
   Where that is not enough, one letter more, only where it matters (`tree`).
Every price is right; the best ones are looked for by going up. Floats, with small margins: not a proof in Lean.
Memories of layer 1: y before the first letter of the rule, v after it. Later ones are c + P . xi: P[0] is the part of v, and each letter that is free adds other unknowns."""
import time
import numpy as np, torch
from rule import ANY, TINY, Bound, sig
torch.set_num_threads(1); X = torch.float32; ten = lambda q, kind: torch.tensor(np.asarray(q), dtype=kind)
class Dual:
    def __init__(s, B, few=17, many=129, far=14):
        """far: in how many steps the range of the drives is looked for over texts; later the box is enough."""
        s.B, s.few, s.many, s.far = B, few, many, far; lo, hi = B.one; s.c0, s.r0 = (lo + hi) / 2, (hi - lo) / 2; s.E = (1 - B.F) * B.Z; s.Es, s.Fr = s.E + B.F * s.c0[:, None, None], B.F * s.r0[:, None, None]    # (units, last letter, the one before or none)
        s.whole, s.part = {}, {}                                              # what was already read, and the ranges of the drives after each beginning
        s.t = {k: tuple(ten(q, k).permute(1, 0, 2).contiguous() for q in (s.Es, s.Fr)) for k in (X, torch.float64)}
    def least(s, w0, w1, x0, pick=False):
        """The least of w0 . y + w1 . v over the last letter before the rule, the one before it, and any memory behind. w0, w1: (lines, units). Also with no letter before. pick: with its slope, for the best letters."""
        kind = w0.dtype; Es, Fr = s.t[kind]; f = ten(s.B.F[:, x0, :s.B.K], kind).T; z = ten(s.E[:, x0, :s.B.K], kind).T; none = w1 @ ten(s.E[:, x0, s.B.K], kind)
        with torch.no_grad(): w = w0 + w1 * f[:, None]; V = w @ Es - w.abs() @ Fr + (w1 @ z.T).T[..., None]; V = V.permute(1, 0, 2).reshape(len(w0), -1); val, at = V.min(1)
        if not pick: return torch.minimum(val, none), V
        a, b = at // Es.shape[2], at % Es.shape[2]; w = w0 + w1 * f[a]; return torch.minimum((w * Es[a, :, b]).sum(1) - (w.abs() * Fr[a, :, b]).sum(1) + (w1 * z[a]).sum(1), none)
    def tree(s, w0, w1, x0, goal, most=30000):
        """Is w0 . y + w1 . v over `goal` for every text? One line. Letters are added at the front, only to the texts that are not over it yet."""
        F, E, K = s.B.F, s.E, s.B.K; val, V = s.least(w0[None], w1[None], x0); V = V[0].numpy().reshape(K, K + 1); w0, w1 = w0.numpy(), w1.numpy()
        if float(w1 @ E[:, x0, K]) <= goal: return False
        a, b = np.nonzero(V <= goal); w = w0 + w1 * F[:, x0, a].T; base = (w * E[:, a, b].T).sum(1) + w1 @ E[:, x0, a]; w = w * F[:, a, b].T; seen = 0
        while len(b):
            if (base[b == K] <= goal).any(): return False
            k = b < K; w, base, b = w[k], base[k], b[k]; seen += len(b)
            if seen > most: return False
            new = []
            for c in np.unique(b): i = b == c; q = w[i]; v = base[i][:, None] + q @ s.Es[:, c] - abs(q) @ s.Fr[:, c]; j, d = np.nonzero(v <= goal); new.append((q[j] * F[:, c, d].T, base[i][j] + (q[j] * E[:, c, d].T).sum(1), d))
            if not new: break
            w, base, b = (np.concatenate(q) for q in zip(*new))
        return True
    def read(s, x, far=None):
        """What does not depend on the prices: layer 1 as lines, how far each drive can go, and the interval of each unit of layer 2."""
        x = np.array(x, int); far = far or s.far; key = far, x.tobytes()
        if key in s.whole: return s.whole[key]
        if len(s.whole) > 100: s.whole.clear()
        if len(s.part) > 5000: s.part.clear()
        B, m, K, n, x0 = s.B, s.B.m, s.B.K, len(x), int(x[0]); f = B.F[:, x0]; E1 = np.concatenate([(s.E[:, x0, :K, None] + f[:, :K, None] * s.Es).reshape(m, -1), s.E[:, x0, K:]], 1); F1 = np.concatenate([(f[:, :K, None] * s.Fr).reshape(m, -1), np.zeros((m, 1))], 1)
        lo, hi = (E1 - F1).min(1) - TINY, (E1 + F1).max(1) + TINY; cc, hh = (lo + hi) / 2, (hi - lo) / 2; one = [(cc, hh[None], np.zeros(m))]
        for t in range(1, n): one.append(B.first(one[-1], int(x[t]), int(x[t - 1]), False))
        k = len(one[-1][1]); P = np.stack([np.vstack([p, np.zeros((k - len(p), m))]) for _, p, _ in one]); c, r = np.stack([q[0] for q in one]), np.stack([q[2] for q in one]); aA, aB = abs(B.A), abs(B.B); l, u, at, e = (np.zeros((n, 2 * m)) for _ in range(4))
        E1, F1 = E1.astype(np.float32), F1.astype(np.float32); at[0] = B.A @ cc + B.b2; e[0] = TINY; wa, wb = ten(B.A, X), ten(B.B, X); slack = lambda q: 1e-5 * (abs(q).sum(1) + 1)
        l[0], u[0] = s.least(wb, wa, x0)[0].numpy() + B.b2, B.b2 - s.least(-wb, -wa, x0)[0].numpy(); l[0] -= slack(B.A) + slack(B.B); u[0] += slack(B.A) + slack(B.B)
        for t in range(1, n):
            D = B.A[:, None] * P[t] + B.B[:, None] * P[t - 1]; at[t] = B.A @ c[t] + B.B @ c[t - 1] + B.b2; e[t] = aA @ r[t] + aB @ r[t - 1] + TINY; more = abs(D[:, 1:]).sum((1, 2)) + e[t]; d = abs(D[:, 0]).sum(1); l[t], u[t] = at[t] - d - more, at[t] + d + more
            if t < far and (got := s.part.get((far, x[:t + 1].tobytes()))): l[t], u[t] = got
            elif t < far:
                w = D[:, 0] / hh; w32 = w.astype(np.float32); a, b = w32 @ E1, abs(w32) @ F1; mid = at[t] - w @ cc; l[t], u[t] = np.maximum(l[t], mid + (a - b).min(1) - more - slack(w)), np.minimum(u[t], mid + (a + b).max(1) + more + slack(w)); s.part[far, x[:t + 1].tobytes()] = l[t], u[t]
        L, H = [B.two[0] - TINY], [B.two[1] + TINY]; two = [q[1] for q in B.read(x)]
        for t in range(n):
            zl, zh, fl, fh = np.tanh(l[t, :m]), np.tanh(u[t, :m]), sig(l[t, m:]), sig(u[t, m:]); a, b = L[-1], H[-1]
            L.append(np.maximum(np.minimum(fl * a + (1 - fl) * zl, fh * a + (1 - fh) * zl), two[t + 1][3]) - TINY); H.append(np.minimum(np.maximum(fl * b + (1 - fl) * zh, fh * b + (1 - fh) * zh), two[t + 1][4]) + TINY)
        s.whole[key] = dict(x0=x0, n=n, k=k, P=P.reshape(n, -1), c=c, r=r, at=at, e=e, l=l, u=u, lo=np.stack(L), hi=np.stack(H), cc=cc, hh=hh); return s.whole[key]
    def made(s, S, points, kind):
        """The numbers of `read` as torch, with the grid of the gates: more points where the sigmoid bends."""
        m = s.B.m; T = {k: torch.tensor(v, dtype=kind) for k, v in S.items() if isinstance(v, np.ndarray)}; l, u = S["l"][:, m:], S["u"][:, m:]; w = np.linspace(0, 1, points); a, b = np.arcsinh(l)[..., None], np.arcsinh(u)[..., None]; g = np.sinh(a + (b - a) * w); g[..., 0], g[..., -1] = l, u
        near = np.where((g[..., :-1] < 0) & (g[..., 1:] > 0), 0, np.minimum(abs(g[..., :-1]), abs(g[..., 1:]))); bow = np.minimum(np.minimum(np.exp(-near), .0963) * np.diff(g, axis=-1) ** 2 / 8, np.diff(sig(g), axis=-1)) + 1e-12
        return T | dict(g=torch.tensor(g, dtype=kind), f=torch.sigmoid(torch.tensor(g, dtype=kind)), bow=torch.tensor(bow, dtype=kind))
    def alone(s, T, n, az, af):
        """The least of +-h(n) - a . drives for each unit alone; az, af: (2, n, units)."""
        m = s.B.m; kind = az.dtype; slope = torch.stack([torch.ones(m, dtype=kind), -torch.ones(m, dtype=kind)]); base = torch.zeros_like(slope); l, u = T["l"][:, :m], T["u"][:, :m]; yl, yu = torch.tanh(l), torch.tanh(u)
        for t in range(n - 1, -1, -1):
            f, g = T["f"][t], T["g"][t]; p = az[:, t, :, None]; c = slope[..., None] * (1 - f); ql, qu, zl, zu = l[t][:, None], u[t][:, None], yl[t][:, None], yu[t][:, None]
            with torch.no_grad(): ratio = p / torch.where(c.abs() < 1e-30, 1e-30, c); q = torch.where((ratio > 0) & (ratio < 1), torch.atanh(-torch.sign(c) * torch.sqrt((1 - ratio).clamp(0, 1 - 1e-7))), ql); q = torch.maximum(torch.minimum(q, qu), ql)   # where the slope is 0; the price of moving it is nothing
            M = torch.minimum(torch.minimum(c * zl - p * ql, c * zu - p * qu), c * torch.tanh(q) - p * q) - af[:, t, :, None] * g; ends = []
            for h in (T["lo"][t], T["hi"][t]):
                E = slope[..., None] * f * h[:, None] + M; far = torch.maximum((h - yl[t]).abs(), (h - yu[t]).abs()); ends.append((torch.minimum(E[..., :-1], E[..., 1:]) - T["bow"][t] * (slope.abs() * far)[..., None]).amin(-1))
            wide = T["hi"][t] - T["lo"][t]; flat = wide < 1e-4; new = torch.where(flat, 0, (ends[1] - ends[0]) / torch.where(flat, 1, wide)); base = base + torch.where(flat, torch.minimum(*ends), ends[0] - new * T["lo"][t]); slope = new
        return base + torch.minimum(slope * T["lo"][0], slope * T["hi"][0])
    def rooms(s, T, S, top, az, af, sure=False, parts=False):
        """For each letter, the least that `top` is over it, for every text. sure: also with `tree`, and then only whether the least is over 0. parts: a number and a line in y and v, for each letter."""
        B, m, n, kind = s.B, s.B.m, S["n"], az.dtype; W = lambda q: ten(q, kind); L = s.alone(T, n, az, af); u, v = W(B.U[top] - B.U), W(B.V[top] - B.V); part = torch.stack([v.clamp(min=0), (-v).clamp(min=0)]); at, e, P = T["at"], T["e"], T["P"]
        L = L + (az * at[:, :m]).sum(1) + (af * at[:, m:]).sum(1) - (az.abs() * e[:, :m]).sum(1) - (af.abs() * e[:, m:]).sum(1); C = Y = 0
        for a, i in ((az, 0), (af, m)): A, H = W(B.A[i:i + m]), W(B.B[i:i + m]); C = C + A.repeat(1, S["k"]) * (a.transpose(1, 2) @ P) + H.repeat(1, S["k"]) * (a[:, 1:].transpose(1, 2) @ P[:-1]); Y = Y + H * a[:, 0, :, None]
        line = u.repeat(1, S["k"]) * P[-1] + part[0] @ C[0] + part[1] @ C[1]; w0 = part[0] @ Y[0] + part[1] @ Y[1]; w1 = line[:, :m] / T["hh"]; keep = torch.arange(len(u)) != top
        out = u @ T["c"][-1] + W(B.bO[top] - B.bO) + part[0] @ L[0] + part[1] @ L[1] - line[:, m:].abs().sum(1) - u.abs() @ T["r"][-1] - w1 @ T["cc"] - 1e-7; w0, w1, out = w0[keep], w1[keep], out[keep]
        if parts: return out, w0, w1
        if not sure: return out + s.least(w0, w1, S["x0"], pick=True)
        r = out + s.least(w0, w1, S["x0"])[0]; bad = torch.nonzero(r <= 0)[:, 0]
        for i in bad[torch.argsort(r[bad])]:
            if not s.tree(w0[i], w1[i], S["x0"], -float(out[i])): return float(r.min())
        return float(r.min()) if not len(bad) else 1e-9
    def first_prices(s, S):
        """How much each drive moves the unit at the middle."""
        m = s.B.m; fl, fh, zl, zh = sig(S["l"][:, m:]), sig(S["u"][:, m:]), np.tanh(S["l"][:, :m]), np.tanh(S["u"][:, :m]); f = (fl + fh) / 2; keep = np.vstack([np.cumprod(f[::-1], 0)[::-1][1:], np.ones(m)]); w = np.maximum(S["u"] - S["l"], 1e-6); h = (S["lo"][:-1] + S["hi"][:-1]) / 2
        az, af = keep * (1 - f) * (zh - zl) / w[:, :m], keep * (h - (zl + zh) / 2) * (fh - fl) / w[:, m:]; size = np.stack([keep * (1 - f) * (zh - zl) / w[:, :m], keep * (fh - fl) / w[:, m:]]) + 1e-6; return np.stack([az, -az]), np.stack([af, -af]), size
    def sure(s, S, top, prices):
        """The room with these prices, with the fine grid and in 64 bits: this is the one that counts. 1e-9 if it is only known to be over 0."""
        with torch.no_grad(): return s.rooms(s.made(S, s.many, torch.float64), S, top, *(q.double() for q in prices), sure=True)
    def room(s, x, top, turns=60, prices=None, stop=True, rate=.3, near=.15, far=None, wait=False):
        """The best room found and its prices. stop: as soon as the fine calculation says that it is over 0. near: under how much more room `tree` is tried at the end. wait: all the turns, also if it does not look good."""
        S = s.read(x, far); T = s.made(S, s.few, X); a, b, size = s.first_prices(S)
        if prices is not None: a, b = (q.numpy() for q in prices)
        z = ten(size, X); a0, b0 = ten(a, X), ten(b, X); da, db = torch.zeros_like(a0, requires_grad=True), torch.zeros_like(b0, requires_grad=True); o = torch.optim.Adam([da, db], lr=rate); best = -np.inf, (a0, b0); tried = 0; before = -np.inf
        for i in range(turns):
            az, af = a0 + da * z[0], b0 + db * z[1]; r = s.rooms(T, S, top, az, af); now = float(r.min().detach())
            if now > best[0]: best = now, (az.detach().clone(), af.detach().clone())
            if stop and not wait and i % 8 == 0:                                               # what is still to come would not be enough
                if best[0] + (best[0] - before) * (turns - i) / 8 < -near: break
                before = best[0]
            if stop and now > .02 and i >= tried:
                q = s.sure(S, top, best[1]); tried = i + 8
                if q > 0: return q, best[1]
            heat = max(.1, .1 * float(r.detach().abs().min()) + .05 * float(r.detach().std())); o.param_groups[0]["lr"] = rate * (1 - .9 * i / turns); o.zero_grad(); (heat * torch.logsumexp(-r / heat, 0)).backward(); o.step()
        return (s.sure(S, top, best[1]) if best[0] > -near * (1 + S["n"] / 10) or not stop else best[0]), best[1]
def trim(rule, prices=None):
    """Without the free letters at the front: a rule begins with a letter that has to be there."""
    k = np.flatnonzero(rule != ANY); i = int(k[0]) if len(k) else len(rule); return rule[i:], None if prices is None else tuple(q[:, i:] for q in prices)
def suffix(Q, x, top):
    """The fewest last letters that are enough, all of them kept, and the prices; None if not even all."""
    from rule import suffix as quick
    n = quick(Q.B, x, top); b = n or len(x); r, p = Q.room(x[len(x) - b:], top)
    if n is None and r <= 0: return None, None
    a, got = 0, p
    while b - a > 1:
        k = max(a + 1, b - max(1, (b - a) // 3)); r, q = Q.room(x[len(x) - k:], top, prices=tuple(v[:, -k:] for v in got))
        if r > 0: b, got = k, q
        else: a = k
    return b, got
class Split:
    """A rule that the bound does not prove is made into its cases: the letter before it is each one of the 96, or there is none. Each case is a longer rule. The worst cases first, so that a rule that cannot be proved ends soon."""
    def __init__(s, Q, exact, top, until, deep=3): s.Q, s.exact, s.top, s.until, s.deep, s.cases, s.yes = Q, exact, top, until, deep, 0, {}
    def alone(s, rule):
        """The rule at the very beginning of a text: one text, so the network is asked."""
        with torch.no_grad(): y = s.exact.run(s.exact.hot(rule[None]))[0]; y[s.top] -= 1e-9; return int(y.argmax()) == s.top
    def holds(s, rule, prices, deep=0):
        """Proved, for a rule with all its letters. prices: of this rule, already as good as they get."""
        key = rule.tobytes()
        if key in s.yes: return s.yes[key]
        if deep == s.deep or not s.alone(rule): return False
        Q = s.Q; left = s.worst(Q.read(rule), prices); order = [a for a in np.argsort(left, kind="stable") if left[a] <= 0]   # the other letters are proved already
        pool = []                                                             # prices that were good for another case are often good for this one
        for a in order:
            if time.time() > s.until: return False
            q = np.r_[a, rule]; C = Q.read(q, 5); M = Q.made(C, Q.few, X); f = Q.first_prices(C); tries = pool[-3:][::-1] + [tuple(torch.cat([ten(v[:, :1], X), w], 1) for v, w in zip(f, prices))]; s.cases += 1; best = -np.inf, None
            for p in tries:
                with torch.no_grad(): now = float(Q.rooms(M, C, s.top, *p).min())
                if now > best[0]: best = now, p
                if now > .02: break
            if best[0] > .02 and Q.sure(C, s.top, best[1]) > 0: continue
            good, p = Q.room(q, s.top, turns=80, prices=best[1], wait=True)
            if good > 0: pool.append(p)
            elif not s.holds(q, p, deep + 1): return False
        s.yes[key] = True; return True
    def worst(s, S, prices):
        """For each letter before the rule, the least room of any answer when it is that letter: fine grid and 64 bits, so over 0 it is proved for that letter."""
        Q = s.Q
        with torch.no_grad(): out, w0, w1 = Q.rooms(Q.made(S, Q.many, torch.float64), S, s.top, *(v.double() for v in prices), parts=True); return (Q.least(w0, w1, S["x0"])[1].reshape(len(out), Q.B.K, -1).amin(2) + out[:, None]).amin(0).numpy()
def smallest(Q, exact, x, top, seconds=240):
    """The shortest suffix that is proved, with the cases of `Split`; its prices if it did not need them; the length without cases; how many cases were looked at."""
    n, p = suffix(Q, x, top)
    if n is None: return None, None, None, 0
    W = Split(Q, exact, top, time.time() + seconds); k = n
    while k > 1 and time.time() < W.until:
        rule = np.array(x[len(x) - k + 1:], int); r, q = Q.room(rule, top, turns=100, prices=tuple(v[:, 1:] for v in p), wait=True)
        if r <= 0 and not W.holds(rule, q): break
        k, p = k - 1, q
    return np.array(x[len(x) - k:], int), p, n, W.cases
