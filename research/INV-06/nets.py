"""python nets.py '{"kind": "gru|lstm|transformer", "n": 64, "price": 0, ...}' anycheck : trains a small letter model, writes it as the list of operations of theory/Theory/AnyCheck.lean,
looks for the fewest digits of a copy within .1 in every logit, and asks Lean. The bounds are made here with floats, a little larger; Python is not trusted for a yes."""
import json, math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
REAL, LOOK, LIN, MUL, RELU, TANH, SIG, MIX, CELL, MEAN, NORM = range(11)
E9, S = 2.7182818286, 1 + 1e-9
up = lambda M: 1. if M <= 0 else E9 ** math.ceil(M) * S if M < 600 else math.inf
kap = lambda x: x + x * x
class Net:
    """The first m nodes are the memory. LOOK t w, LIN refs w b, MEAN scores values, NORM refs k c s q, and the others only nodes."""
    def __init__(s, m=0): s.m, s.ops, s.next, s.out = m, [], [], []
    def __call__(s, *op): s.ops.append(op); return s.m + len(s.ops) - 1
    def layer(s, W, refs, b=None): r = np.array(refs, int); return [s(LIN, r, w, 0. if b is None else float(b[i])) for i, w in enumerate(W)]
    def look(s, t, W): return [s(LOOK, t, w) for w in W]
def numbers(op): return (op[2],) if op[0] == LOOK else (op[2], np.array([op[3]])) if op[0] == LIN else ()
def rebuild(op, v): return (LOOK, op[1], v[0]) if op[0] == LOOK else (LIN, op[1], v[0], float(v[1][0])) if op[0] == LIN else op
class Copy:
    """k digits after the point. `whole`: the numbers times 10^k, exact."""
    def __init__(s, N, k):
        from fractions import Fraction as F
        s.k, s.whole, s.off, ops, memo = k, [], [], [], {}
        for op in N.ops:
            w, o, v = [], [], []
            for part, a in enumerate(numbers(op)):
                key = (id(op), part) if len(a) == 1 else (a.ctypes.data, a.shape)   # rows that are used many times
                if key not in memo:
                    i = [round(F(float(x)) * 10 ** k) for x in a]; e = np.array([F(float(x)) * 10 ** k != j for x, j in zip(a, i)], bool); memo[key] = (a, i, e * .5 * 10. ** -k * S, np.array([j / 10 ** k for j in i], float))
                _, i, e, f = memo[key]; w.append(i); o.append(e); v.append(f)
            s.whole.append(w); s.off.append(o); ops.append(rebuild(op, v))
        s.net = Net(N.m); s.net.ops, s.net.next, s.net.out = ops, N.next, N.out
def pass_(N, P, mE, mB, chip, tidy=lambda x: x):
    """E, B and what the chip errs, for each node, as `Any.ok` asks. None if a gate or a score moves too much."""
    size = N.m + len(N.ops); E, B, h = np.zeros(size), np.zeros(size), np.zeros(size); E[:N.m], B[:N.m] = mE, mB
    for i, (op, qp) in enumerate(zip(N.ops, P.net.ops)):
        n, t = N.m + i, op[0]
        if t == LOOK: d = P.off[i][0].max(); b = np.maximum(abs(op[2]), abs(qp[2])).max()
        elif t == LIN: r = op[1]; o, c = P.off[i]; d = (abs(qp[2]) @ E[r] + o @ B[r]) + c[0]; b = np.maximum(abs(op[2]) @ B[r] + abs(op[3]), abs(qp[2]) @ B[r] + abs(qp[3]))
        elif t == MUL: x, y = op[1:]; d, b = E[x] * B[y] + B[x] * E[y], B[x] * B[y]
        elif t == RELU: d, b = E[op[1]], B[op[1]]
        elif t == TANH: d, b = E[op[1]], 1.
        elif t == SIG: d, b = E[op[1]] / 4, 1.
        elif t == MIX:
            g, o, x = op[1:]; b = max(B[o], B[x]) * S; h[n] = chip * b; keep = h[n] * (1 + up(B[g])) * S if chip else 0.
            if E[g] > 1: return None
            if N.m: E[n], B[n] = max(E[o], tidy((E[x] + kap(E[g]) * (B[o] + B[x]) + keep) * S)), max(B[o], tidy((B[x] + keep) * S)); continue
            d, b = max(E[o], E[x] + kap(E[g]) * (B[o] + B[x])), max(B[o], B[x])        # a window: the rounding can pile up
        elif t == CELL:
            f, g, c, x = op[1:]; U = 1 + up(B[f]); b = U * B[x]; h[n] = chip * max(B[c], B[x])
            if max(E[f], E[g]) > 1: return None
            E[n], B[n] = max(E[c], tidy((kap(E[f]) * B[c] + U * (E[x] + kap(E[g]) * B[x] + h[n])) * S)), max(B[c], tidy(U * (B[x] + h[n]) * S)); continue
        elif t == MEAN:
            e = 2 * E[op[1]].max(); v = B[op[2]].max(); d, b = E[op[2]].max() + kap(e) * v, v
            if e > 1: return None
        elif t == NORM: d, b = (E[op[2]] + op[5] * E[op[1]].max()) / op[4], op[5]
        else: d, b = 0., 1.
        h[n] = chip * b; E[n], B[n] = tidy((d + h[n]) * S), tidy((b + h[n]) * S)
        if not np.isfinite(E[n]) or E[n] > 1e30: return None
    return E, B, h
def bounds(N, P, chip=1e-12, rounds=3000):
    mE, mB = np.zeros(N.m), np.ones(N.m)
    for _ in range(rounds):
        r = pass_(N, P, mE, mB, chip)
        if r is None: return None
        if not N.m: return r
        E, B, h = r; e, b = E[N.next], B[N.next]
        if (e <= mE).all() and (b <= mB).all(): return r
        mE, mB = np.where(e > mE, e * (1 + 1e-4) + 1e-15, mE), np.where(b > mB, b * (1 + 1e-9), mB)
    return None
def ratio(x): a, b = float(x).as_integer_ratio(); return f"{a} {b}"
def text_of(op, whole=None, k=0):
    f = (lambda a, i: [ratio(x) for x in a]) if whole is None else (lambda a, i: [f"{x} {10 ** k}" for x in whole[i]]); t = op[0]
    if t == LOOK: return f"1 {op[1]} {len(op[2])} " + " ".join(f(op[2], 0))
    if t == LIN: return f"2 {len(op[1])} " + " ".join(f"{r} {q}" for r, q in zip(op[1], f(op[2], 0))) + " " + f([op[3]], 1)[0]
    if t == MEAN: return f"9 {len(op[1])} " + " ".join(f"{a} {b}" for a, b in zip(op[1], op[2]))
    if t == NORM: return f"10 {len(op[1])} " + " ".join(map(str, op[1])) + f" {op[2]} " + " ".join(map(ratio, op[3:]))
    return " ".join(map(str, op))
def ask(check, N, P, r, eps):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as o:
        o.write(f"{N.m} {len(N.ops)} {len(N.out)}\n" + " ".join(map(str, [*N.next, *N.out])) + "\n")
        for op in N.ops: o.write(text_of(op) + "\n")
        for op, w in zip(P.net.ops, P.whole): o.write(text_of(op, w, P.k) + "\n")
        for v in (*r, [eps]): o.write(" ".join(map(ratio, v)) + "\n")
    t = time.time(); q = subprocess.run([check, o.name], capture_output=True, text=True); Path(o.name).unlink(); return q.returncode == 0 and "yes" in q.stdout, time.time() - t, (q.stdout + q.stderr).strip()[:200]
def run(N, texts, s=None):
    """The list of operations, step by step. `texts`: for each step, its letters."""
    s = np.zeros(N.m) if s is None else s; all_ = []
    for x in texts:
        v = np.zeros(N.m + len(N.ops)); v[:N.m] = s
        for i, op in enumerate(N.ops):
            t = op[0]; sg = lambda z: 1 / (1 + math.exp(-z))
            if t == LOOK: q = op[2][x[op[1]]]
            elif t == LIN: q = op[2] @ v[op[1]] + op[3]
            elif t == MUL: q = v[op[1]] * v[op[2]]
            elif t == RELU: q = max(v[op[1]], 0.)
            elif t == TANH: q = math.tanh(v[op[1]])
            elif t == SIG: q = sg(v[op[1]])
            elif t == MIX: f = sg(v[op[1]]); q = f * v[op[2]] + (1 - f) * v[op[3]]
            elif t == CELL: q = sg(v[op[1]]) * v[op[3]] + sg(v[op[2]]) * v[op[4]]
            elif t == MEAN: a = v[op[1]]; a = np.exp(a - a.max()); q = a @ v[op[2]] / a.sum()
            else: q = v[op[2]] / math.sqrt(op[3] + (v[op[1]] ** 2).mean())
            v[N.m + i] = q
        s = v[N.next]; all_.append(v[N.out])
    return np.array(all_)
def recurrent(kind, W, U, bi, bh, V, bo, T=None):
    """PyTorch order: GRU reset, update, new; LSTM input, forget, new, output. T: every text of up to T letters, from an empty memory. Without T: one step, for ever."""
    n = len(V[0]); two = kind == "lstm"; N = Net(0 if T else n * (1 + two)); W, U, V = [np.array(q, float) for q in (W, U, V)]
    mem = [N(LIN, np.array([], int), np.array([]), 0.) for _ in range(n * (1 + two))] if T else list(range(n * (1 + two)))
    for t in range(T or 1):
        h, c = mem[:n], mem[n:]; l = N.look(t, W); one = lambda i, row, b: N(LIN, np.array([*h, l[i]]), row, float(b)); R = [np.append(u, 1.) for u in U] if t == 0 else R
        if two:
            a = [one(i, R[i], bh[i]) for i in range(4 * n)]; g = [N(TANH, i) for i in a[2 * n:3 * n]]
            if T: c = [N(LIN, np.array([N(MUL, N(SIG, a[n + j]), c[j]), N(MUL, N(SIG, a[j]), g[j])]), np.ones(2), 0.) for j in range(n)]
            else: c = [N(CELL, a[n + j], a[j], c[j], g[j]) for j in range(n)]
            h = [N(MUL, N(SIG, a[3 * n + j]), N(TANH, c[j])) for j in range(n)]
        else:
            z = [one(i, R[i], bh[i]) for i in range(2 * n)]; u = N.layer(U[2 * n:], h, bh[2 * n:])
            d = [N(TANH, N(LIN, np.array([l[2 * n + j], N(MUL, N(SIG, z[j]), u[j])]), np.ones(2), float(bi[2 * n + j]))) for j in range(n)]; h = [N(MIX, z[n + j], h[j], d[j]) for j in range(n)]
        mem = [*h, *c]; N.out += N.layer(V, h, bo)
    N.next = [] if T else mem; return N
def torch_net(kind, n, T=16, c=1e-5):
    import torch
    L = torch.nn.Linear
    class Rec(torch.nn.Module):
        def __init__(s): super().__init__(); s.g = (torch.nn.LSTM if kind == "lstm" else torch.nn.GRU)(96, n, batch_first=True); s.o = L(n, 96)
        def forward(s, x): return s.o(s.g(torch.nn.functional.one_hot(x.long(), 96).to(s.o.weight.dtype))[0])
    class Block(torch.nn.Module):
        def __init__(s): super().__init__(); s.a, s.b = torch.nn.LayerNorm(n, c), torch.nn.LayerNorm(n, c); s.q, s.p, s.u, s.d = L(n, 3 * n), L(n, n), L(n, 2 * n), L(2 * n, n)
        def forward(s, x):
            B, t, _ = x.shape; q, k, v = s.q(s.a(x)).view(B, t, 3, 2, n // 2).permute(2, 0, 3, 1, 4); m = torch.ones(t, t, dtype=bool).triu(1)
            x = x + s.p(((q @ k.mT / math.sqrt(n // 2)).masked_fill(m, -math.inf).softmax(-1) @ v).transpose(1, 2).reshape(B, t, n)); return x + s.d(torch.relu(s.u(s.b(x))))
    class Tr(torch.nn.Module):
        def __init__(s): super().__init__(); s.e = torch.nn.Embedding(96, n); s.p = torch.nn.Parameter(torch.randn(T, n) * .1); s.l = torch.nn.ModuleList([Block(), Block()]); s.f = torch.nn.LayerNorm(n, c); s.o = L(n, 96)
        def forward(s, x):
            y = s.e(x.long()) + s.p[: x.shape[1]]
            for l in s.l: y = l(y)
            return s.o(s.f(y))
    return Tr() if kind == "transformer" else Rec()
def write_as_net(kind, net, T):
    g = lambda p: p.detach().double().numpy()
    if kind != "transformer": q = net.g; return recurrent(kind, g(q.weight_ih_l0), g(q.weight_hh_l0), g(q.bias_ih_l0), g(q.bias_hh_l0), g(net.o.weight), g(net.o.bias), T)
    N = Net(); T = len(net.p); n = net.p.shape[1]; H = n // 2; one = np.ones(1); C = np.eye(n) - 1 / n; q = math.sqrt(n) * S
    add = lambda a, b: [N(LIN, np.array([i, j]), np.ones(2), 0.) for i, j in zip(a, b)]
    def norm(l, x): c = np.array(N.layer(C, x)); w, b = g(l.weight), g(l.bias); return [N(LIN, np.array([N(NORM, c, c[i], l.eps, math.sqrt(l.eps) / S, q)]), w[i:i + 1], float(b[i])) for i in range(n)]
    e, p = g(net.e.weight).T.copy(), g(net.p); X = [[N(LIN, np.array([i]), one, float(p[t, j])) for j, i in enumerate(N.look(t, e))] for t in range(T)]
    for l in net.l:
        Q = [N.layer(g(l.q.weight), norm(l.a, x), g(l.q.bias)) for x in X]; new = []; f = np.full(H, 1 / math.sqrt(H))
        for t in range(T):
            a = []
            for h in (0, H):
                sc = [N(LIN, np.array([N(MUL, Q[t][h + i], Q[j][n + h + i]) for i in range(H)]), f, 0.) for j in range(t + 1)]; a += [N(MEAN, np.array(sc), np.array([Q[j][2 * n + h + i] for j in range(t + 1)])) for i in range(H)]
            new.append(add(X[t], N.layer(g(l.p.weight), a, g(l.p.bias))))
        X = [add(x, N.layer(g(l.d.weight), [N(RELU, i) for i in N.layer(g(l.u.weight), norm(l.b, x), g(l.u.bias))], g(l.d.bias))) for x in new]
    for x in X: N.out += N.layer(g(net.o.weight), norm(net.f, x), g(net.o.bias))
    return N
def loop(U, b, torch):
    """How much larger an error of the memory of a GRU can come back after one step: `Gates.gru`."""
    r, z, c = U.abs().chunk(3); G = c + (c.sum(1) + b.chunk(3)[2].abs())[:, None] / 4 * r + 2 * z
    with torch.no_grad():
        u = v = torch.ones(len(G), dtype=G.dtype)
        for _ in range(30): v = G @ v; v = v / v.max(); u = u @ G; u = u / u.max()
    return u @ G @ v / (u @ v)
def digits(name, N, check, limit=.1, most=60, wrong=0, texts=None):
    lo, hi, found = 1, most, None                                             # fewer digits, larger bound: bisection
    while lo <= hi:
        k = (lo + hi) // 2; P = Copy(N, k); r = bounds(N, P)
        if r and r[0][N.out].max() <= limit: found, hi = (k, P, r), k - 1
        else: lo = k + 1
    q = dict(name=name, operations=len(N.ops), terms=sum(len(o[1]) for o in N.ops if o[0] == LIN), digits=None)
    if found:
        k, P, r = found; eps = float(r[0][N.out].max()); yes, sec, out = ask(check, N, P, r, eps); bits = np.mean([abs(x).bit_length() + 1 for w in P.whole for a in w for x in a if x not in (0, 10 ** k)]); q.update(digits=k, eps=eps, lean=yes, seconds=sec, said=out, bits=float(bits))
        if texts is not None:
            a = run(N, texts); q["seen"] = float(abs(a - run(P.net, texts)).max()); g = np.random.default_rng(5); bad = []; spots = [i for i, o in enumerate(N.ops) if o[0] == LIN and len(o[1]) > 4]
            for _ in range(400):
                if len(bad) == wrong: break
                i = int(g.choice(spots)); j = int(g.integers(len(P.whole[i][0]))); m = int(g.choice([-1, 1]) * g.uniform(1, 3) * 10 ** k); keep = P.whole[i][0], P.net.ops[i]; w = list(keep[0]); w[j] += m; P.whole[i][0] = w; P.net.ops[i] = rebuild(keep[1], [np.array([x / 10 ** k for x in w]), np.array([keep[1][3]])])
                if abs(a - run(P.net, texts)).max() > eps: bad.append(ask(check, N, P, r, eps)[0])
                P.whole[i][0], P.net.ops[i] = keep
            q.update(wrong_accepted=sum(bad), wrong=len(bad))
    print(json.dumps(q), flush=True); return q
def main(a, check):
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "INV-04")); import text
    F = torch.nn.functional; torch.set_num_threads(a.get("threads", 2)); torch.manual_seed(a.get("seed", 0)); g = np.random.default_rng(a.get("seed", 0)); tr, va, te = text.data(); kind = a["kind"]; net = torch_net(kind, a["n"], c=a.get("c", 1e-5)); T = 16 if kind == "transformer" else 128; B = 256 if kind == "transformer" else 32
    size = sum(p.numel() for p in net.parameters()); print(size, "numbers", flush=True); o = torch.optim.Adam(net.parameters(), lr=2e-3); t0 = time.time(); price = a.get("price", 0)
    for i in range(a["steps"]):
        for q in o.param_groups: q["lr"] = 2e-3 * min(1, i / 100) * (.5 * (1 + np.cos(np.pi * i / a["steps"])) + .01)
        x = torch.tensor(tr[g.integers(0, len(tr) - T - 1, B)[:, None] + np.arange(T + 1)]); l = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); rho = loop(net.g.weight_hh_l0, net.g.bias_hh_l0, torch) if kind == "gru" else torch.zeros(())
        if i % 500 == 0: print(i, f"train {l.item():.3f} loop {rho.item():.3g} {time.time() - t0:.0f}s", flush=True)
        if price: l = l + price * F.relu(torch.log(rho / .8))
        o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
    if kind != "transformer":                                                 # only one bias where PyTorch keeps two that are added
        with torch.no_grad(): r = net.g; m = a["n"]; j = slice(0, (2 if kind == "gru" else 4) * m); r.bias_hh_l0[j] += r.bias_ih_l0[j]; r.bias_ih_l0[j] = 0
    net = net.double(); torch.save(net.state_dict(), a["out"] + ".pt"); q = dict(a, numbers=size, seconds=time.time() - t0, test=text.loss(net, te, long=T, most=12000 if T == 16 else 400), copies=[])
    if kind == "gru": q["loop"] = float(loop(net.g.weight_hh_l0, net.g.bias_hh_l0, torch))
    print({k: v for k, v in q.items() if k != "copies"}, flush=True); save = lambda: json.dump(q, open(a["out"], "w"), indent=0); save()
    start = lambda T: [te[j:j + T].astype(int) for j in g.integers(0, len(te) - T, 3)]
    if kind == "transformer":
        N = write_as_net(kind, net, None); x = start(16); w = net(torch.tensor(np.array(x))).detach().numpy(); print("as PyTorch within", abs(run(N, x).reshape(w.shape) - w).max(), flush=True); q["copies"].append(digits("16 letters", N, check, wrong=8, texts=x))
    elif price:
        N = write_as_net(kind, net, None); x = start(200)[0]; w = net(torch.tensor(x[None])).detach().numpy()[0]; print("as PyTorch within", abs(run(N, x[:, None]) - w).max(), flush=True); q["copies"].append(digits("every length", N, check, wrong=8, texts=x[:, None]))
    else:
        for T in (1, 2, 4, 8):
            N = write_as_net(kind, net, T); x = start(T); w = net(torch.tensor(np.array(x))).detach().numpy(); print("as PyTorch within", abs(run(N, x).reshape(w.shape) - w).max(), flush=True); q["copies"].append(digits(f"{T} letters", N, check, texts=x)); save()
        q["copies"].append(digits("every length", write_as_net(kind, net, None), check))
    save()
if __name__ == "__main__": main(json.loads(sys.argv[1]), sys.argv[2])
