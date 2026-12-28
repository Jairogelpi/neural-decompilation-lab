"""python qrnn.py out.json : quasi-recurrent networks (Bradbury and others 2016, window 2, one gate), trained as usual (price 0), and with the bound in what is trained. How far a rounded and thinned copy
can go for every stream of every length, by `cascade` (theory/Theory/Cascade.lean). The bounds are made here with floats: Lean proves the theorem, and has not checked these numbers."""
import json, sys, time
import numpy as np, torch, glass, train
from multiprocessing import Pool
class Qrnn(torch.nn.Module):
    """h' = f h + (1 - f) z, with z = tanh and f = sigmoid of the layer below, now and one step before."""
    last = None
    def __init__(s, n, layers=2): super().__init__(); s.l = torch.nn.ModuleList(torch.nn.Linear(2 * (n if i else 1), 2 * n) for i in range(layers)); s.o = torch.nn.Linear(n, 1); s.n = n; Qrnn.last = s
    def forward(s, x):
        y = x[..., None]
        for l in s.l:
            z, f = l(torch.cat([y, torch.cat([0 * y[:, :1], y[:, :-1]], 1)], -1)).chunk(2, -1); z, f = torch.tanh(z), torch.sigmoid(f); h = 0 * z[:, 0]; out = []
            for t in range(x.shape[1]): h = f[:, t] * h + (1 - f[:, t]) * z[:, t]; out.append(h)
            y = torch.stack(out, 1)
        return s.o(y)[..., 0]
class Priced(Qrnn):
    """The same network, for the place of the glass one in train.py: with the bound as a part of what is trained."""
    prune = trim = drop = lambda s, k: None
    def warm(s): pass
    def price(s, delta=1e-3):
        E = torch.zeros(1)
        for l in s.l: W, b = l.weight.abs(), l.bias; dz, df = (W @ torch.cat([E, E]) + delta * (W.shape[1] + 1)).chunk(2); E = dz + df / 2 * (1 + torch.exp((W.sum(1) + b).chunk(2)[1]))
        return ((s.o.weight.abs() @ E)[0] + delta * (s.n + 1)) / delta
def numbers(net): return [(l.weight.detach().numpy().astype(float), l.bias.detach().numpy().astype(float)) for l in [*net.l, net.o]]
def run(N, x):
    y = x[..., None]
    for W, b in N[:-1]:
        u = np.concatenate([y, np.concatenate([0 * y[:, :1], y[:, :-1]], 1)], -1) @ W.T + b; z, f = np.split(u, 2, -1); z, f = np.tanh(z), 1 / (1 + np.exp(-f)); h = 0 * z[:, 0]; out = []
        for t in range(x.shape[1]): h = f[:, t] * h + (1 - f[:, t]) * z[:, t]; out.append(h)
        y = np.stack(out, 1)
    return (y @ N[-1][0].T + N[-1][1])[..., 0]
def bound(N, P):
    """One look at each number of the network. The memories stay in [-1, 1], the inputs too."""
    E = np.zeros(1)
    for (W, b), (V, c) in zip(N[:-1], P[:-1]):
        d = abs(V) @ np.r_[E, E] + abs(W - V).sum(1) + abs(b - c); dz, df = np.split(d, 2); open_ = 1 / (1 + np.exp(-np.split(abs(W).sum(1) + b, 2)[1])); E = np.minimum(2, dz + 2 * (df / 4) / (1 - open_))
    return float((abs(P[-1][0]) @ E + abs(N[-1][0] - P[-1][0]).sum(1) + abs(N[-1][1] - P[-1][1]))[0])
def short(N, limit):
    for digits in range(1, 12):
        P = [(W.round(digits), b.round(digits)) for W, b in N]
        if bound(N, P) <= limit / 2: break
    lo, hi = -12., 1.
    thin = lambda t: [(W * (abs(W) > 10 ** t), b) for W, b in P]
    for _ in range(30):
        m = (lo + hi) / 2; lo, hi = (m, hi) if bound(N, thin(m)) <= limit else (lo, m)
    return digits, thin(lo)
def one(job):
    task, seed, price = job; glass.Glass = lambda layers, width: Priced(24); glass.export = lambda net: None; r = train.one((task, "glass", seed, 3000, dict(proof=price))); N = numbers(Qrnn.last); t = time.time(); digits, P = short(N, .1 * r["scale"]); g = np.random.default_rng(1); x = g.uniform(-1, 1, (2000, 60)); x[::3] = np.sign(x[::3]); size = lambda M: sum(int((W != 0).sum() + (b != 0).sum()) for W, b in M)
    return dict(task=task, seed=seed, price=price, test=r["test"], scale=r["scale"], digits=digits, bound=bound(N, P), seen=float(abs(run(N, x) - run(P, x)).max()), numbers=[size(N), size(P)], seconds=time.time() - t)
if __name__ == "__main__":
    rows = []
    with Pool(15) as pool:
        for r in pool.imap_unordered(one, [(t, s, p) for p in (0, 1e-5, 1e-4) for t in ("law:1:0", "law:1:1", "law:1:2", "law:1:3", "series:sea") for s in range(3)]): rows.append(r); print(r["task"], r["seed"], "price", r["price"], f"test {r['test']:.4f} of {r['scale']:.3f} | {'IN' if r['bound'] <= .1 * r['scale'] else 'out'} bound {r['bound']:.4f} seen {r['seen']:.5f} | digits {r['digits']} numbers {r['numbers']} {r['seconds']:.1f}s", flush=True); json.dump(rows, open(sys.argv[1], "w"))
    g = np.random.default_rng(0)
    for n in (64, 256, 1024, 4096):                                       # how the time grows
        N = [(g.normal(size=(2 * n, 2 * (n if i else 1))) / (2 * n), g.normal(size=2 * n) * .5) for i in range(2)] + [(g.normal(size=(1, n)) / n, np.zeros(1))]; P = [(W.round(8), b.round(8)) for W, b in N]; t = time.time(); e = bound(N, P); print(sum(W.size + b.size for W, b in N), "numbers, rounded to 8 digits: bound", e, f"{time.time() - t:.3f}s", flush=True)
