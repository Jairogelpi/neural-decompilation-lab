"""Glass network: a cascade of small units. Each one keeps ONE number in [-1, 1], reads TWO wires (the input, or a unit before it: its new number or its old one) and is a formula:
    z' = a z + (1 - |a|) b,   a = rho * clip(quadratic(p, q)),   b = clip(quadratic(p, q)),   p, q = weight * wire.
It forgets by construction. After training the network IS its program; `simplify` makes it shorter and `bounds` says how far that can go, for every stream."""
import numpy as np
import torch

RHO = .97

class Clip(torch.autograd.Function):                                     # clip to [-1, 1]; outside, a small slope so that a unit can come back
    @staticmethod
    def forward(c, v): c.save_for_backward(v); return v.clamp(-1, 1)
    @staticmethod
    def backward(c, g): v, = c.saved_tensors; return torch.where(v.abs() <= 1, g, .1 * g)
clip = Clip.apply
def phi(p, q): return torch.stack([torch.ones_like(p), p, q, p * q, p * p, q * q], -1)

class Glass(torch.nn.Module):
    def __init__(s, layers=3, width=24):
        super().__init__(); s.L, s.m = layers, width; P = torch.nn.Parameter; s.wires = torch.nn.ParameterList(); s.keep = []
        for l in range(layers):
            S = 1 + 2 * l * width; w = torch.randn(2, width, S) * .3; w[0, :, 0] += .5; s.wires.append(P(w)); s.keep.append(torch.ones(2, width, S))
        s.al = P(torch.randn(layers, width, 6) * .2); s.be = P(torch.randn(layers, width, 6) * .4); s.al.data[:, :, 0] += torch.rand(layers, width) * 1.2 - .5
        s.c = P(torch.randn(layers * width) * .1); s.d = P(torch.zeros(())); s.register_buffer("ma", torch.ones(layers, width, 6)); s.register_buffer("mb", torch.ones(layers, width, 6)); s.register_buffer("mc", torch.ones(layers * width)); s.heat = [0., 0., 0.]
    def price(s, delta=1e-3):
        """The bound of `bounds`, with a derivative: how far the answer goes, for every stream, if each number is wrong by `delta`. It is trained too."""
        E = s.c.new_zeros(1); al, be = (s.al * s.ma).abs(), (s.be * s.mb).abs()
        for l, w in enumerate(s.mix()):
            ep, eq = (v.abs() @ E + delta for v in w); far = lambda k, m: 6 * delta + (k[:, 1] + k[:, 3] + 2 * k[:, 4]) * ep + (k[:, 2] + k[:, 3] + 2 * k[:, 5]) * eq
            A = RHO * al[l].sum(-1).clamp(max=1.); e = far(be[l], s.mb[l]) + 2 * RHO * far(al[l], s.ma[l]) / (1 - A); E = torch.cat([E, e.repeat_interleave(2)])
        return ((s.c * s.mc).abs() @ E[1::2] + delta * s.mc.sum()) / delta
    def warm(s):
        """How much each term matters: (number x slope)², a running mean."""
        for i, p in enumerate((s.al, s.be, s.c)): s.heat[i] = .98 * s.heat[i] + .02 * (p.data * p.grad) ** 2
    def drop(s, left):
        """Only the `left` units that matter most stay. What a unit says that is always the same does not count."""
        h = (s.heat[0] * s.ma + s.heat[1] * s.mb)[..., 1:].sum(-1).reshape(-1); on = (h >= h.topk(left).values[-1]).float(); s.mc *= on; on = on.reshape(s.L, s.m, 1); s.ma *= on; s.mb *= on
    def trim(s, left):
        """Only the `left` terms that matter most stay."""
        h = [(v + 1e-30) * m for v, m in zip(s.heat, (s.ma, s.mb, s.mc))]; every = torch.cat([v.reshape(-1) for v in h]); cut = every.topk(min(left, len(every))).values[-1]
        for v, m in zip(h, (s.ma, s.mb, s.mc)): m.copy_((v >= cut).float() * m)
    def prune(s, k):
        """Every wire bundle keeps its k strongest wires."""
        for l, w in enumerate(s.wires):
            v = (w.data * s.keep[l]).abs()
            if k == 1 and v.shape[-1] > 1: v[1].scatter_(-1, v[0].argmax(-1, keepdim=True), -1.)      # two wires, not twice the same
            top = v.topk(min(k, v.shape[-1]), -1).indices; s.keep[l] = torch.zeros_like(v).scatter_(-1, top, 1.)
    def mix(s): out = [w * k for w, k in zip(s.wires, s.keep)]; return [w / w.abs().sum(-1, keepdim=True).clamp(min=1.) for w in out]
    def forward(s, x):
        B, T = x.shape; W = s.mix(); z = [x.new_zeros(B, s.m) for _ in range(s.L)]; ys = []; al, be = s.al * s.ma, s.be * s.mb
        for t in range(T):
            src = x[:, t, None]
            for l in range(s.L):
                f = phi(src @ W[l][0].T, src @ W[l][1].T); a = RHO * clip((f * al[l]).sum(-1)); b = clip((f * be[l]).sum(-1)); old = z[l]; z[l] = a * old + (1 - a.abs()) * b; src = torch.cat([src, torch.stack([z[l], old], -1).flatten(1)], 1)
            ys.append(src[:, 1::2] @ (s.c * s.mc) + s.d)
        return torch.stack(ys, 1)

class Gru(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.g = torch.nn.GRU(1, n, batch_first=True); s.o = torch.nn.Linear(n, 1)
    def forward(s, x): return s.o(s.g(x[..., None])[0])[..., 0]
class Relu(torch.nn.Module):                                              # the ordinary network of INV-03
    def __init__(s, n, m): super().__init__(); s.i = torch.nn.Linear(n + 1, m); s.o = torch.nn.Linear(m, n); s.y = torch.nn.Linear(n, 1); s.n = n; s.o.weight.data *= .5
    def forward(s, x):
        h = x.new_zeros(len(x), s.n); ys = []
        for t in range(x.shape[1]): h = s.o(torch.relu(s.i(torch.cat([h, x[:, t, None]], 1)))); ys.append(s.y(h)[:, 0])
        return torch.stack(ys, 1)

def export(g):
    """The units as numbers: wires (p, q; 0 is the input, 2k + 1 the new number of unit k, 2k + 2 its old one), their weights, the two quadratics; and the answer."""
    W = g.mix(); U = []
    for l in range(g.L):
        for i in range(g.m):
            e = [(int(w[i].abs().argmax()), float(w[i][w[i].abs().argmax()].detach())) for w in W[l]]; U.append(dict(p=e[0][0], q=e[1][0], wp=e[0][1], wq=e[1][1], a=(g.al * g.ma)[l, i].tolist(), b=(g.be * g.mb)[l, i].tolist()))
    return dict(rho=RHO, units=U, c=(g.c * g.mc).tolist(), d=float(g.d.detach()))

def run(N, x):
    """The exported network, with other code. x: runs, times."""
    z = np.zeros((2 * len(N["units"]) + 1, len(x))); out = []; cl = lambda v: np.clip(v, -1, 1); poly = lambda k, p, q: k[0] + k[1] * p + k[2] * q + k[3] * p * q + k[4] * p * p + k[5] * q * q; c = np.array(N["c"])
    for t in range(x.shape[1]):
        z[0] = x[:, t]; z[2::2] = z[1::2]
        for i, u in enumerate(N["units"]): p, q = u["wp"] * z[u["p"]], u["wq"] * z[u["q"]]; a = N["rho"] * cl(poly(u["a"], p, q)); z[2 * i + 1] = a * z[2 * i + 2] + (1 - abs(a)) * cl(poly(u["b"], p, q))
        out.append(c @ z[1::2] + N["d"])
    return np.stack(out, 1)

def bounds(N, P, more=1., plus=0.):
    """For every stream of any length: how far each unit of P can be from that of N, and the answers. One look at each unit."""
    E = []; at = lambda j: E[(j - 1) // 2] if j else 0.
    for u, v in zip(N["units"], P["units"]):
        ep, eq = (abs(v[w]) * at(u[s]) + abs(u[w] - v[w]) if u[s] == v[s] else abs(u[w]) + abs(v[w]) for s, w in (("p", "wp"), ("q", "wq")))
        far = lambda k, j: sum(abs(s - t) for s, t in zip(k, j)) + (abs(j[1]) + abs(j[3]) + 2 * abs(j[4])) * ep + (abs(j[2]) + abs(j[3]) + 2 * abs(j[5])) * eq
        da, db = N["rho"] * far(u["a"], v["a"]), far(u["b"], v["b"]); A = N["rho"] * min(1, sum(map(abs, u["a"]))); E.append(min(2., (db + 2 * da / (1 - A)) * more + plus))
    return E, sum(abs(k) * e + abs(c - k) for c, k, e in zip(N["c"], P["c"], E)) + abs(N["d"] - P["d"])

def used(P):
    """Units that the answer needs."""
    need = {i + 1 for i, c in enumerate(P["c"]) if c}
    for i in range(len(P["units"]), 0, -1):
        if i in need: u = P["units"][i - 1]; need |= {(u[s] + 1) // 2 for s, w, at in (("p", "wp", (1, 3, 4)), ("q", "wq", (2, 3, 5))) if u[w] and any(u[k][j] for k in "ab" for j in at)}
    return need - {0}
def terms(P): n = used(P); return sum(sum(1 for k in ("a", "b") for v in P["units"][i - 1][k] if v) for i in n) + sum(1 for c in P["c"] if c)

def simplify(N, limit, grid=1e-3):
    """Shorter while the bound for every stream allows it: numbers with few digits, and then small terms out, one by one, the one that costs least first."""
    import copy
    r = lambda v: round(round(v / grid) * grid, 6); P = dict(rho=N["rho"], units=[dict(u, wp=r(u["wp"]), wq=r(u["wq"]), a=[r(v) for v in u["a"]], b=[r(v) for v in u["b"]]) for u in N["units"]], c=[r(v) for v in N["c"]], d=r(N["d"]))
    if bounds(N, P)[1] > limit: return None
    live = lambda: [(k, i, j) for i in sorted(used(P)) for k in "ab" for j in range(6) if P["units"][i - 1][k][j]] + [("w" + s, i, 0) for i in sorted(used(P)) for s in "pq" if P["units"][i - 1]["w" + s]] + [("c", i, 0) for i, c in enumerate(P["c"], 1) if c]
    def put(t, v):
        k, i, j = t
        if k == "c": old, P["c"][i - 1] = P["c"][i - 1], v
        elif k[0] == "w": old, P["units"][i - 1][k] = P["units"][i - 1][k], v
        else: old, P["units"][i - 1][k][j] = P["units"][i - 1][k][j], v
        return old
    while True:
        cost = []
        for t in live(): old = put(t, 0.); cost.append((bounds(N, P)[1], t)); put(t, old)
        cost = sorted(c for c in cost if c[0] <= limit); done = 0
        for _, t in cost[:max(1, len(cost) // 8)]:
            old = put(t, 0.)
            if bounds(N, P)[1] <= limit: done += 1
            else: put(t, old)
        if not done: return P
