"""python text.py '{"kind": "qrnn", "price": 0.01, "steps": 6000, "out": "x.json"}' : a language model of letters, trained on the source of the Python that runs this.
Two quasi-recurrent layers. The copy (few digits, small numbers out) says each logit within eps of the network, so on ANY text of any length its loss is within 2 eps nats a letter.
The bound is `mix`, theory/Theory/Cascade.lean; its numbers are made here with floats."""
import json, os, sys, sysconfig, time, zlib
from pathlib import Path
import numpy as np, torch
F = torch.nn.functional; K = 96
def data():
    """Files, and not lines, are kept apart: 5 % to validate and 5 % to test."""
    out = [[], [], []]; root = Path(sysconfig.get_paths()["stdlib"])
    for f in sorted(root.rglob("*.py")):
        if "site-packages" in f.parts: continue
        b = np.frombuffer(f.read_bytes(), np.uint8); v = np.where(b == 10, 95, np.where((b >= 32) & (b < 127), b - 32, 31)); h = zlib.crc32(str(f.relative_to(root)).encode()) % 100; out[1 if h < 5 else 2 if h < 10 else 0].append(v)
    return [np.concatenate(o) for o in out]
class Net(torch.nn.Module):
    def __init__(s, kind, n, layers=2):
        super().__init__(); s.kind, s.n = kind, n; L = torch.nn.Linear
        if kind == "gru": s.g = torch.nn.GRU(K, n, batch_first=True); s.o = L(n, K)
        else: s.l = torch.nn.ModuleList(L(2 * (n if i else K), 2 * n) for i in range(layers)); s.o = L(layers * n, K)
    def forward(s, x):
        y = F.one_hot(x.long(), K).to(s.o.weight.dtype)
        if s.kind == "gru": return s.o(s.g(y)[0])
        all_ = []
        for l in s.l:
            z, f = l(torch.cat([y, F.pad(y[:, :-1], (0, 0, 1, 0))], -1)).chunk(2, -1); z, f = torch.tanh(z).unbind(1), torch.sigmoid(f).unbind(1); h = torch.zeros_like(z[0]); out = []
            for a, b in zip(f, z): h = torch.lerp(b, h, a); out.append(h)
            y = torch.stack(out, 1); all_.append(y)
        return s.o(torch.cat(all_, -1))
    def price(s, d=1e-4):
        E, keep = None, []
        for l in s.l:
            W, b = l.weight.abs(), l.bias
            if E is None: e = W.new_full((len(W),), 3 * d); top = pairs(l.weight)
            else: e = W @ torch.cat([E, E]) + d * (W.shape[1] + 1); top = W.sum(1)
            dz, df = e.chunk(2); E = dz + df / 2 * (1 + torch.exp((top + b).chunk(2)[1].clamp(max=60))); keep.append(E)
        return (s.o.weight.abs() @ torch.cat(keep)).mean() / d + s.o.weight.shape[1]
def pairs(W): return W[:, :K].amax(1) + W[:, K:].amax(1)                     # one letter now and one before: only one number of each block counts
def bound(N, P):
    """N, P: lists of (weights, bias). How far any logit can be, for every text of every length."""
    E, keep = None, []
    for (W, b), (V, c) in zip(N[:-1], P[:-1]):
        d = (pairs(abs(W - V)) if E is None else abs(V) @ torch.cat([E, E]) + abs(W - V).sum(1)) + abs(b - c); top = pairs(W) if E is None else abs(W).sum(1); dz, df = d.chunk(2)
        E = torch.minimum(dz + df / 2 * (1 + torch.exp((top + b).chunk(2)[1])), torch.tensor(2., dtype=W.dtype)); keep.append(E)
    return float((abs(P[-1][0]) @ torch.cat(keep) + abs(N[-1][0] - P[-1][0]).sum(1) + abs(N[-1][1] - P[-1][1])).max()) * (1 + 1e-6)
def loss(net, v, long=512, most=400):
    n = min(most, (len(v) - 1) // long); x = torch.tensor(v[: n * long + 1]); tot = []
    with torch.no_grad():
        for i in range(0, n, 50): j = min(n, i + 50); q = torch.stack([x[k * long:k * long + long + 1] for k in range(i, j)]); tot.append((F.cross_entropy(net(q[:, :-1]).flatten(0, 1), q[:, 1:].flatten(), reduction="sum").item(), q[:, 1:].numel()))
    return sum(a for a, _ in tot) / sum(b for _, b in tot)
if __name__ == "__main__":
    a = json.loads(sys.argv[1]); torch.set_num_threads(a.get("threads", 5)); torch.manual_seed(a.get("seed", 0)); g = np.random.default_rng(a.get("seed", 0)); tr, va, te = data(); net = Net(a["kind"], a.get("n", 256)); size = sum(p.numel() for p in net.parameters())
    print(len(tr), len(va), len(te), "letters;", size, "numbers", flush=True); o = torch.optim.Adam(net.parameters(), lr=2e-3); t0 = time.time(); B, T = 32, 128
    for i in range(a["steps"]):
        for q in o.param_groups: q["lr"] = 2e-3 * min(1, i / 100) * (.5 * (1 + np.cos(np.pi * i / a["steps"])) + .01)
        s = g.integers(0, len(tr) - T - 1, B)[:, None] + np.arange(T + 1); x = torch.tensor(tr[s]); l = F.cross_entropy(net(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        if i % 500 == 0: print(i, f"train {l.item():.3f} price {net.price().item() if a['kind'] != 'gru' else 0:.3g} {time.time() - t0:.0f}s", flush=True)
        if a.get("price"): l = l + a["price"] * torch.log(net.price())
        o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
    net = net.double(); r = dict(a, numbers=size, seconds=time.time() - t0, valid=loss(net, va), test=loss(net, te), copies=[]); print(f"valid {r['valid']:.4f} test {r['test']:.4f} nats a letter", flush=True)
    if a["kind"] != "gru":
        mats = [*net.l, net.o]; N = [(m.weight.data.clone(), m.bias.data.clone()) for m in mats]; torch.save(N, a["out"] + ".pt")
        def copy(P):
            for m, (W, b) in zip(mats, P): m.weight.data, m.bias.data = W, b
            v = loss(net, te); [setattr(m.weight, "data", W) or setattr(m.bias, "data", b) for m, (W, b) in zip(mats, N)]; return v
        for digits in range(1, 13):
            P = [(W.round(decimals=digits), b.round(decimals=digits)) for W, b in N]; e = bound(N, P); q = dict(digits=digits, eps=e, left=sum(int((W != 0).sum() + (b != 0).sum()) for W, b in P), test=copy(P)); r["copies"].append(q); print(q, flush=True)
            if e < .01: break
        for want in (.05, .5):                                                # the most numbers out within `want`
            lo, hi = -14., 0.; cut = lambda t: [(W * (abs(W) > 10 ** t), b) for W, b in N]
            for _ in range(25): m = (lo + hi) / 2; lo, hi = (m, hi) if bound(N, cut(m)) <= want else (lo, m)
            P = cut(lo); q = dict(want=want, eps=bound(N, P), left=sum(int((W != 0).sum()) for W, _ in P), test=copy(P)); r["copies"].append(q); print(q, flush=True)
    json.dump(r, open(a["out"], "w"), indent=0)
