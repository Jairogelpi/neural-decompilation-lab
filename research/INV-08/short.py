"""python short.py near|free|alone|eight [steps] : a letter model of INV-05 loses its terms little by little, until each drive and each gate is a constant and 3 terms. The design is in README.md."""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "INV-04"), str(HERE.parent / "INV-05")]
import text  # noqa: E402
TEACHER = HERE.parent / "INV-05/results/letters_0.json.pt"; K = text.K
def put(N, kind=torch.float32):
    """A network from its weights: [(W, b)] of the two layers and of the answer."""
    net = text.Net("qrnn", N[0][0].shape[0] // 2).to(kind)
    for m, (W, b) in zip([*net.l, net.o], N): m.weight.data, m.bias.data = torch.as_tensor(np.array(W)).to(kind).clone(), torch.as_tensor(np.array(b)).to(kind).clone()
    return net
def take(net): return [(m.weight.detach().double().numpy().copy(), m.bias.detach().double().numpy().copy()) for m in (*net.l, net.o)]
def go(net, x):
    """The logits, and the units of each layer."""
    y = F.one_hot(x.long(), K).to(net.o.weight.dtype); all_ = []
    for l in net.l:
        z, f = l(torch.cat([y, F.pad(y[:, :-1], (0, 0, 1, 0))], -1)).chunk(2, -1); z, f = torch.tanh(z).unbind(1), torch.sigmoid(f).unbind(1); h = torch.zeros_like(z[0]); out = []
        for a, b in zip(f, z): h = torch.lerp(b, h, a); out.append(h)
        y = torch.stack(out, 1); all_.append(y)
    return net.o(torch.cat(all_, -1)), all_
def cut(net, keep, usual):
    """In each row only the terms with the largest weight times the usual size of what it multiplies."""
    for m, k, u in zip((*net.l, net.o), keep, usual):
        if k < m.weight.shape[1]: s = m.weight.data.abs() * u; m.weight.data *= s >= s.topk(k, 1).values[:, -1:]
def main(name, steps=6000, threads=2, seed=0):
    torch.set_num_threads(threads); torch.manual_seed(seed); g = np.random.default_rng(100 + seed); tr = text.data()[0]; T = torch.load(TEACHER); teacher = put([(W.numpy(), b.numpy()) for W, b in T]); m = 256
    last = (8, 8, 64) if name == "eight" else (3, 3, 24); net = text.Net("qrnn", m) if name == "alone" else put([(W.numpy(), b.numpy()) for W, b in T]); full = (2 * K, 2 * m, 2 * m)
    o = torch.optim.Adam(net.parameters(), lr=2e-3); freq = torch.tensor(np.bincount(tr[:2000000], minlength=K) / 2e6).float().sqrt(); size = None; t0 = time.time(); B, L = 32, 128
    for i in range(steps):
        for q in o.param_groups: q["lr"] = 2e-3 * min(1, i / 100) * (.5 * (1 + np.cos(np.pi * i / steps)) + .01)
        x = torch.tensor(tr[g.integers(0, len(tr) - L - 1, B)[:, None] + np.arange(L + 1)]); y, h = go(net, x[:, :-1]); hs = torch.cat(h, -1)
        if name == "alone": l = F.cross_entropy(y.flatten(0, 1), x[:, 1:].flatten().long())
        else:
            with torch.no_grad(): ty, th = go(teacher, x[:, :-1]); th = torch.cat(th, -1)
            l = F.kl_div(y.log_softmax(-1), ty.log_softmax(-1), reduction="none", log_target=True).sum(-1).mean()
            if name != "free": l = l + .5 * ((hs - th) ** 2 / (th.var((0, 1)) + 1e-3)).mean()
        o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step()
        with torch.no_grad():
            now = hs.detach().pow(2).mean((0, 1)).sqrt(); size = now if size is None else .99 * size + .01 * now; a = min(1, i / (.6 * steps)); keep = [max(k, round(k * (f / k) ** (1 - a))) for k, f in zip(last, full)]
            cut(net, keep, (torch.cat([freq, freq]), torch.cat([size[:m], size[:m]]), size))
        if i % 500 == 0 or i == steps - 1: print(name, i, f"loss {l.item():.3f} keep {keep} {time.time() - t0:.0f}s", flush=True)
    net = net.double(); te = text.data()[2]; N = take(net); np.savez_compressed(HERE / "results" / f"{name}.npz", **{f"{c}{j}": v for j, w in enumerate(N) for c, v in zip("Wb", w)})
    r = dict(name=name, steps=steps, seconds=time.time() - t0, terms=[int((W != 0).sum(1).max()) for W, _ in N], numbers=int(sum((W != 0).sum() + b.size for W, b in N)), test=text.loss(net, te)); (HERE / "results" / f"{name}.json").write_text(json.dumps(r, indent=1)); print(r, flush=True)
if __name__ == "__main__": main(sys.argv[1], *map(int, sys.argv[2:]))
