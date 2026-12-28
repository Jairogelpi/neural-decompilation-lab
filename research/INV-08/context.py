"""python context.py : exploratory, on the text to validate. Is a unit short if the terms may be OTHERS in each letter? A constant and k terms in each drive, gate and logit of layers 2 and 3.
fixed: the same k terms always, those with the largest weight times how much its unit moves. context: in each letter the k that weigh most there. chance: k by chance in each letter. What is left out is put at its mean.
In layer 1 the inputs are two letters, so in each letter a constant and 2 terms are already everything."""
import json
import numpy as np, torch
from short import HERE, TEACHER, go, put, text
import torch.nn.functional as F
def pick(m, x, mean, dev, k, how, g):
    """The sums of a layer with k terms in each row; x: (places, inputs)."""
    W, base = m.weight, m.weight @ mean + m.bias
    if how == "fixed": s = W.abs() * dev; return (x - mean) @ (W * (s >= s.topk(k, 1).values[:, -1:])).T + base
    out = []
    for q in (x - mean).split(64):
        c = q[:, None] * W; s = c.abs() if how == "context" else torch.rand(c.shape, generator=g); out.append(c.gather(-1, s.topk(k, -1).indices).sum(-1) + base)
    return torch.cat(out)
def run(net, x, stats, k, how, where, g):
    """`where`: which sums are cut, 1 the second layer and 2 the logits. Each letter reads the true units of the layer before in the chosen cut, so the losses of the two layers do add up."""
    _, (h1, _) = go(net, x); a = torch.cat([h1, F.pad(h1[:, :-1], (0, 0, 1, 0))], -1); B, L, n = a.shape; mean, dev = stats
    s = pick(net.l[1], a.reshape(-1, n), torch.cat([mean[:256]] * 2), torch.cat([dev[:256]] * 2), k, how, g) if 1 in where else net.l[1](a.reshape(-1, n)); z, f = s.reshape(B, L, -1).chunk(2, -1); z, f = torch.tanh(z), torch.sigmoid(f); h, out = torch.zeros(B, 256), []
    for t in range(L): h = f[:, t] * h + (1 - f[:, t]) * z[:, t]; out.append(h)
    y = torch.cat([h1, torch.stack(out, 1)], -1).reshape(-1, 512); return (pick(net.o, y, mean, dev, k, how, g) if 2 in where else net.o(y)).reshape(B, L, -1)
def main():
    torch.set_num_threads(4); torch.set_grad_enabled(False); T = torch.load(TEACHER); net = put([(W.numpy(), b.numpy()) for W, b in T]); va = text.data()[1]; r = np.random.default_rng(31); at = lambda n, L: torch.tensor(va[r.integers(0, len(va) - L - 1, n)[:, None] + np.arange(L + 1)])
    h = torch.cat(go(net, at(200, 128)[:, :-1])[1], -1).reshape(-1, 512); stats = h.mean(0), h.std(0); x = at(16, 128); g = torch.Generator().manual_seed(5); loss = lambda y: float(F.cross_entropy(y[:, 32:].reshape(-1, y.shape[-1]), x[:, 33:].reshape(-1).long())); a = dict(network=loss(go(net, x[:, :-1])[0])); print(a, flush=True)
    for where in ((1,), (2,), (1, 2)):
        for k in (3, 10, 30, 100):
            for how in ("fixed", "context", "chance"): a[f"{where} {k} {how}"] = loss(run(net, x[:, :-1], stats, k, how, where, g))
            print(where, k, *(f"{h} {a[f'{where} {k} {h}']:.2f}" for h in ("fixed", "context", "chance")), flush=True)
    (HERE / "results/context.json").write_text(json.dumps(a, indent=1))
if __name__ == "__main__": main()
