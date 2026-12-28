"""python judge.py qrnncheck : the four criteria of README.md for the programs of short.py."""
import json, sys
from fractions import Fraction as F
import numpy as np, torch
from short import HERE, K, TEACHER, go, put, text, take
import open as old, qcert  # noqa: E401
def load(name):
    a = np.load(HERE / "results" / f"{name}.npz"); return [(a[f"W{j}"], a[f"b{j}"]) for j in range(3)]
def follows(net, teacher, te, n=200, L=512):
    kl, same, tot = 0., 0, 0
    with torch.no_grad():
        for i in range(0, n, 25):
            x = torch.tensor(te[np.arange(i, i + 25)[:, None] * L + np.arange(L)]); a, b = go(teacher, x)[0].log_softmax(-1), go(net, x)[0].log_softmax(-1); kl += (a.exp() * (a - b)).sum().item(); same += (a.argmax(-1) == b.argmax(-1)).sum().item(); tot += x.numel()
    return kl / tot, same / tot
def often(net, teacher, te, N=20000, L=128, risk=1e-3):
    """`Decompile.rate`: places drawn one by one, each read from an empty memory. How often both say the same next letter, and how often at least."""
    at = np.random.default_rng(21).integers(0, len(te) - L, N); same = 0
    with torch.no_grad():
        for i in range(0, N, 200): x = torch.tensor(te[at[i:i + 200][:, None] + np.arange(L)]); same += (go(teacher, x)[0][:, -1].argmax(-1) == go(net, x)[0][:, -1].argmax(-1)).sum().item()
    return dict(cases=N, seen=same / N, at_least=same / N - float(np.sqrt(np.log(1 / risk) / (2 * N))), risk=risk)
def proved(check, N, limit=F(1, 10), wrong=8):
    m = N[1][0].shape[1] // 2; g = np.random.default_rng(8)
    for d in range(1, 9):
        P = [(W.round(d), b.round(d)) for W, b in N]; q = old.bounds(N, P, m, K)
        if q and q[1] <= limit: break
    else: return dict(digits=None)
    yes = qcert.ask(check, N, P, m, K, *q); no = []
    for _ in range(wrong):
        Q = [(W.copy(), b.copy()) for W, b in P]; W = Q[int(g.integers(3))][0]; at = np.argwhere(W); i, j = at[g.integers(len(at))]; W[i, j] = round(W[i, j] + 10. ** (1 - d), d); no.append(qcert.ask(check, N, Q, m, K, *q)[0])
    return dict(digits=d, eps=float(q[1]), lean=yes[0], seconds=yes[2], wrong_accepted=sum(no), wrong=wrong)
class Run:
    """The network letter by letter, with one unit changed. State: the two memories and the first layer one letter before."""
    def __init__(s, net): s.net = net; s.m = net.o.weight.shape[1] // 2
    def step(s, now, before, st, patch=None):
        h1, h2, old = st; m = s.m
        def layer(l, a, h): z, f = l(a).chunk(2, -1); f = torch.sigmoid(f); return f * h + (1 - f) * torch.tanh(z)
        new = layer(s.net.l[0], torch.cat([now, before], -1), h1)
        if patch and patch[0] == 0: new = new.clone(); new[patch[1], patch[2]] = patch[3]
        h2 = layer(s.net.l[1], torch.cat([new, old], -1), h2)
        if patch and patch[0] == 1: h2 = h2.clone(); h2[patch[1], patch[2]] = patch[3]
        return s.net.o(torch.cat([new, h2], -1)), (new, h2, new)
def effects(net, a, b, at=60, after=4):
    """For each unit: how the logits change, at that letter and in the next ones, if in text a the unit has the value of text b. Texts: (B, at + after)."""
    r = Run(net); one = torch.nn.functional.one_hot(torch.cat([a, b]).long(), K).to(net.o.weight.dtype); B = len(a); zero = torch.zeros(2 * B, r.m, dtype=one.dtype); st = (zero, zero, zero); prev = torch.zeros_like(one[:, 0])
    with torch.no_grad():
        for t in range(at): _, st = r.step(one[:, t], prev, st); prev = one[:, t]
        _, there = r.step(one[:, at], prev, st); value = [there[0][B:], there[1][B:]]; st = tuple(q[:B] for q in st); prev, one = prev[:B], one[:B]; plain, s0, p0 = [], st, prev
        for t in range(at, at + after): y, s0 = r.step(one[:, t], p0, s0); p0 = one[:, t]; plain.append(y)
        out = []
        for L in (0, 1):
            for u in range(0, r.m, 32):
                units = torch.arange(u, min(u + 32, r.m)); n = len(units); rep = lambda q: q.repeat(n, 1); who = torch.arange(n * B); which = units.repeat_interleave(B); s1, p1, d = tuple(map(rep, st)), rep(prev), []
                for t in range(at, at + after):
                    now = rep(one[:, t]); y, s1 = r.step(now, p1, s1, (L, who, which, value[L][:, units].T.reshape(-1)) if t == at else None); p1 = now; d.append(y - rep(plain[t - at]))
                d = torch.stack(d, 1); out.append((d - d.mean(-1, keepdim=True)).reshape(n, -1))
    return torch.cat(out).numpy()
def causal(net, teacher, te):
    g = np.random.default_rng(12); x = torch.tensor(te[g.integers(0, len(te) - 64, (2, 24))[..., None] + np.arange(64)]); a, b = effects(teacher, *x), effects(net, *x); use = np.flatnonzero(np.sqrt((a ** 2).mean(1)) >= np.quantile(np.sqrt((a ** 2).mean(1)), .1))
    c = lambda p, q: float((p @ q) / np.sqrt((p @ p) * (q @ q) + 1e-30)); mix = g.permutation(use); r = np.array([c(a[u], b[u]) for u in use]); k = np.array([c(a[u], b[v]) for u, v in zip(use, mix)])
    return dict(units=len(use), median=float(np.median(r)), over_8=float((r >= .8).mean()), layers=[float(np.median(r[use < 256])), float(np.median(r[use >= 256]))], control=float(np.median(k)), answers=float(c(a[use].ravel(), b[use].ravel())))
def main(check, *names):
    torch.set_num_threads(4); te = text.data()[2]; T = torch.load(TEACHER); teacher = put([(W.numpy(), b.numpy()) for W, b in T], torch.float64); base = text.loss(teacher, te); print("network", base, "itself", causal(teacher, teacher, te)["median"], flush=True)
    for n in names:
        N = load(n); net = put(N, torch.float64); kl, same = follows(net, teacher, te); r = dict(name=n, network=base, test=text.loss(net, te), kl=kl, same_letter=same, terms=[int((W != 0).sum(1).max()) for W, _ in N], numbers=int(sum((W != 0).sum() + b.size for W, b in N)), dead=[int((np.abs(N[2][0][:, :256]).sum(0) + sum(np.abs(N[1][0][:, k:k + 256]).sum(0) for k in (0, 256)) == 0).sum()), int((np.abs(N[2][0][:, 256:]).sum(0) == 0).sum())], often=often(net, teacher, te), causal=causal(net, teacher, te), proof=proved(check, N))
        (HERE / "results" / f"judge_{n}.json").write_text(json.dumps(r, indent=1)); print(json.dumps(r), flush=True)
if __name__ == "__main__": main(*sys.argv[1:])
