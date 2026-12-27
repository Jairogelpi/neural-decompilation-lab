"""INV-03 (theory/COMMON.md, section 17): is the number of the program inside the network, and does the network use it?
The program came only from answers. Here the memory of the network is opened. Two pasts p and q. In the memory after p, only what says the number of the program is changed for what it says after q:
  h' = h_p + U (V h_q - V h_p),   V: memory -> numbers, U: numbers -> memory, V U = 1: as many directions as numbers has the program.
If the program is how the network computes, then for every future the network answers from h' what the PROGRAM says from the numbers of q. And if all the rest is changed and that is not (h_q + U (V h_p - V h_q)), it still answers what the program says from the numbers of p.
V and U are looked for with some pasts and tested with others, by the bound of ask.py: new pairs of pasts, and the largest distance seen. Rivals: other directions, as many, chosen at random; and those of most movement (PCA).
Usage: python swap.py '{"nets": "ask_eval", "first": 0, "last": 1}'    (torch, cloud only)"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import ask
import enough as E
import kinds
import recent
import two

D = torch.float64


def machine(r):
    """step(h, x), answer(h), first memory: with torch, runs x memory."""
    if r["kind"] in ask.BIG:
        net = ask.BIG[r["kind"]](1).double()
        net.load_state_dict({k: torch.tensor(v, dtype=D) for k, v in r["net"].items()})
        for q in net.parameters():
            q.requires_grad_(False)
        lstm = "LSTM" in r["kind"]

        def step(h, x):
            parts = [q.reshape(-1, 2, 64).transpose(0, 1).contiguous() for q in h.split(128, 1)]
            _, s = net.r(x[:, None, None], tuple(parts) if lstm else parts[0])
            return torch.cat([q.transpose(0, 1).reshape(-1, 128) for q in (s if lstm else [s])], 1)
        return step, lambda h: net.out(h[:, 64:128])[:, 0], torch.zeros(1, 256 if lstm else 128, dtype=D)
    if isinstance(r["net"], list):
        W, X, b, V, o, c, off, first, k = [torch.tensor(np.array(q), dtype=D) if isinstance(q, list) else q for q in r["net"]]
        f = E.code((W, X, b, V, o, None, None, None, k)) if k else lambda h, x: V @ torch.relu(W @ h + X[:, None] @ x + b[:, None]) + o[:, None]
        return lambda h, x: f(h.T, x[None]).T, lambda h: h @ c + off, first[None]
    p = {q: torch.tensor(np.array(v), dtype=D) for q, v in r["net"].items()}
    f = (two if r["kind"] in two.SIZE else kinds).step_of(r["kind"], p)
    return lambda h, x: f(h.T, x[None]).T, lambda h: h @ p["c"][:, 0] + p["d"][0, 0], p["u"][:, 0][None]


def numbers(lines):
    """step(z, x), answer(z, x), start of the printed program."""
    names, z0, out, laws = recent.read(lines)

    def formula(F, z, x):
        v = dict(zip(names, z.T)) | {"x": x}
        return sum((a * torch.stack([v[n] ** k for n, k in e.items()]).prod(0) if e else a * torch.ones_like(x)) for a, e in F)
    return lambda z, x: torch.stack([formula(F, z, x) for F in laws], 1).clip(-1.5, 1.5) if len(names) else z, lambda z, x: formula(out, z, x), torch.tensor(z0, dtype=D)[None]


def after(f, h, X):
    for t in range(X.shape[1]):
        h = f(h, X[:, t])
    return h


def pasts(rng, many):
    """Pasts of 1 to 24 inputs: the shorter ones wait at the start."""
    x, _ = ask.streams(rng, many, 24, 1)
    return torch.tensor(x), torch.tensor(rng.integers(1, 25, many))


def ends(f, h, X, long):
    h, out = h.expand(len(X), -1), None
    for t in range(X.shape[1]):
        new = f(h, X[:, t])
        h = torch.where((t >= X.shape[1] - long)[:, None], new, h)
    return h


def look(net, prog, seed, many, ahead=8):
    """Two sets of pasts, their memories and numbers, one future for each pair."""
    rng = np.random.default_rng(seed)
    a, b = pasts(rng, many), pasts(rng, many)
    F = torch.tensor(ask.streams(rng, many, ahead, 1)[0])
    return *[ends(net[0], net[2], *q) for q in (a, b)], *[ends(prog[0], prog[2], *q) for q in (a, b)], F


def follow(net, h, F):
    out = []
    for t in range(F.shape[1]):
        h = net[0](h, F[:, t])
        out.append(net[1](h))
    return torch.stack(out, 1)


def said(prog, z, F):
    out = []
    for t in range(F.shape[1]):
        out.append(prog[1](z, F[:, t]))
        z = prog[0](z, F[:, t])
    return torch.stack(out, 1)


def changed(net, prog, V, U, data):
    """Distance to the program after the number is changed, and after all but the number is changed."""
    p, q, zp, zq, F = data
    d = (q - p) @ V.T @ U.T
    return (follow(net, p + d, F) - said(prog, zq, F)).abs(), (follow(net, q - d, F) - said(prog, zp, F)).abs()


def directions(net, prog, seed, rounds=1500):
    """V and U: from the line that best says the numbers, and Adam on what the network answers after the change."""
    p, q, zp, zq, F = data = look(net, prog, seed, 6000)
    h, z = torch.cat([p, q]), torch.cat([zp, zq])
    m, s = h.mean(0), h.std(0).clip(min=1e-3 * float(h.std(0).max()))
    A = (h - m) / s
    C = torch.linalg.solve(A.T @ A + 1e-4 * len(A) * torch.eye(A.shape[1], dtype=D), A.T @ (z - z.mean(0)))
    G = torch.linalg.lstsq(z - z.mean(0), A).solution
    V, U = C.T.clone().requires_grad_(), G.T.clone().requires_grad_()
    o, rng, best = torch.optim.Adam([V, U], 3e-3), np.random.default_rng(seed), (np.inf, None)
    plan = torch.optim.lr_scheduler.OneCycleLR(o, 1e-2, total_steps=rounds)
    use = lambda: (V / s, (U @ torch.linalg.inv(V @ U)) * s[:, None])          # V U = 1
    hard = torch.arange(0)
    for i in range(rounds):
        k = torch.cat([torch.tensor(rng.integers(0, 6000, 256)), hard])
        a, b = changed(net, prog, *use(), [v[k] for v in data])
        e = torch.cat([a, b], 1)
        o.zero_grad()
        ((e ** 8).mean() + 1e-24).pow(1 / 8).backward()
        torch.nn.utils.clip_grad_norm_([V, U], 1.)
        o.step()
        plan.step()
        hard = k[e.detach().max(1).values.argsort(descending=True)[:64]].unique()
    return [v.detach() for v in use()]


def whole(r, lines, seed=0, many=207223):
    t0, net, prog = time.time(), machine(r), numbers(lines)
    d, n = prog[2].shape[1], net[2].shape[1]
    row = dict(kind=r["kind"], seed=r["seed"], memory=n, numbers=d)
    if d == 0:
        return row | dict(why="the program remembers nothing")
    V, U = directions(net, prog, 1)
    rng = torch.Generator().manual_seed(0)
    test = [look(net, prog, [seed, 5, i], 20000 if i < many // 20000 else many % 20000) for i in range(many // 20000 + 1)]
    worst = lambda V, U, some=test: [float(torch.cat([changed(net, prog, V, U, q)[k].max(1).values for q in some]).max()) for k in (0, 1)]
    row["changed"], row["rest changed"] = worst(V, U)
    p, q, zp, zq, F = test[0]
    row["nothing changed"] = float((follow(net, p, F) - said(prog, zq, F)).abs().max(1).values.quantile(.5))
    row["changed, usual"] = float(changed(net, prog, V, U, test[0])[0].max(1).values.quantile(.5))
    row["network to program"] = float((follow(net, p, F) - said(prog, zp, F)).abs().max())
    R = [torch.linalg.qr(torch.randn(n, d, dtype=D, generator=rng))[0] for _ in range(20)]
    row["random directions, usual"] = float(np.median([float(changed(net, prog, v.T, v, test[0])[0].max(1).values.quantile(.5)) for v in R]))
    S = torch.linalg.svd(p - p.mean(0), full_matrices=False)[2][:d]
    row["most movement"] = worst(S, S.T, test[:1])
    row["part of the movement"] = float((((p - p.mean(0)) @ V.T @ U.T) ** 2).sum() / ((p - p.mean(0)) ** 2).sum())
    return row | dict(pairs=many, seconds=round(time.time() - t0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    E.NUMBERS.update(tanh=torch.tanh, logistic=torch.sigmoid, softmax=lambda v: torch.softmax(v, 0), relu=torch.relu)
    E.join = lambda *q: torch.cat(q)
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    found = {(r["kind"], tuple(r["seed"]), r["modes"]): r for r in json.loads((where / f"{job.get('found', 'ask_eval_found')}.json").read_text(encoding="utf8"))}
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        f = found[r["kind"], tuple(r["seed"]), 1]
        print(json.dumps(dict(law=r["seed"][1], sampled=f["worst"], terms=f["terms"]) | whole(r, f["program"], many=job.get("many", 207223))), flush=True)
