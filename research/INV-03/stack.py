"""INV-03 (theory/COMMON.md): networks of several layers, trained on laws that remember one number in each link of a chain, to prove them one layer at a time.
Usage: python stack.py '{"out": "stack_dev", "depths": [2, 3, 4], "laws": 2, "seed": 1}'    (torch, cloud only)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import enough as E

KINDS = {"tanh": (1, 6, 1, 6), "gru": (2, 4, 3, 4), "lstm": (3, 6, 2, 3)}    # number in enough.code, memory of a layer, blocks of units, and units of a block


def law(depth, rng):
    """One number for each link: next = keep * itself + (1 - |keep|) * what it is given. The answer is the last one, made about as large as 1."""
    links = [(float(rng.uniform(.3, .8) * rng.choice([1, 1, -1])), "x" if i == 0 else str(rng.choice(["a", "ax", "a+x", "aa"]))) for i in range(depth)]
    y = follow(links, 1., np.random.default_rng(5).uniform(-1, 1, (4000, 40)))
    return dict(links=links, size=float(1 / abs(y).max()))


def follow(links, size, x):
    z, y = [0. * x[:, 0] for _ in links], []
    for t in range(x.shape[1]):
        a = x[:, t]
        for i, (k, how) in enumerate(links):
            z[i] = k * z[i] + (1 - abs(k)) * {"x": a, "a": a, "ax": a * x[:, t], "a+x": (a + x[:, t]) / 2, "aa": 2 * a * a - 1 if i == 1 else a * a}[how]
            a = z[i]
        y.append(size * a)
    return np.stack(y, 1)


def layers(kind, net):
    """The step of each layer: (its memory, all the memory of the layer before) -> its memory."""
    n, m = KINDS[kind][:2]
    eye = net["c"].new_ones(m).diag() if hasattr(net["c"], "new_ones") else np.eye(m)
    return [E.code((net[f"W{i}"], net[f"X{i}"], net[f"b{i}"], eye, 0. * eye[0], None, None, None, n)) for i in range(sum(q[0] == "W" for q in net))]


def together(steps, m):
    """All the layers as one step."""
    def stage(i):
        def f(h, x):
            new = steps[i](h[i * m:(i + 1) * m], h[(i - 1) * m:i * m] if i else x)
            return E.join(*([h[:i * m]] if i else []), new, *([h[(i + 1) * m:]] if i < len(steps) - 1 else []))
        return f

    def step(h, x):
        for i in range(len(steps)):
            h = stage(i)(h, x)
        return h
    return step


def opened(r):
    net = {q: np.array(v) for q, v in r["net"].items()}
    return layers(r["kind"], net), net["c"], float(net["d"][0])


def train(job):
    kind, rule, seed, steps = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    E.NUMBERS.update(tanh=torch.tanh, logistic=torch.sigmoid)
    E.join = lambda *q: torch.cat(q)
    t0, rng, depth, (_, m, blocks, n) = time.perf_counter(), np.random.default_rng(seed), len(rule["links"]), KINDS[kind]
    units = {"tanh": m, "gru": 3 * m, "lstm": 4 * n}[kind]

    def loss(p, runs):
        x = np.random.default_rng(rng.integers(2 ** 62)).uniform(-1, 1, (runs, 16))
        x[::4] = np.sign(x[::4])
        y, x = torch.tensor(follow(rule["links"], rule["size"], x)), torch.tensor(x)
        h, step, e = torch.zeros(depth * m, runs, dtype=torch.float64), together(layers(kind, p), m), 0.
        for t in range(16):
            h = step(h, x[None, :, t])
            e = e + ((p["c"] @ h[-m:] + p["d"][0] - y[:, t]) ** 2).mean()
        return e / 16

    def start():
        p = {"c": torch.randn(m, dtype=torch.float64) * .4, "d": torch.zeros(1, dtype=torch.float64)}
        for i in range(depth):
            k = m if i else 1
            p |= {f"W{i}": torch.randn(units, m, dtype=torch.float64) * .4, f"X{i}": torch.randn(units, k, dtype=torch.float64) * (k + 1) ** -.5, f"b{i}": torch.randn(units, dtype=torch.float64) * .2}
        return {q: v.requires_grad_() for q, v in p.items()}

    def learn(p, steps):
        o = torch.optim.Adam(p.values(), 1e-2)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            o.zero_grad()
            loss(p, 256).backward()
            o.step()
            plan.step()
        return p
    p = learn(min([learn(start(), steps // 15) for _ in range(3)], key=lambda q: float(loss(q, 4000).detach())), steps)
    r = dict(kind=kind, rule=rule, seed=seed, net={q: v.detach().numpy().tolist() for q, v in p.items()})
    E.NUMBERS.update(tanh=np.tanh, logistic=lambda v: 1 / (1 + np.exp(-v)))
    E.join = lambda *q: np.concatenate(q)
    steps, c, d = opened(r)
    x = np.random.default_rng(9).uniform(-1, 1, (10000, 40))
    x[::4] = np.sign(x[::4])
    h, far, step = np.zeros((depth * m, len(x))), 0., together(steps, m)
    y = follow(rule["links"], rule["size"], x)
    for t in range(40):
        h = step(h, x[None, :, t])
        far = max(far, float(abs(c @ h[-m:] + d - y[:, t]).max()))
    return r | dict(error=far, seconds=round(time.perf_counter() - t0))


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    where = Path(__file__).parent / "results" / f"{job['out']}.json"
    todo = []
    for depth in job["depths"]:
        for i in range(job["laws"]):
            rule = law(depth, np.random.default_rng([job["seed"], depth, i]))
            todo += [(kind, rule, [job["seed"], depth, i, j], job.get("steps", 6000)) for j, kind in enumerate(KINDS)]
    with Pool(job.get("threads", 16)) as P:
        rows = []
        for r in P.imap_unordered(train, todo[::-1], chunksize=1):
            rows.append(r)
            print(f"{r['kind']:5s} {r['seed']} error {r['error']:.4f} {r['seconds']} s", flush=True)
            where.write_text(json.dumps(sorted(rows, key=lambda r: r["seed"])), encoding="utf8")
