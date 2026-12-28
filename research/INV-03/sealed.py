"""INV-03 (theory/UNIVERSAL.md): new networks of four kinds that learned laws nobody chose: the laws come from a seed.
Usage: python sealed.py '{"seed": 1, "laws": 4, "out": "sealed_dev"}'    (torch, cloud only)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gates import KINDS, play1

LENGTH, STEPS, BATCH, RATE, STARTS = 12, 15000, 256, 1e-2, 3
SIZE = dict(relu=(4, 24), tanh=(6, 6), gru=(4, 4), lstm=(3, 3))           # memory, units
ODD = ["abs", "sin", "max", "cube"]                                      # outputs that no program of degree 2 gives


def law(rng, odd):
    """A random law. Each variable keeps a part of itself, takes a part of the input or of an older variable, and perhaps a product. The output is a term or two of degree 1 or 2. Everything stays under 1."""
    d = int(rng.integers(1, 4))
    word = lambda c: float(np.round(c, 2))
    keep = [word(rng.choice([0., 1., 1.]) * rng.uniform(-.6, .6)) for _ in range(d)]
    twist = [word(rng.choice([0., 1.]) * rng.uniform(-.3, .3)) for _ in range(d)]
    source = ["x" if i == 0 else str(rng.choice(["x", "xx", "ab"[i - 1], "ab"[i - 1] + "x"])) for i in range(d)]
    names = ["a", "b", "c"][:d]
    terms = names + [p + q for i, p in enumerate(names) for q in names[i:] + ["x"]]
    out = list(rng.choice(terms, int(rng.integers(1, 3)), replace=False))
    if not any("abc"[d - 1] in t for t in out):
        out[0] = "abc"[d - 1]                                            # the last variable has to count
    size = [word(q) for q in rng.choice([-1, 1], len(out)) * rng.uniform(.4, 1., len(out))]
    rule = dict(d=d, keep=keep, twist=twist, source=source, out=[str(q) for q in out], size=size, odd=None)
    x = rng.uniform(-1.5, 1.5, (20000, 20)).clip(-1, 1)
    top = abs(follow(rule, x)).max()                                     # the largest output is about 1, so that always 0 is a bad program
    return rule | dict(size=[word(q / top) for q in size], odd=str(rng.choice(ODD)) if odd else None)


def follow(rule, x):
    """The right output after each input."""
    d, z, y = rule["d"], [np.zeros(len(x))] * rule["d"], []
    value = lambda t, z, v: np.prod([v if c == "x" else z["abc".index(c)] for c in t], 0)
    for t in range(x.shape[1]):
        v, old = x[:, t], z
        z = [rule["keep"][i] * old[i] + rule["twist"][i] * old[i] * v + (1 - abs(rule["keep"][i]) - abs(rule["twist"][i])) * value(rule["source"][i], old, v) for i in range(d)]
        s = sum(c * value(q, old if "x" in q else z, v) for c, q in zip(rule["size"], rule["out"]))
        y.append(dict(abs=abs(s), sin=np.sin(3 * s), max=np.maximum(s, v / 2), cube=2 * s ** 3)[rule["odd"]] if rule["odd"] else s)
    return np.array(y).T


def series(name):
    """Real measures, from the package statsmodels, between -1 and 1. Nobody knows the law of the network that learns to say the next one."""
    import statsmodels.api as sm
    y = dict(sunspots=lambda: sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].values,
             sea=lambda: sm.datasets.elnino.load_pandas().data.iloc[:, 1:].values.ravel(),
             nile=lambda: sm.datasets.nile.load_pandas().data["volume"].values,
             interest=lambda: sm.datasets.macrodata.load_pandas().data["tbilrate"].values,
             jobless=lambda: sm.datasets.macrodata.load_pandas().data["unemp"].values,
             inflation=lambda: sm.datasets.macrodata.load_pandas().data["infl"].values)[name]()
    y = np.asarray(y, float)
    y = y[np.isfinite(y)]
    return (y - y.min()) / (y.max() - y.min()) * 2 - 1


def text(rule):
    if "series" in rule:
        return f"says the next of {rule['series']}"
    d = rule["d"]
    left = [f"{'abc'[i]} next = " + " + ".join(f"{c:g} {q}" for c, q in ((rule["keep"][i], "abc"[i]), (rule["twist"][i], "abc"[i] + "*x"), (round(1 - abs(rule["keep"][i]) - abs(rule["twist"][i]), 2), "*".join(rule["source"][i]))) if c) for i in range(d)]
    out = " + ".join(f"{c} {'*'.join(q)}" for c, q in zip(rule["size"], rule["out"]))
    return "; ".join(left) + "; output = " + (f"{rule['odd']}({out})" if rule["odd"] else out)


def train(job):
    kind, rule, seed = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    t0, k, (n, m), rng = time.perf_counter(), KINDS.index(kind), SIZE[kind], np.random.default_rng(seed)
    N, rows = (2 * n if k == 3 else n), {0: m, 1: n, 2: 3 * n, 3: 4 * n}[k]
    s, tanh = torch.sigmoid, torch.tanh

    def step(p, h, x):
        W, X, b, V, c = p["W"], p["X"], p["b"], p["V"], p["c"]
        if k == 0:
            return torch.relu(h @ W.T + x[:, None] * X + b) @ V.T + c
        if k == 1:
            return tanh(h @ W.T + x[:, None] * X + b)
        if k == 2:
            v = h @ W[:2 * n].T + x[:, None] * X[:2 * n] + b[:2 * n]
            new = tanh((s(v[:, :n]) * h) @ W[2 * n:].T + x[:, None] * X[2 * n:] + b[2 * n:])
            return new + s(v[:, n:]) * (h - new)
        v = h[:, :n] @ W.T + x[:, None] * X + b
        cell = s(v[:, :n]) * h[:, n:] + s(v[:, n:2 * n]) * tanh(v[:, 3 * n:])
        return torch.cat([s(v[:, 2 * n:3 * n]) * tanh(cell), cell], 1)

    data = series(rule["series"]) if "series" in rule else None

    def sample(runs):
        g = np.random.default_rng(rng.integers(2 ** 62))
        if data is not None:                                             # pieces of the first 80 %, with a little noise so that so few data are not learned by heart
            q = data[g.integers(0, int(.8 * len(data)) - LENGTH, runs)[:, None] + np.arange(LENGTH + 1)]
            return np.clip(q[:, :-1] + .05 * g.normal(size=(runs, LENGTH)), -1, 1), q[:, 1:]
        x = g.uniform(-1, 1, (runs, LENGTH))
        x[::4] = np.sign(x[::4])
        return x, follow(rule, x)

    def loss(p, runs):
        x, y = map(torch.tensor, sample(runs))
        h, e = p["u"].expand(runs, N), 0.
        for t in range(LENGTH):
            h = step(p, h, x[:, t])
            e = e + ((h @ p["r"] + p["d"] - y[:, t]) ** 2).mean()
        return e / LENGTH + (rule["forget"] * remembers(p) if rule.get("forget") else 0.)

    def remembers(p):
        """Two different memories get the same three inputs, of any kind: which part of the difference is left."""
        x, h = torch.tensor(np.random.default_rng(rng.integers(2 ** 62)).uniform(-1.3, 1.3, (128, 9)).clip(-1, 1)), p["u"].expand(128, N)
        for t in range(6):
            h = step(p, h, x[:, t])
        a, b = h, h.roll(1, 0)
        for t in range(6, 9):
            a, b = step(p, a, x[:, t]), step(p, b, x[:, t])
        return ((a - b) ** 2).sum(1).mean() / (((h - h.roll(1, 0)) ** 2).sum(1).mean() + 1e-6)

    def learn(p, steps):
        o = torch.optim.Adam(p.values(), RATE)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            o.zero_grad()
            loss(p, BATCH).backward()
            o.step()
            plan.step()
        return p

    def start():
        q = lambda *shape, z: torch.nn.Parameter(torch.randn(*shape, dtype=torch.float64) * z)
        wide = n if k == 3 else N
        return dict(W=q(rows, wide, z=(wide + 1) ** -.5), X=q(rows, z=(wide + 1) ** -.5), b=q(rows, z=.3), V=q(N, rows, z=rows ** -.5), c=q(N, z=.01), r=q(N, z=N ** -.5), d=q(1, z=.01), u=q(N, z=.1))
    some = [learn(start(), 1000) for _ in range(STARTS)]
    p = learn(min(some, key=lambda q: float(loss(q, 4000).detach())), STEPS)
    p = {q: v.detach().numpy() for q, v in p.items()}
    if k:
        p["V"], p["c"] = np.eye(N, rows), np.zeros(N)
    if k == 3:
        p["W"] = np.column_stack([p["W"], np.zeros((rows, n))])
    net = (p["W"], p["X"], p["b"], p["V"], p["c"], p["r"], float(p["d"][0]), p["u"], k)
    x = np.random.default_rng(9).uniform(-1, 1, (10000, 40)) if data is None else data[None, :-1]
    x[::4] = np.sign(x[::4]) if data is None else x[::4]
    h, y = np.tile(net[7], (len(x), 1)), []
    for t in range(x.shape[1]):
        h = play1(net, h, x[:, t])
        y.append(h @ net[5] + net[6])
    if data is None:
        error = float(abs(np.array(y).T - follow(rule, x)).max())         # longer than in training, and with this code and not that of torch
    else:                                                                 # the part it never saw: mean squared error over that of saying the last value again
        cut = int(.8 * len(data))
        error = float(((np.array(y)[cut:, 0] - data[cut + 1:]) ** 2).mean() / ((data[cut:-1] - data[cut + 1:]) ** 2).mean())
    return dict(kind=kind, rule=rule, text=text(rule), seed=seed, error=error, net=[q.tolist() if hasattr(q, "tolist") else q for q in net], seconds=round(time.perf_counter() - t0))


def jobs(seed, laws, odd):
    rng = np.random.default_rng([seed, 990])
    rules = [law(rng, i >= laws) for i in range(laws + odd)]
    return [(kind, rule, [seed, i, KINDS.index(kind)]) for i, rule in enumerate(rules) for kind in KINDS]


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    todo = [(kind, dict(series=q, forget=job.get("forget", 0)), [job["seed"], i, k]) for i, q in enumerate(job["series"]) for k, kind in enumerate(KINDS)] if "series" in job else jobs(job["seed"], job["laws"], job.get("odd", 0))
    with Pool(job.get("threads", 16)) as P:
        rows = []
        for r in P.imap_unordered(train, todo, chunksize=1):
            rows.append(r)
            print(f"{r['kind']:5s} {r['seed']} error {r['error']:.4f} {r['seconds']} s | {r['text']}", flush=True)
            (Path(__file__).parent / "results" / f"{job['out']}.json").write_text(json.dumps(sorted(rows, key=lambda r: r["seed"])), encoding="utf8")
