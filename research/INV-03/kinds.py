"""INV-03 (theory/COMMON.md): three more kinds of network, that the method was not made for. Each one is only code: sums, products and curves. The same code trains (torch), runs (numpy) and is proved (enough.py).
state space: two layers of selective memory, with a gate that only the input moves (as in Mamba).   attention: the last three inputs, two heads with softmax, and a net with gates (SiLU).   ode: a memory that follows a differential equation, two steps of the midpoint rule for each input.
Usage: python kinds.py '{"laws": "sealed_eval", "take": [0, 3, 5], "out": "kinds_dev"}'    (torch, cloud only)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import enough as E
from sealed import follow

NAMES, N, K, H = ["state space", "attention", "ode"], 4, 4, 6             # numbers of memory, of inputs that attention sees, and of units
SHAPES = {
    "state space": dict(A=(4, 1), a=(4, 1), B=(4, 1), b=(4, 1), M=(H, 2), n=(H, 1), P=(H, 1), O=(2, H), Q=(4, 4), q=(4, 1), R=(1, 4), S=(H, 5), s=(H, 1), T=(1, H)),
    "attention": dict(A=(2 * K, 1), B=(2 * K, 1), C=(2 * K, 1), U=(4, 2 * K), V=(4, 2 * K), M=(H, 5), m=(H, 1), O=(1, H), R=(1, 5)),
    "ode": dict(W=(H, N), X=(H, 1), b=(H, 1), V=(N, H), g=(N, 1))}


def step_of(kind, p):
    """(memory, input) -> memory. The last number of the memory is the answer."""
    soft, tanh, silu = (lambda v: E.curve("logistic", v)), (lambda v: E.curve("tanh", v)), (lambda v: v * E.curve("logistic", v))

    def state_space(h, x):
        k = soft(p["A"] @ x + p["a"])                                    # how much each number keeps: the input chooses
        one = k[:2] * h[:2] + (1 - k[:2]) * (p["B"][:2] @ x + p["b"][:2])
        u = p["O"] @ silu(p["M"] @ one + p["n"] + p["P"] @ x)
        two = k[2:] * h[2:4] + (1 - k[2:]) * u
        v = E.join(one, two, x)
        return E.join(one, two, p["T"] @ silu(p["S"] @ v + p["s"]) + p["R"] @ E.join(one, two))

    def attention(h, x):
        t = E.join(x, h[:K - 1])
        score = lambda i: p["A"][i] * t + p["B"][i] + p["C"][i] * t * x  # position, value, and value times the last one
        seen = [E.curve("softmax", score(i)) for i in (slice(0, K), slice(K, 2 * K))]
        heads = E.join(*[p["U"][j:j + 2, i] @ (w * t) + p["V"][j:j + 2, i] @ w for j, i, w in ((0, slice(0, K), seen[0]), (2, slice(K, 2 * K), seen[1]))], x)
        return E.join(x, h[:K - 2], p["O"] @ silu(p["M"] @ heads + p["m"]) + p["R"] @ heads)

    push = lambda h, x: p["V"] @ tanh(p["W"] @ h + p["X"] @ x + p["b"]) - h * E.curve("logistic", p["g"]) * 2

    def midpoint(h, x):
        return h + .5 * push(h + .25 * push(h, x), x)

    def ode(h, x):
        for f in ode.stages:
            h = f(h, x)
        return h
    ode.stages = [midpoint] * 2
    return {"state space": state_space, "attention": attention, "ode": ode}[kind]


def network(r):
    """step, first memory, c, off of one network of the results."""
    p = {q: np.array(v) for q, v in r["net"].items()}
    return step_of(r["kind"], p), p["u"][:, 0], p["c"][:, 0], float(p["d"][0, 0])


def law_step(rule):
    """The law itself as a step, with the answer as the last number of its memory: to measure what has to be remembered without any network."""
    d = rule["d"]
    value = lambda t, z, x: np.prod(np.stack([x[0] if q == "x" else z["abc".index(q)] for q in t]), 0)

    def step(h, x):
        z = np.stack([rule["keep"][i] * h[i] + rule["twist"][i] * h[i] * x[0] + (1 - abs(rule["keep"][i]) - abs(rule["twist"][i])) * value(rule["source"][i], h, x) for i in range(d)])
        return np.vstack([z, sum(c * value(q, h if "x" in q else z, x) for c, q in zip(rule["size"], rule["out"]))[None]])
    return step, np.zeros(d + 1), np.eye(d + 1)[-1]


def train(job):
    kind, rule, seed, steps = job
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
    E.NUMBERS.update(tanh=torch.tanh, logistic=torch.sigmoid, softmax=lambda v: torch.softmax(v, 0))
    E.join = lambda *q: torch.cat(q)
    t0, rng = time.perf_counter(), np.random.default_rng(seed)
    size = dict(SHAPES[kind], u=({"state space": 5, "attention": K, "ode": N}[kind], 1))
    size["c"] = size["u"]

    def sample(runs):
        x = np.random.default_rng(rng.integers(2 ** 62)).uniform(-1, 1, (runs, 12))
        x[::4] = np.sign(x[::4])
        return x, follow(rule, x)

    def loss(p, runs):
        x, y = map(torch.tensor, sample(runs))
        h, step, e = p["u"].expand(-1, runs), step_of(kind, p), 0.
        for t in range(12):
            h = step(h, x[None, :, t])
            e = e + ((p["c"][:, 0] @ h + p["d"][0, 0] - y[:, t]) ** 2).mean()
        return e / 12

    def start():
        p = {q: torch.randn(*s, dtype=torch.float64) * (.3 if s[1] == 1 and q.islower() else (s[1] + 1) ** -.5) for q, s in size.items()}
        p["u"], p["d"] = p["u"] * .1, torch.zeros(1, 1, dtype=torch.float64)
        if kind != "ode":
            p["c"] = torch.eye(len(p["c"]), dtype=torch.float64)[:, -1:]
        return {q: v.requires_grad_(kind == "ode" or q != "c") for q, v in p.items()}

    def learn(p, steps):
        o = torch.optim.Adam([v for v in p.values() if v.requires_grad], 1e-2)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            o.zero_grad()
            loss(p, 256).backward()
            o.step()
            plan.step()
        return p
    p = learn(min([learn(start(), steps // 15) for _ in range(3)], key=lambda q: float(loss(q, 4000).detach())), steps)
    r = dict(kind=kind, rule=rule, seed=seed, net={q: v.detach().numpy().tolist() for q, v in p.items()})
    E.NUMBERS.update(tanh=np.tanh, logistic=lambda v: 1 / (1 + np.exp(-v)), softmax=E.softmax)
    E.join = lambda *q: np.concatenate(q)
    step, h, c, off = network(r)
    x = np.random.default_rng(9).uniform(-1, 1, (10000, 40))
    x[::4] = np.sign(x[::4])
    h, y = np.repeat(h[:, None], len(x), 1), []
    for t in range(40):
        h = step(h, x[None, :, t])
        y.append(c @ h + off)
    return r | dict(error=float(abs(np.array(y).T - follow(rule, x)).max()), seconds=round(time.perf_counter() - t0))


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    where = Path(__file__).parent / "results"
    rules = json.loads((where / f"{job['laws']}.json").read_text(encoding="utf8"))[::4]
    todo = [(kind, rules[i]["rule"], [job.get("seed", 1), i, j], job.get("steps", 8000)) for i in job["take"] for j, kind in enumerate(NAMES)]
    with Pool(job.get("threads", 16)) as P:
        rows = []
        for r in P.imap_unordered(train, todo, chunksize=1):
            rows.append(r)
            print(f"{r['kind']:11s} {r['seed']} error {r['error']:.4f} {r['seconds']} s", flush=True)
            (where / f"{job['out']}.json").write_text(json.dumps(sorted(rows, key=lambda r: r["seed"])), encoding="utf8")
