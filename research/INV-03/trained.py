"""INV-03, step 1 (TRAINED.md): recurrent networks trained from zero. For now only the training; the 30 networks of the evaluation are not here.
Usage: modal run research/INV-02/modal_exploratory.py --what trained_dev

One step is h' = relu((h, x) @ W + b) @ V + c. The output is h @ r + d. The first state is s0 * u."""
import time

import numpy as np

RULE = dict(average=(lambda s, x: s / 2 + x / 2, 1.), product=(lambda s, x: s * x, .5))        # the step, and the largest |x|
ARMS = dict(A=(1, 64), B16=(16, 16), C=(16, 64), B=(32, 32))           # state values, hidden units; B16 was arm B until its product was not good enough
LENGTH, GOOD = 10, .025
RECIPES = [(20000, 256, 3e-3, 1), (20000, 256, 1e-2, 1), (60000, 256, 1e-2, 1), (60000, 256, 3e-3, 5), (60000, 256, 1e-2, 5)]    # steps, batch, rate, first weights to choose from
DEV = [(t, a, 0, q) for q in RECIPES for t in RULE for a in ("A", "B16", "C")]
DEV_B = [(t, "B", 0, RECIPES[-1]) for t in RULE]


def start(n, m, rng):
    return dict(W=rng.normal(size=(n + 1, m)) / np.sqrt(n + 1), b=rng.normal(size=m) * .5, V=rng.normal(size=(m, n)) / np.sqrt(m), c=np.zeros(n),
                r=rng.normal(size=n) / np.sqrt(n), d=np.zeros(1), u=rng.normal(size=n) / np.sqrt(n))


def draw(task, runs, length, rng):
    """First states, inputs and the right output after 0, 1, … steps."""
    rule, top = RULE[task]
    s = [rng.uniform(-1, 1, runs)]
    x = rng.uniform(-top, top, (runs, length))
    for t in range(length):
        s.append(rule(s[-1], x[:, t]))
    return x, np.array(s)


def forward(p, s0, x):
    h, seen = s0[:, None] * p["u"], []
    y = [h @ p["r"] + p["d"]]
    for t in range(x.shape[1]):
        q = np.column_stack([h, x[:, t]])
        a = np.maximum(q @ p["W"] + p["b"], 0)
        seen.append((q, a))
        h = a @ p["V"] + p["c"]
        y.append(h @ p["r"] + p["d"])
    return np.array(y), h, seen


def slopes(p, x, s, first=None):
    """Mean squared error over all the steps, and its gradient. The network starts from first * u; if not given, first is the right output at the start."""
    first = s[0] if first is None else first
    y, h, seen = forward(p, first, x)
    e = 2 * (y - s) / y.size
    g = {k: np.zeros_like(v) for k, v in p.items()}
    g["d"][0] = e.sum()
    back = np.outer(e[-1], p["r"])
    for t in range(len(seen) - 1, -1, -1):
        q, a = seen[t]
        g["r"] += e[t + 1] @ (a @ p["V"] + p["c"])
        g["V"] += a.T @ back
        g["c"] += back.sum(0)
        z = (back @ p["V"].T) * (a > 0)
        g["W"] += q.T @ z
        g["b"] += z.sum(0)
        back = (z @ p["W"].T)[:, :-1] + np.outer(e[t], p["r"])
    g["r"] += e[0] @ (first[:, None] * p["u"])
    g["u"] = first @ back
    return float(((y - s) ** 2).mean()), g


def worst(p, task, rng, runs=10000):
    x, s = draw(task, runs, LENGTH, rng)
    return float(abs(forward(p, s[0], x)[0] - s).max())


def learn(p, task, steps, batch, rate, rng, look=None, draw=draw):
    one, two = ({k: np.zeros_like(v) for k, v in p.items()} for _ in range(2))
    curve = []
    for i in range(1, steps + 1):
        g = slopes(p, *draw(task, batch, LENGTH, rng))[1]
        now = rate * (1 + np.cos(np.pi * i / steps)) / 2
        for k in p:                                                   # Adam
            one[k] = .9 * one[k] + .1 * g[k]
            two[k] = .999 * two[k] + .001 * g[k] ** 2
            p[k] = p[k] - now * one[k] / (1 - .9 ** i) / (np.sqrt(two[k] / (1 - .999 ** i)) + 1e-8)
        if look and i % (steps // 5) == 0:
            curve.append(look(p))
    return p, curve


def train(job):
    task, arm, seed, (steps, batch, rate, starts) = job
    t0, key = time.perf_counter(), [list(RULE).index(task), list(ARMS).index(arm), seed]
    rng = np.random.default_rng(key + [901])
    p = start(*ARMS[arm], rng)
    if starts > 1:                                                    # short trainings; the one with least error of output goes on
        some = [learn(q, task, 2000, batch, rate, rng)[0] for q in [p] + [start(*ARMS[arm], rng) for _ in range(starts - 1)]]
        test = draw(task, 10000, LENGTH, rng)
        p = min(some, key=lambda q: slopes(q, *test)[0])
    p, curve = learn(p, task, steps, batch, rate, rng, lambda q: worst(q, task, np.random.default_rng(key + [902])))
    error = worst(p, task, np.random.default_rng(key + [903]))
    return dict(task=task, arm=arm, seed=seed, recipe=[steps, batch, rate, starts], error=error, good=error <= GOOD, curve=curve, seconds=time.perf_counter() - t0, net={k: v.tolist() for k, v in p.items()})


def table(rows):
    for r in rows:
        print(f"{r['recipe']} {r['task']:8s} {r['arm']} seed {r['seed']} | largest error {r['error']:.4f} {'good' if r['good'] else 'NOT GOOD'} | during training " + " ".join(f"{e:.3f}" for e in r["curve"]) + f" | {r['seconds']:.0f} s")
