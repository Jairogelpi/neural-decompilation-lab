"""INV-03 (HIDDEN.md): find how many variables a network remembers, which ones and their law, from its answers to a fixed set of futures.
Usage: modal run research/INV-02/modal_exploratory.py --what hidden_train, then hidden_dev"""
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize

import trained as T

# state (always starts at 0), next input -> next state, output
TASKS = dict(average=(1, lambda z, x: ((z[0] + x) / 2,), lambda old, z, x: z[0]),
             lag=(1, lambda z, x: (x,), lambda old, z, x: x * old[0]),
             pair=(2, lambda z, x: ((z[0] + x * z[1]) / 2, x), lambda old, z, x: z[0]),
             variance=(2, lambda z, x: ((z[0] + x) / 2, (z[1] + x * x) / 2), lambda old, z, x: z[1] - z[0] ** 2),
             absolute=(1, lambda z, x: ((z[0] + x) / 2,), lambda old, z, x: abs(z[0])))
ARM, GOOD, RECIPE = (16, 64), .05, (60000, 256, 1e-2, 5)
TRAIN = [(t, seed) for t in TASKS for seed in (0, 1)]
FOLLOW, MOST = .1, 3                                                  # largest difference allowed between program and network; most variables tried


def truth(task, x):
    """The output after 0, 1, … inputs, and the true variables at the end."""
    size, step, out = TASKS[task]
    z, y = (np.zeros(len(x)),) * size, [np.zeros(len(x))]
    for t in range(x.shape[1]):
        old, z = z, step(z, x[:, t])
        y.append(out(old, z, x[:, t]))
    return np.array(y), np.column_stack(z)


def draw(task, runs, length, rng):
    x = rng.uniform(-1, 1, (runs, length))
    return x, truth(task, x)[0], np.ones(runs)


def train(job):
    task, seed = job
    t0, key, (steps, batch, rate, starts) = time.perf_counter(), [list(TASKS).index(task), seed], RECIPE
    rng = np.random.default_rng(key + [970])

    def worst(p, last):
        x, y, one = draw(task, 10000, T.LENGTH, np.random.default_rng(key + [last]))
        return float(abs(T.forward(p, one, x)[0] - y).max())
    some = [T.learn(T.start(*ARM, rng), task, 2000, batch, rate, rng, draw=draw)[0] for _ in range(starts)]
    test = draw(task, 10000, T.LENGTH, rng)
    p, curve = T.learn(min(some, key=lambda q: T.slopes(q, *test)[0]), task, steps, batch, rate, rng, lambda q: worst(q, 971), draw)
    error = worst(p, 972)
    return dict(task=task, seed=seed, error=error, good=error <= GOOD, curve=curve, seconds=time.perf_counter() - t0, net={k: v.tolist() for k, v in p.items()})


def system(p):
    """What the method may use: the first memory, one step, and the output."""
    p = {k: np.array(v) for k, v in p.items()}
    return p["u"], lambda h, x: np.maximum(np.column_stack([h, x]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"], lambda h: h @ p["r"] + p["d"][0]


def join(p, other, rng):
    """The same network with the memory of another one beside it, without any path to the output, and the whole state rotated."""
    p, o = ({k: np.array(v) for k, v in q.items()} for q in (p, other))
    n, k = len(p["u"]), len(o["u"])
    m, l = len(p["b"]), len(o["b"])
    W = np.block([[p["W"][:n], np.zeros((n, l))], [np.zeros((k, m)), o["W"][:k]]])
    V = np.block([[p["V"], np.zeros((m, k))], [np.zeros((l, n)), o["V"]]])
    G = np.linalg.qr(rng.normal(size=(n + k, n + k)))[0]
    both = lambda name: np.concatenate([p[name], o[name]])
    return dict(W=np.vstack([G.T @ W, np.concatenate([p["W"][n], o["W"][k]])]), b=both("b"), V=V @ G, c=both("c") @ G, r=np.concatenate([p["r"], np.zeros(k)]) @ G, d=p["d"], u=both("u") @ G)


def inputs(runs, length, rng):
    """Random inputs; in half of the sequences many are at the limits."""
    x = rng.uniform(-1, 1, (runs, length))
    x[::2] = np.where(rng.random(x[::2].shape) < .5, np.sign(x[::2]), x[::2])
    return x


def play(net, h, x):
    y = []
    for t in range(x.shape[1]):
        h = net[1](h, x[:, t])
        y.append(net[2](h))
    return h, np.array(y).T


def begin(net, runs):
    return np.tile(net[0], (runs, 1))


def answers(net, h, futures):
    n, f = len(h), len(futures)
    return play(net, np.repeat(h, f, 0), np.tile(futures, (n, 1)))[1].reshape(n, -1)


def powers(d):
    """The terms of degree 2 at most in d variables and the input (number d)."""
    return [()] + [(i,) for i in range(d + 1)] + list(itertools.combinations_with_replacement(range(d + 1), 2))


def features(z, x):
    q = np.column_stack([z, x])
    return np.column_stack([np.prod(q[:, list(t)], 1) if t else np.ones(len(q)) for t in powers(z.shape[1])])


def run_alone(law, x):
    """law: one column for each variable and the last for the output."""
    z, y = np.zeros((len(x), law.shape[1] - 1)), []
    with np.errstate(all="ignore"):
        for t in range(x.shape[1]):
            q = features(z, x[:, t]) @ law
            z = q[:, :-1]
            y.append(q[:, -1])
    return z, np.nan_to_num(np.array(y).T, nan=1e9, posinf=1e9, neginf=-1e9)


def closed(W, W2, x, y, d, rng, starts):
    """Readings z = W @ A, with A orthonormal, whose next values and the next output are polynomials of z and x."""
    L, part = W.shape[1], slice(None, 500)

    def parts(a, s=slice(None)):
        A = np.linalg.qr(a.reshape(L, d))[0]
        F, goal = features(W[s] @ A, x[s]), np.column_stack([W2[s] @ A, y[s]])
        C = np.linalg.lstsq(F, goal, rcond=None)[0]
        return A, C, goal - F @ C
    found = []
    for _ in range(starts):
        a = least_squares(lambda a: parts(a, part)[2].ravel(), rng.normal(size=L * d), max_nfev=40).x
        A, C, e = parts(a)
        found.append((float((e ** 2).mean() ** .5), A, C))
    return sorted(found, key=lambda q: q[0])


def simple(z, z2, x, y, rng):
    """New coordinates (each a mix of the old ones) in which the sizes of the terms add up to least. Returns the mix."""
    d = z.shape[1]
    if d == 1:
        return np.eye(1)

    def cost(a):
        G = a.reshape(d, d) / np.linalg.norm(a.reshape(d, d), axis=0)
        if abs(np.linalg.det(G)) < 1e-3:
            return 1e6
        F, goal = features(z @ G, x), np.column_stack([z2 @ G, y])
        C = np.linalg.lstsq(F, goal, rcond=None)[0]
        return float((abs(C) * F.std(0)[:, None] / goal.std(0)).sum())
    runs = [minimize(cost, rng.normal(size=d * d), method="Nelder-Mead", options=dict(maxiter=300 * d, xatol=1e-4, fatol=1e-5)) for _ in range(12)]
    G = min(runs, key=lambda q: q.fun).x.reshape(d, d)
    return G / np.linalg.norm(G, axis=0)


def prune(z, z2, x, y, slack):
    """Remove terms while the error of one step grows little; scale each variable so that its largest pure input term is 1; two decimals."""
    d = z.shape[1]
    F, goal = features(z, x), np.column_stack([z2, y])
    law = np.zeros((F.shape[1], d + 1))
    for i in range(d + 1):
        keep = list(range(F.shape[1]))
        fit = lambda k: np.linalg.lstsq(F[:, k], goal[:, i], rcond=None)[0]
        rms = lambda k: float(((F[:, k] @ fit(k) - goal[:, i]) ** 2).mean() ** .5) if k else float((goal[:, i] ** 2).mean() ** .5)
        limit = rms(keep) + slack * goal[:, i].std()
        while keep:
            least = min(keep, key=lambda j: rms([k for k in keep if k != j]))
            if rms([k for k in keep if k != least]) > limit:
                break
            keep.remove(least)
        if keep:
            law[keep, i] = fit(keep)
    terms, scale = powers(d), np.ones(d)
    for i in range(d):
        pure = [law[terms.index(t), i] for t in ((d,), (d, d))]
        big = max(pure, key=abs)
        scale[i] = 1 / big if abs(big) > 1e-6 else 1.
    for j, t in enumerate(terms):
        law[j] /= np.prod([scale[i] for i in t if i < d]) if t else 1
    law[:, :-1] *= scale
    return np.round(law, 2), scale


def words(law):
    d = law.shape[1] - 1
    name = lambda t: "*".join("x" if i == d else "abc"[i] for i in t) or "1"
    return {("abc"[i] + " next" if i < d else "output next"): " + ".join(f"{law[j, i]:g} {name(t)}" for j, t in enumerate(powers(d)) if law[j, i]) or "0" for i in range(d + 1)}


def discover(net, rng, runs=1500, starts=12):
    futures = inputs(20, 3, rng)
    h = play(net, begin(net, runs), inputs(runs, 12, rng))[0]
    x = inputs(runs, 1, rng)
    h2, y = play(net, h, x)
    x, y = x[:, 0], y[:, 0]
    zero, R, R2 = (answers(net, q, futures) for q in (begin(net, 1), h, h2))
    middle = R.mean(0)
    _, size, turn = np.linalg.svd(R - middle, full_matrices=False)
    size = size / runs ** .5
    L = max(1, min(6, int((size > .02 * size[0]).sum())))
    P = turn[:L].T / size[:L]
    W, W2 = (R - zero) @ P, (R2 - zero) @ P
    check = inputs(500, 50, rng)
    right = play(net, begin(net, 500), check)[1]
    out = dict(straight_memory=int((np.cumsum(np.linalg.svd(h - h.mean(0), compute_uv=False) ** 2) / ((h - h.mean(0)) ** 2).sum() < .99).sum() + 1),
               straight_answers=L, sizes=[float(q) for q in size[:8]], tried=[], found=None)
    for d in range(1, min(MOST, L) + 1):
        best = None
        for e, A, C in closed(W, W2, x, y, d, rng, starts)[:3]:
            G = A @ simple(W @ A, W2 @ A, x, y, rng)
            for slack in (.05, .02, .01, 0.):
                law, scale = prune(W @ G, W2 @ G, x, y, slack)
                far = float(abs(run_alone(law, check)[1] - right).max())
                if best is None or far < best["far"] and best["far"] > FOLLOW or far <= FOLLOW and (law != 0).sum() < best["terms"]:
                    best = dict(d=d, one_step=e, far=far, terms=int((law != 0).sum()), law=law.tolist(), words=words(law))
                    reading = P @ G * scale
        out["tried"].append(best)
        if best["far"] <= FOLLOW:
            return out | dict(found=d), (futures, zero, reading)
    return out, None


def local(net, rng, points=200, move=.1):
    """How many directions the answers take when the last 6 inputs of a past change a little: median of the sizes, over the largest."""
    futures, past = inputs(20, 3, rng), rng.uniform(-.9, .9, (points, 12))
    rows = []
    for i in range(6, 12):
        up, down = past.copy(), past.copy()
        up[:, i] += move; down[:, i] -= move
        a, b = (answers(net, play(net, begin(net, points), q)[0], futures) for q in (up, down))
        rows.append(a - b)
    size = np.linalg.svd(np.stack(rows, 1), compute_uv=False)
    return [float(q) for q in np.median(size / size[:, :1], 0)[:4]]


def swap(net, reading, rng, runs=4000):
    """Change the memory for that of another past: with the same variables found, and with only the same output. Mean change of the later answers, over their variation."""
    futures, zero, G = reading
    h = play(net, begin(net, runs), inputs(runs, 12, rng))[0]
    z, new = (answers(net, h, futures) - zero) @ G, answers(net, h, inputs(20, 3, rng))
    half, out = runs // 2, []
    for key in (z / z.std(0), net[2](h)[:, None]):
        near = np.array([((key[half:] - k) ** 2).sum(1).argmin() for k in key[:half]])
        out.append(float((((new[:half] - new[half:][near]) ** 2).mean() / new.var(0).mean()) ** .5))
    return out


def jobs():
    rows = json.loads((Path(__file__).parent / "results" / "hidden_train.json").read_text(encoding="utf8"))
    other = {s: next(r["net"] for r in rows if r["task"] == "average" and r["seed"] == s) for s in (0, 1)}
    return [(r, extra) for r in rows for extra in (None, other[1 - r["seed"]])]


def run(job):
    row, extra = job
    t0, task = time.perf_counter(), row["task"]
    rng = np.random.default_rng([list(TASKS).index(task), row["seed"], int(extra is not None), 980])
    net = system(join(row["net"], extra, rng) if extra else row["net"])
    out, reading = discover(net, rng)
    out["local"] = local(net, rng)
    if reading:
        law = np.array(out["tried"][-1]["law"])
        x = inputs(500, 1000, rng)
        out["far_1000"] = float(abs(run_alone(law, x)[1] - play(net, begin(net, 500), x)[1]).max())
        x = inputs(2000, 12, rng)
        z, true = run_alone(law, x)[0], truth(task, x)[1]
        F = features(z, np.zeros(len(z)))
        out["r2"] = [float(1 - ((F @ np.linalg.lstsq(F, v, rcond=None)[0] - v) ** 2).mean() / v.var()) for v in true.T]
        out["swap"] = swap(net, reading, rng)
    return dict(task=task, seed=row["seed"], unused_memory=extra is not None, good=row["good"], error=row["error"], right=TASKS[task][0]) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        last = r["tried"][-1]
        print(f"{r['task']:9s} seed {r['seed']} unused {str(r['unused_memory']):5s} good {r['good']} | variables found {r['found']} (right {r['right']}) | memory {r['straight_memory']} answers {r['straight_answers']} local " + " ".join(f"{q:.2f}" for q in r["local"]) + " | alone " + " ".join(f"{q['far']:.3f}" for q in r["tried"]) + " | one step " + " ".join(f"{q['one_step']:.3f}" for q in r["tried"]) + f" | {r['seconds']:.0f} s")
        if r["found"]:
            print(f"      1000 steps {r['far_1000']:.3f} | R2 " + " ".join(f"{q:.4f}" for q in r["r2"]) + f" | swap same variables {r['swap'][0]:.3f} same output {r['swap'][1]:.3f} | {last['words']}")
