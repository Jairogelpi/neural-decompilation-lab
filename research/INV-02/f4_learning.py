"""INV-02: why do the networks of F4 not learn the rare branch? One change at a time (see F4_LEARNING.md). Usage: modal run research/INV-02/modal_exploratory.py --what learning"""
import time

import numpy as np

import f4 as F
import search as S
import verifier as V

SEEDS = (1000, 1001, 1002, 1003)
BASE = dict(width=64, steps=40000)
CHANGES = {
    "base": {}, "steps": dict(steps=160000), "width": dict(width=128), "power4": dict(power=4), "start": dict(start=True),      # architecture and optimisation
    "no_irrelevant": dict(dim=None), "wide_gap": dict(out=0.3), "only_condition": dict(only="condition"), "only_operation": dict(only="operation")}     # the task
JOBS = [("built", k, s) for k in (2, 4, 6) for s in SEEDS] + [(c, k, s) for c in CHANGES for k in (2, 4, 6) for s in SEEDS]


def built(prog, keys, width, rng):
    """A network of the same shape that computes the program by hand: other + relu(d - M s) - relu(-d - M s), with d = then - other and s = 0 inside, >= 1 outside.
    a * b comes from the squares of a + b and a - b, interpolated with step 1 (error <= 1/16). The spare units are random and have no effect at the start."""
    k, M, slope = len(keys), 3.2, 1 / (F.IN - F.OUT)
    sizes = (F.DIM, width, width, 1)
    (W1, b1), (W2, b2), (W3, b3) = [(rng.normal(0, np.sqrt(2 / n), (n, m)), np.zeros(m)) for n, m in zip(sizes, sizes[1:])]
    n = 2 * k + 8
    W1[:, :n], W2[:, :4], W3[:] = 0, 0, 0
    for j, i in enumerate(keys):
        W1[i, [2 * j, 2 * j + 1]], b1[[2 * j, 2 * j + 1]] = 1, (-F.OUT, -F.IN)
        W2[2 * j, :2], W2[2 * j + 1, :2] = M * slope, -M * slope
    a, b = next(e[1:] for e in prog[2:] if isinstance(e, tuple))
    for q, sign in ((0, 1), (4, -1)):                               # t = a + b, then t = a - b: relu(t), relu(-t), relu(t - 1), relu(-t - 1)
        for r, side in enumerate((1, -1, 1, -1)):
            W1[a[1], 2 * k + q + r], W1[b[1], 2 * k + q + r], b1[2 * k + q + r] = side, side * sign, -(r // 2)
    form = {"+": [1, -1, 0, 0, 0, 0, 0, 0], "-": [0, 0, 0, 0, 1, -1, 0, 0], "*": [.25, .25, .5, .5, -.25, -.25, -.5, -.5]}
    then, other = (np.array(form[e[0]], float) for e in prog[2:])
    W2[2 * k:n, :4] = np.stack([then - other, other - then, other, -other], 1)
    b2[:2] = -M * k
    W3[:4, 0] = 1, -1, 1, -1
    return [(W1, b1), (W2, b2), (W3, b3)]


NEW = (1010, 1011, 1012, 1013)
JOBS2 = [(c, k, s) for c in ("base", "edges", "search", "both") for k in (2, 4, 6) for s in SEEDS + NEW if c != "base" or s in NEW]


def to_edges(x, keys, rng):
    """Moves some coordinates of half of the points to the nearest end of their range. Every point stays on its side of the condition."""
    lo, hi = np.full(x.shape, -1.0), np.ones(x.shape)
    v = x[:, keys]
    lo[:, keys], hi[:, keys] = np.where(v >= F.IN, F.IN, np.where(v <= F.OUT, -1, F.OUT)), np.where(v >= F.IN, 1, np.where(v <= F.OUT, F.OUT, F.IN))
    snap = rng.random(x.shape) < rng.random((len(x), 1)) * (rng.random((len(x), 1)) < .5)
    return np.where(snap, np.where(rng.random(x.shape) < .5, lo, hi), x)


def sampler(kind, prog, domain, keys):
    """`edges`: see to_edges. `search`: every 250 steps the 128 worst of 4,000 points climb to a larger error; a quarter of each batch comes from the last 4,096 found."""
    lo, hi = (np.array([q[s] for q in domain]) for s in (0, 1))
    found, refuted = [np.zeros((0, F.DIM))], []                     # refuted: points around the counterexamples of the verifier (see `certify`)

    def draw(net, t, size, rng):
        fresh = lambda n: to_edges(F.batch(rng, keys, n), keys, rng) if kind != "search" else F.batch(rng, keys, n)
        x = fresh(size)
        if kind == "edges":
            return x
        if t % 250 == 0:
            gap = lambda z: abs(V.output(net, z) - S.value(prog, z))
            z = fresh(4000)
            z = z[np.argsort(-gap(z))[:128]]
            home = ((z[:, None] >= lo) & (z[:, None] <= hi)).all(2).argmax(1)
            found[0] = np.vstack([found[0], V.climb(gap, z, lo[home], hi[home], (hi - lo)[home] / 4, rounds=12)[0]])[-4096:]
        if len(found[0]):
            x[:size // 4] = found[0][rng.integers(0, len(found[0]), size // 4)]
        if refuted:
            z = np.vstack(refuted)
            x[size // 4:size * 3 // 8] = z[rng.integers(0, len(z), size // 8)]
        return x
    draw.refuted = refuted
    return draw


def run(job):
    change, k, seed = job
    c = {**BASE, **CHANGES.get(change, {})}
    F.OUT, F.DIM = c.get("out", 0.6), k + 2 if "dim" in c else 10    # set in every call: a container runs several jobs
    prog, domain, keys = F.task(k, seed)
    if c.get("only") == "condition":
        prog = (*prog[:2], 1.0, -1.0)
    elif c.get("only") == "operation":
        prog = prog[3]
    t, rng = time.perf_counter(), np.random.default_rng([seed, 407])
    if change == "built":
        net = built(prog, keys, 32, rng)
    else:
        start = built(prog, keys, c["width"], rng) if c.get("start") else None
        net = F.train(prog, keys, c["width"], False, seed, steps=c["steps"], power=c.get("power", 2), start=start,
                      sampler=sampler(change, prog, domain, keys) if change in ("edges", "search", "both") else None)
    row = dict(change=change, k=k, seed=seed, seconds=time.perf_counter() - t)
    row["inside"], row["outside"] = (F.largest_error(net, prog, q, rng) for q in (domain[:1], domain[1:]))
    row["learned"] = max(row["inside"], row["outside"]) <= F.EPS
    x = F.batch(np.random.default_rng([seed, 408]), keys, 300000)    # fresh points of the training distribution
    e, v = abs(V.output(net, x) - S.value(prog, x)), x[:, keys]
    row["rms"], row["largest_on_training_distribution"] = float(np.sqrt((e ** 2).mean())), float(e.max())
    worst = np.argsort(-e)[:100]
    row["worst_missing"] = np.bincount((v[worst] < F.IN).sum(1), minlength=k + 1).tolist()    # conditions that fail at the 100 worst points
    if change in ("built", "edges", "search", "both"):
        row["true_program"] = F.brief(V.verify(net, prog, domain, F.EPS))
    return row


UNSEEN = (1020, 1021, 1022, 1023)
JOBS3 = [("built", k, s) for k in (4, 6) for s in UNSEEN] + [(c, k, s) for c in ("more", "verifier") for k in (4, 6) for s in SEEDS + UNSEEN]


def certify(job, steps=40000, rounds=8, extra=4000, short=20.0, long=600.0):
    """Recipe `both`, then rounds of extra training. `verifier`: each round adds the counterexample of the verifier. `more`: the same steps without it. Then one long verification."""
    arm, k, seed = job
    F.OUT, F.DIM = 0.6, 10
    prog, domain, keys = F.task(k, seed)
    t, rng, history = time.perf_counter(), np.random.default_rng([seed, 409]), []
    if arm == "built":
        net = built(prog, keys, 32, rng)
    else:
        draw = sampler("both", prog, domain, keys)
        net = F.train(prog, keys, BASE["width"], False, seed, steps=steps, sampler=draw)
        for i in range(rounds):
            if arm == "verifier":
                r = V.verify(net, prog, domain, F.EPS, short)
                history.append(F.brief(r))
                if r["status"] == "certified":
                    break
                if r["status"] == "counterexample":
                    x = np.array(r["x"])
                    lo, hi = next(q for q in domain if (x >= q[0]).all() and (x <= q[1]).all())
                    draw.refuted.append(np.vstack([x, np.clip(x + rng.normal(0, .03, (63, F.DIM)), lo, hi)]))
            net = F.train(prog, keys, BASE["width"], False, 100 * seed + i, steps=extra, lr=1e-3, start=net, sampler=draw)
    row = dict(arm=arm, k=k, seed=seed, training_seconds=time.perf_counter() - t, rounds=history)
    row["inside"], row["outside"] = (F.largest_error(net, prog, q, rng) for q in (domain[:1], domain[1:]))
    row["true_program"] = F.brief(V.verify(net, prog, domain, F.EPS, long))
    return row
