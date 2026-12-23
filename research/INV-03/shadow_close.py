"""INV-03, development: which description of the rest comes back into its own box?
Usage: modal run research/INV-02/modal_exploratory.py --what shadow_close

state of the network = anchor(state of the program, last input) + rest, with the rest in a box. After k steps of both, is the new rest in the same box?
Found by searching: a box that seems to come back still needs a proof."""
import time

import numpy as np

import geometry as G
import one_step as O
import prove as R
import trained as T

STEPS = (1, 2, 3, 4, 6, 8)
KINDS = ("start", "line", "units")                                    # u*s | affine in s and the last input | the same, one coordinate for each hidden unit


def jobs():
    return [(r, kind, k) for r in G.jobs() for kind in KINDS for k in STEPS]


def describe(p, net, task, kind, rng, runs=3000, length=30):
    """anchor (rows 1, s, x), directions of the rest, how to read the rest from the end of a step, and its size on real sequences."""
    top, rule = T.RULE[task][1], T.RULE[task][0]
    x = rng.uniform(-top, top, (runs, length))
    x = np.where(rng.random((runs, length)) < rng.choice([0, .3, .9], (runs, 1)), np.sign(x) * top, x)
    s, h = rng.uniform(-1, 1, runs), None
    h, C, H, Z = s[:, None] * p["u"], [], [], []
    for t in range(length):
        z = np.maximum(np.column_stack([h, x[:, t]]) @ p["W"] + p["b"], 0)
        h, s = z @ p["V"] + p["c"], rule(s, x[:, t])
        C.append(np.column_stack([np.ones(runs), s, x[:, t]])); H.append(h); Z.append(z)
    C, H, Z = map(np.concatenate, (C, H, Z))
    if kind == "units":
        a = np.linalg.lstsq(C, Z, rcond=None)[0]
        d = Z - C @ a
        return a, None, np.maximum(abs(d).max(0), 1e-3)
    a = np.array([np.zeros_like(p["u"]), p["u"], np.zeros_like(p["u"])]) if kind == "start" else np.linalg.lstsq(C, H, rcond=None)[0]
    d, r = H - C @ a, p["r"]
    n = len(r)
    if n == 1:
        return a, r[:, None], np.maximum(abs(d @ r[:, None]).max(0), 1e-3)
    rest = np.linalg.svd(r[:, None])[0][:, 1:]
    M = np.column_stack([r, rest @ np.linalg.eigh(np.cov((d @ rest).T))[1]])
    return a, M, np.maximum(abs(d @ M).max(0), 1e-3)


def ends(p, task, kind, a, M, size, k, z, which, sign):
    """One coordinate of the new rest for each row (the last one is the output minus the program), and its gradient."""
    d = len(size)
    back = p["V"] if kind == "units" else np.linalg.inv(M)
    move = size[:, None] * back
    base, shift = (a @ p["V"], p["c"]) if kind == "units" else (a, 0.)
    q, y = z[:, 0], z[:, 1:k + 2]                                     # program state, last input before, k new inputs
    h = np.column_stack([np.ones(len(z)), q, y[:, 0]]) @ base + shift + z[:, k + 2:] @ move
    s, on, S = q, [], [q]
    for i in range(1, k + 1):
        v = np.column_stack([h, y[:, i]]) @ p["W"] + p["b"]
        on.append(v > 0)
        v = np.maximum(v, 0)
        h, s = v @ p["V"] + p["c"], T.RULE[task][0](s, y[:, i])
        S.append(s)
    C = np.column_stack([np.ones(len(z)), s, y[:, k]])
    new = (v - C @ a) / size if kind == "units" else (h - C @ a) @ M / size
    new = np.column_stack([new, h @ p["r"] + p["d"] - s])
    row = np.arange(len(z))
    value = sign * new[row, which]
    # backwards
    out = which == d
    inner = np.where(out, 0, which)
    if kind == "units":
        gz = np.eye(d)[inner] / size * (~out)[:, None] + out[:, None] * (p["V"] @ p["r"])
        ga = -a[:, inner].T / size[inner][:, None]
    else:
        gh = np.where(out[:, None], p["r"], (M / size).T[inner])
        gz = gh @ p["V"].T
        ga = -(a @ M / size)[:, inner].T
    ga = np.where(out[:, None], [0., -1., 0.], ga)
    g = np.zeros_like(z)
    gs = ga[:, 1]
    g[:, k + 1] += ga[:, 2]
    for i in range(k, 0, -1):
        gin = (gz * on[i - 1]) @ p["W"].T
        gh = gin[:, :-1]
        g[:, 1 + i] += gin[:, -1] + gs * (.5 if task == "average" else S[i - 1])
        gs = gs * (.5 if task == "average" else y[:, i])
        gz = gh @ p["V"].T
    g[:, 0] = gs + gh @ base[1]
    g[:, 1] += gh @ base[2]
    g[:, k + 2:] = gh @ move.T
    return value, g * sign[:, None]


def far(p, task, kind, a, M, size, k, rng, tries=30, rounds=8):
    d, top = len(size), T.RULE[task][1]
    hi = np.concatenate([[1.], np.full(k + 1, top), np.ones(d)])
    which = np.tile(np.arange(d + 1), 2 * tries)
    sign = np.tile(np.repeat([1., -1.], d + 1), tries)
    z, best = rng.uniform(-hi, hi, (len(which), len(hi))), np.zeros(d + 1)
    for _ in range(rounds):
        value, g = ends(p, task, kind, a, M, size, k, z, which, sign)
        np.maximum.at(best, which, value)
        z = np.where(g > 0, hi, -hi)
    return best


def run(job):
    row, kind, k = job
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    rng = np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), KINDS.index(kind), k, 932])
    a, M, first = describe(p, net, task, kind, rng)
    size, closed = first * 1.1, False
    for turn in range(60):
        best = far(p, task, kind, a, M, size, k, rng)
        if best[:-1].max() <= .97:
            closed = True
            break
        size = size * np.where(best[:-1] > .97, np.maximum(best[:-1], 1) * 1.05, 1)
        if (size > 1e3 * first).any():
            break
    return dict(task=task, arm=row["arm"], kind=kind, k=k, closed=closed, turns=turn, grown=float((size / first).max()), last=float(best[:-1].max()), output=float(best[-1]), seconds=time.perf_counter() - t0)


def table(rows):
    print("for k =", STEPS, ": output minus program after k steps from the box that comes back, or - if none was found")
    for t, arm in dict.fromkeys((r["task"], r["arm"]) for r in rows):
        for kind in KINDS:
            q = [r for r in rows if (r["task"], r["arm"], r["kind"]) == (t, arm, kind)]
            print(f"{t:8s} {arm:3s} {kind:6s} " + "  ".join(f"{r['output']:.3f} (x{r['grown']:.1f})" if r["closed"] else "-" for r in q))
    print(f"slowest {max(r['seconds'] for r in rows):.0f} s")
