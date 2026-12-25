"""INV-03, diagnosis of Product C (LIMITS.md, sections 10 and 11): what stays in its memory, does it touch the answers, and is it bounded in what we see?
Usage: modal_exploratory.py --what kept. Nothing here is a proof, except that K is read from the weights."""
import json
import time

import numpy as np

import geometry as G
import hybrid as Y
import trained as T

LAGS = (16, 50, 200, 1000)


def never_matters(p, on, off, slack=1e-9):
    """Claim 18: base of the largest K, with units always on (`on`), always off (`off`) and the rest free to switch."""
    n, free = len(p["r"]), ~on & ~off
    A, V = p["W"][:n], p["V"]
    M, O = A[:, on] @ V[on], p["r"][:, None]
    for _ in range(n + 1):
        O = np.column_stack([O, M @ O, A[:, free][:, (abs(V[free] @ O) > slack).any(1)]])
        U, s, _ = np.linalg.svd(O / np.maximum(np.linalg.norm(O, axis=0), 1e-6))     # a column of pure rounding must not become a direction
        rank = int((s > slack * s[0]).sum())
        O = U[:, :rank]
    return U[:, rank:]


def push(p, on, off, K, seen):
    """Largest push on the rest of the memory of a unit move inside K: from the weights (never less than the true one) and in the steps seen (never more)."""
    n, free = len(p["r"]), ~on & ~off
    A, V, P = p["W"][:n], p["V"], np.eye(n) - K @ K.T
    write = np.linalg.norm(V[free] @ P, axis=1)
    above = np.linalg.norm(K.T @ A[:, on] @ V[on] @ P, 2) + np.linalg.norm((K.T @ A[:, free]) * write, axis=0).sum()
    below = max(np.linalg.norm(((K.T @ A) * a) @ V @ P, 2) for a in seen)
    return float(above), float(below)


def visit(p, first, x):
    h, on = [first], []
    for v in x.T:
        a = np.column_stack([h[-1], v]) @ p["W"] + p["b"]
        on.append(a > 0)
        h.append(np.maximum(a, 0) @ p["V"] + p["c"])
    return np.array(h), np.array(on)


def draw(runs, length, top, rng):
    x = rng.uniform(-top, top, (runs, length))
    return np.where(rng.random(x.shape) < rng.choice([0, .3, .9], (runs, 1)), np.sign(x) * top, x)


def controls(p, rng):
    """The network with one more number in its memory, mixed with the rest, that fades, stays, grows, or touches the output a little."""
    n, m, rows = len(p["r"]), len(p["b"]), []
    for name, keep, touch in (("fades", .5, 0.), ("stays", 1., 0.), ("grows", 1.01, 0.), ("touches the output", .5, .01)):
        W = np.zeros((n + 2, m + 2)); W[:n, :m], W[n + 1, :m] = p["W"][:n], p["W"][n]
        W[n, m:] = keep, -keep
        V = np.zeros((m + 2, n + 1)); V[:m, :n] = p["V"]; V[m:, n] = 1, -1
        R = np.linalg.qr(rng.normal(size=(n + 1, n + 1)))[0]
        W[:n + 1] = R.T @ W[:n + 1]
        rows.append((name, dict(W=W, b=np.append(p["b"], [0, 0]), V=V @ R, c=np.append(p["c"], 0) @ R, r=np.append(p["r"], touch) @ R, d=p["d"], u=np.append(p["u"], .1) @ R)))
    return rows


def jobs():
    return [r for r in G.jobs() if r["task"] == "product" and r["arm"] == "C"]


def run(row):
    t0, rng = time.perf_counter(), np.random.default_rng([row["seed"], 966])
    net, (rule, top) = {k: np.array(v) for k, v in row["net"].items()}, T.RULE[row["task"]]
    out = dict(task=row["task"], arm=row["arm"], seed=row["seed"], networks=[])
    for name, p in [("the network", net), *controls(net, rng)]:
        x, s0 = draw(4000, 60, top, rng), rng.uniform(-1, 1, 4000)
        h, seen = visit(p, s0[:, None] * p["u"], x)
        seen = seen.reshape(-1, len(p["b"]))
        on, off, h = seen.all(0), ~seen.any(0), h.reshape(-1, h.shape[2])
        size = float(np.linalg.norm(h - h.mean(0), axis=1).max())
        some, look = seen[rng.permutation(len(seen))[:3000]], np.zeros((len(p["r"]),) * 2)
        for i in range(300):                                          # what the outputs of the next 8 steps see of the memory, on average
            a, g = seen[rng.integers(0, len(seen), 8)], p["r"][:, None]
            for q in a:
                look += g @ g.T
                g = (p["W"][:-1] * q) @ p["V"] @ g
        base = np.linalg.eigh(look)[1]                                # least seen first
        K = never_matters(p, on, off)
        rows = []
        for k in range(1, len(p["r"])):
            B = base[:, :k]
            above, below = push(p, on, off, B, some)
            Q = float(np.linalg.norm((h - h.mean(0)) @ B, axis=1).max())
            rows.append(dict(k=k, above=above, below=below, Q=Q, output=float(np.linalg.norm(p["r"] @ B)), part=above * Q / size))
        out["networks"].append(dict(name=name, always_on=int(on.sum()), always_off=int(off.sum()), switch=int((~on & ~off).sum()), exact=K.shape[1], size=size, by_size=rows))

    # what stays: the real memory and the one of the program's state, with the same inputs
    x, s = draw(1000, 40, top, rng), rng.uniform(-1, 1, 1000)
    h = visit(net, s[:, None] * net["u"], x)[0][-1]
    for v in x.T:
        s = rule(s, v)
    x = draw(1000, max(LAGS), top, rng)
    a, b = visit(net, h, x)[0], visit(net, s[:, None] * net["u"], x)[0]
    size = out["networks"][0]["size"]
    out["stays"] = [dict(steps=t, memory=float(np.linalg.norm(a[t] - b[t], axis=1).max() / size), output=float(abs((a[t] - b[t]) @ net["r"]).max()), largest_memory=float(abs(a[t]).max())) for t in LAGS]
    # many pasts, then the same long future: one value left, several separate ones, or any value?
    ends = []
    for _ in range(5):
        far = visit(net, h[:300], np.tile(draw(1, max(LAGS), top, rng), (300, 1)))[0][-1] / size
        n, _, clear = Y.groups(far)
        ends.append(dict(groups=int(n), separate=clear, spread=float(np.ptp(far, 0).max())))
    return out | dict(ends=ends, seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        for q in r["networks"]:
            print(f"{r['task']} {r['arm']}, {q['name']:20s} | units always on {q['always_on']}, always off {q['always_off']}, switch {q['switch']} | directions that never matter: {q['exact']}")
            for a in q["by_size"]:
                print(f"      {a['k']:2d} directions out: push between {a['below']:.4f} and {a['above']:.4f}, their size {a['Q']:.3f}, seen by the output {a['output']:.4f} | push * size / memory {a['part']:.4f}")
        for a in r["stays"]:
            print(f"   after {a['steps']:4d} steps: memory {a['memory']:.4f} output {a['output']:.5f} largest number in the memory {a['largest_memory']:.2f}")
        print("   many pasts, one future:", json.dumps(r["ends"]))
