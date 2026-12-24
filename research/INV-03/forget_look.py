"""INV-03, development: are there coordinates of the memory in which every single step forgets? Measured on real sequences; it proves nothing.
Usage: modal run research/INV-02/modal_exploratory.py --what forget_look

A small change d of the memory becomes d @ J after one step, and J depends on the state and the input. In coordinates y = d @ Q, the largest side of a box grows at most by
max over columns of the sum of |Q^-1 J Q|. Q is found by descent on that number, over many J. Below 1, one step is enough for an invariant box, and no later input has to be halved."""
import json
import time
from pathlib import Path

import numpy as np

import geometry as G
import hidden as H
import trained as T


def jobs():
    rows = json.loads((Path(__file__).parent / "results" / "hidden_train.json").read_text(encoding="utf8"))
    return [dict(net=r["net"], task=r["task"], arm=r["arm"], top=T.RULE[r["task"]][1], fixed=False) for r in G.jobs()] + [dict(net=r["net"], task=r["task"], arm=f"seed {r['seed']}", top=1., fixed=True) for r in rows]


def paths(p, top, fixed, runs, length, rng):
    """States and slopes of the units along real sequences."""
    x = rng.uniform(-top, top, (runs, length))
    x = np.where(rng.random(x.shape) < rng.choice([0, .3, .9], (runs, 1)), np.sign(x) * top, x)
    h, on, states = (np.ones(runs) if fixed else rng.uniform(-1, 1, runs))[:, None] * p["u"], [], []
    for t in range(length):
        a = np.column_stack([h, x[:, t]]) @ p["W"] + p["b"]
        h = np.maximum(a, 0) @ p["V"] + p["c"]
        on.append(a > 0); states.append(h)
    return np.array(on), np.array(states)


def matrices(p, on):
    n = len(p["u"])
    return (p["W"][:n] * on[:, None]) @ p["V"]


def growth(J, Q):
    return abs(np.linalg.solve(Q, J @ Q)).sum(1)                      # one row for each J, one number for each coordinate


def coordinates(J, rng, seconds=150., steps=6000):
    """Q with the smallest largest growth over the matrices J."""
    t0, n = time.perf_counter(), J.shape[1]
    P = np.eye(n)
    for _ in range(200):
        P = np.eye(n) + 1.5 * np.einsum("aij,jk,alk->il", J[:300], P, J[:300], optimize=True) / min(len(J), 300)
        P /= np.trace(P) / n
    Q = np.linalg.cholesky(np.linalg.inv(P) + 1e-6 * np.eye(n))
    best, one, two = (np.inf, Q), np.zeros_like(Q), np.zeros_like(Q)
    for i in range(1, steps + 1):
        inverse = np.linalg.inv(Q)
        left = inverse @ J
        B = left @ Q
        size = abs(B).sum(1)
        top = size.max()
        if top < best[0]:
            best = float(top), Q.copy()
        w = np.exp((size - top) * (20 + 200 * i / steps)); w /= w.sum()
        S = np.sign(B) * w[:, None]
        g = np.einsum("aji,ajk->ik", left, S, optimize=True) - inverse.T @ np.einsum("aij,akj->ik", S, B, optimize=True)
        one, two = .9 * one + .1 * g, .999 * two + .001 * g * g
        Q = Q - .01 * abs(Q).mean() * (1 - i / steps) * one / (1 - .9 ** i) / (np.sqrt(two / (1 - .999 ** i)) + 1e-12)
        if time.perf_counter() - t0 > seconds:
            break
    return best


def run(row):
    t0, p = time.perf_counter(), {k: np.array(v) for k, v in row["net"].items()}
    rng = np.random.default_rng([len(p["u"]), len(row["task"]), len(row["arm"]), 990])
    n = len(p["u"])
    on, h = paths(p, row["top"], row["fixed"], 400, 40, rng)
    # how fast a small change dies along real sequences, whatever the coordinates
    D, fade = np.tile(np.eye(n), (400, 1, 1)), []
    for t in range(1, 40):
        D = D @ matrices(p, on[t])
        fade.append(float(np.linalg.norm(D, 2, (1, 2)).max()))
    patterns = np.unique(on.reshape(-1, on.shape[2]), axis=0)
    pick = patterns[rng.permutation(len(patterns))[:1500 if n <= 16 else 500]]
    first = growth(matrices(p, pick), np.eye(n)).max()
    best, Q = coordinates(matrices(p, pick), rng)
    fresh, _ = paths(p, row["top"], row["fixed"], 1000, 40, rng)
    test = np.unique(fresh.reshape(-1, fresh.shape[2]), axis=0)
    size = np.array([growth(matrices(p, test[i:i + 500]), Q).max() for i in range(0, len(test), 500)]).max()
    return dict(task=row["task"], arm=row["arm"], n=n, patterns=len(patterns), fade=fade, plain=float(first), found=best, fresh=float(size), condition=float(np.linalg.cond(Q)), Q=Q.tolist(), seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:9s} {r['arm']:7s} memory {r['n']:2d} patterns {r['patterns']:5d} | a change after 1, 5, 10, 20, 39 steps " + " ".join(f"{r['fade'][i]:.1e}" for i in (0, 4, 9, 19, 38)) + f" | one step: plain {r['plain']:.2f} found {r['found']:.3f} new sequences {r['fresh']:.3f} | condition {r['condition']:.0f} | {r['seconds']:.0f} s")
