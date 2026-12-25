"""Can any shape exist? States that every relation of a kind must hold, and a search of a future that sends one of them out of the limit (SHARP.md, section 15).
One found refutes all the shapes of that kind, for that network and that E. Usage: python research/INV-03/ceiling.py"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import shapes as Z

S, U, V, H, X, B = Z.S, Z.U, Z.V, Z.H, Z.X, Z.B
KINDS = ("real pairs", "one shape, all the region", "one shape, real z", "zones of 10, real z", "zones of 4, real z", "zones of 1, real z")
LENGTH, EVERY = 12, 12


def worst(case, z, h, rng, few=200, rounds=60):
    """The largest difference in the output found after these states, which state it is, and its inputs."""
    def gap(z, h, x):
        g = np.zeros(len(x))
        with np.errstate(all="ignore"):
            for t in range(x.shape[1]):
                z, h, d = case.go(z, x[:, t:t + 1], h)
                g = np.maximum(g, np.nan_to_num(abs(d), nan=1e9, posinf=1e9))
        return g
    i = np.repeat(np.arange(len(z)), 8)
    x = X.starts(len(i), LENGTH, rng)[rng.permutation(len(i))]
    g = gap(z[i], h[i], x)
    top = np.argsort(-g)[:few]
    i, x, g = i[top], x[top], g[top]
    for _ in range(rounds):
        new = np.repeat(x, 8, 0)
        c = rng.random(new.shape) < .15
        new[c] = np.where(rng.random(c.sum()) < .6, np.where(rng.random(c.sum()) < .5, -new[c], np.sign(new[c])), rng.uniform(-1, 1, c.sum()))
        q = gap(np.repeat(z[i], 8, 0), np.repeat(h[i], 8, 0), new).reshape(few, 8)
        j = q.argmax(1)
        up = q[np.arange(few), j] > g
        x[up], g[up] = new.reshape(few, 8, LENGTH)[up, j[up]], q[up, j[up]]
    b = g.argmax()
    return float(g[b]), int(i[b]), x[b].tolist()


def pairs(case, kind, z, e, rng, many=20000):
    """z of one real state and the rest of another."""
    j = rng.integers(len(z), size=many)
    if kind == "real pairs":
        return z[j], e[j]
    if kind.startswith("one"):
        if "region" not in kind:
            return z[rng.integers(len(z), size=many)], e[j]
        c = rng.integers(len(case.cells[0]), size=many)
        return case.cells[0][c] + rng.random((many, 2)) * case.wide, e[j]
    side = int(kind.split()[2].rstrip(","))
    q = np.floor((z - case.low) / case.wide / side).astype(int)
    order = np.lexsort(q.T)
    _, first, size = np.unique(q[order], axis=0, return_index=True, return_counts=True)
    zone = np.repeat(np.arange(len(size)), size)[np.argsort(order)][j]
    return z[order[first[zone] + rng.integers(size[zone])]], e[j]


def look(job):
    (held, row, start, r), t = job, time.time()
    p, rng = V.net(row), V.key(row, 975)
    case = Z.Case(p, np.array(r["reading"]) if "reading" in r else S.program(row, start)[0], rng)
    x = np.concatenate([H.inputs(20000, 60, rng), X.starts(20000, 60, rng)])
    h, z = (a[EVERY::EVERY].reshape(-1, 2) for a in U.follow(p, case.law, x))
    e, out = h - U.table_of(z, case.terms) @ case.E, []
    for kind in KINDS:
        a, b = pairs(case, kind, z, e, rng)
        most, i, x = worst(case, a, U.table_of(a, case.terms) @ case.E + b, rng)
        out.append(dict(seed=row["seed"], kind=kind, largest=most / U.EPS, z=a[i].tolist(), rest=b[i].tolist(), inputs=x))
        print(f"{row['seed']:5d} {kind:28s} {most / U.EPS:7.2f} of the limit {'NO SHAPE' if most > U.EPS + 1e-6 else ''} | {time.time() - t:.0f} s", flush=True)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        rows = [r for part in pool.map(look, B.nets()) for r in part]
    (S.RESULTS / "ceiling.json").write_text(json.dumps(rows), encoding="utf8", newline="\n")
