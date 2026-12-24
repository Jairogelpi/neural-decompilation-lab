"""INV-03, development: a proof for every length where the rest of the memory is measured by what it can still do in the future (claim 8 of README.md).
Usage: modal run research/INV-02/modal_exploratory.py --what futures_dev

state = (network restarted from the program j steps before) + rest d. The set of rests is |d . f| <= 1 for every face f. The faces are not chosen by hand:
  the first ones are the output, with all the room that there is, and the input of each hidden unit, with a side in proportion to what a restart changes it;
  each face f asks for others one step earlier: |d . J f| <= 1 - (what a restart changes f), for every matrix J of one step that can appear.
A face is added only if it is not a mix of those that we have, with weights that add up to 1 or less. When none is missing, the set is never left.
Only the state of the program and j + 1 inputs are cut into cells; nothing about later steps. Rounding: as in difference.py, a margin and not a proof."""
import itertools
import time

import numpy as np
from scipy.optimize import linprog

import geometry as G
import prove as R
import restart as Z
import shadow as S
import trained as T

EPS, LIMIT, MARGIN = S.EPS, 700., 1e-7
CONFIGS = [(j, k) for j in (0, 1, 2, 3) for k in (1.5, 4.)]     # inputs after the restart; side of each unit, over the most that one restart changes it
CELLS, HEAVY, FACES = 100000, 4, 2500                                  # most cells; units in doubt taken both ways; most faces


def jobs():
    nets = G.jobs()
    return [(r, "right", c) for r in nets for c in CONFIGS] + [(r, w, (1, 2.5)) for r in nets for w in S.WRONG]


def before(p, lo, hi, j):
    """Bounds of the input of each hidden unit in the step after the restart point: from u * s, j inputs, and then one more."""
    n, (mid, rad) = len(p["u"]), ((lo + hi) / 2, (hi - lo) / 2)
    c, A, E = mid[:, :1] * p["u"], np.zeros((len(lo), lo.shape[1], n)), np.zeros((len(lo), n))
    A[:, 0] = rad[:, :1] * p["u"]
    errors = np.zeros((len(lo), 0, n))
    for t in range(j + 1):
        a = c @ p["W"][:n] + mid[:, t + 1:t + 2] * p["W"][n] + p["b"]
        B, H = A @ p["W"][:n], errors @ p["W"][:n]
        B[:, t + 1] += rad[:, t + 1:t + 2] * p["W"][n]
        r = abs(B).sum(1) + abs(H).sum(1) + 1e-9
        if t == j:
            return a - r, a + r
        l, u = a - r, a + r
        mixed = (l < 0) & (u > 0)
        slope = np.where(mixed, u / np.where(mixed, u - l, 1), l >= 0)
        half, keep = np.where(mixed, -slope * l / 2, 0), mixed.any(0)
        c, A = (slope * a + half) @ p["V"] + p["c"], (B * slope[:, None]) @ p["V"]
        errors = np.concatenate([H * slope[:, None], half[:, None] * np.eye(len(p["b"]))[keep]], 1) @ p["V"]


def weight(F, f):
    """Least sum of weights with which f is a mix of the columns of F and their opposites, checked again outside the solver."""
    n, m = F.shape
    size = np.linalg.norm(f)
    if size == 0:
        return 0.
    a = linprog(np.ones(2 * m), A_eq=np.hstack([F, -F]), b_eq=f / size, method="highs")
    if a.status != 0:
        return np.inf
    w = a.x[:m] - a.x[m:]
    left = f / size - F @ w                                           # what the solver leaves is paid with the first n faces that give a base
    return float((abs(w).sum() + abs(np.linalg.lstsq(F, left, rcond=None)[0]).sum()) * size)


def swap(p, prog, j, F, lo, hi):
    """For each cell and face, the most that restarting one step later can change it; and the input to blame in each cell."""
    q = Z.Question(p, prog, j, 1, None, np.hstack([F, np.zeros((len(F), 1))]))
    out = [q.bound(lo[i:i + 256], hi[i:i + 256])[:2] for i in range(0, len(lo), 256)]
    return np.concatenate([o[0][:, :-1] for o in out]), np.concatenate([o[1] for o in out])


def dark(kind, importance):
    """Units in doubt that are not among the HEAVY most important ones of their cell."""
    two = kind == 2
    order = np.argsort(-np.where(two, importance, -1), axis=1)
    out = two.copy()
    np.put_along_axis(out, order[:, :HEAVY], False, 1)
    return out


def signs(low, high, live):
    return np.where(low - live > 0, 1, np.where(high + live < 0, 0, 2)).astype(np.int8)


def cut(p, prog, j, first, side, top, wide, until):
    """Cells of (state of the program, j + 1 inputs), and the side of each first face. Where there is no room, the side grows and the worst cells are halved."""
    sides = np.concatenate([[wide], np.full(j + 1, top)])
    lo, hi = -sides[None], sides[None]
    seen = lambda lo, hi: [lo, hi, *swap(p, prog, j, first, lo, hi), *before(p, lo, hi, j)]
    pool, start, side = seen(lo, hi), side, side.copy()
    while True:
        lo, hi, change, blame, low, high = pool
        F = first / side
        importance = side[1:] * np.linalg.norm(p["V"] @ F, axis=1)
        cost = change / side + (dark(signs(low, high, side[1:]), importance) * side[1:] / 2) @ abs(p["V"] @ F)
        worst = cost.max(0)
        if worst.max() <= .7 or time.perf_counter() > until or len(lo) >= CELLS:
            return lo, hi, side, float(worst.max())
        if len(lo) > 3750:                                      # with coarse cells the cost says little about the sides
            grow = np.clip(worst / .55, 1, 1.15)
            grow[0] = 1
            side = np.minimum(side * grow, start * 60)
        pick = np.argsort(-cost.max(1))[:max(64, len(lo) // 8)]
        pick = pick[cost.max(1)[pick] > .4]
        if not len(pick):
            continue
        l, h = halve(lo[pick], hi[pick], blame[pick], sides)
        pool = [np.concatenate([np.delete(a, pick, 0), b]) for a, b in zip(pool, seen(l, h))]


def halve(lo, hi, blame, sides):
    i, row = (blame / (1e-300 + blame.sum(1, keepdims=True)) + .5 * (hi - lo) / (2 * sides)).argmax(1), np.arange(len(lo))
    half = (lo + hi)[row, i] / 2
    lo, hi = np.concatenate([lo, lo]), np.concatenate([hi, hi])
    hi[row, i], lo[row + len(row), i] = half, half
    return lo, hi


def close(p, prog, j, first, side, lo, hi, until):
    """Smaller cells never undo what was asked with larger ones: a relation proved for a cell holds in its halves."""
    n, live, sides = len(p["u"]), side[1:], hi.max(0)
    importance = live * np.linalg.norm(p["V"] @ (first / side), axis=1)
    F = new = first / side
    out = dict(least_room=1., matrices=0, doubt=0, turns=0)
    while new.shape[1]:
        out["turns"] += 1
        reach = live[:, None] / 2 * abs(p["V"] @ new)

        def look(lo, hi):
            change, blame = swap(p, prog, j, new, lo, hi)
            kind = signs(*before(p, lo, hi, j), live)
            return [lo, hi, blame, kind, change + dark(kind, importance) @ reach]
        pool = look(lo, hi)
        for _ in range(14):                                           # smaller cells where some new face has little room
            bad = np.flatnonzero(pool[4].max(1) > .5)
            if not len(bad) or len(pool[0]) + len(bad) > CELLS or time.perf_counter() > until:
                break
            pool = [np.concatenate([np.delete(a, bad, 0), b]) for a, b in zip(pool, look(*halve(pool[0][bad], pool[1][bad], pool[2][bad], sides)))]
        lo, hi, _, kind, cost = pool
        kinds, which = np.unique(kind, axis=0, return_inverse=True)
        most = np.full((len(kinds), new.shape[1]), -np.inf)
        np.maximum.at(most, which.ravel(), cost)
        room = 1 - most - MARGIN
        out |= dict(cells=len(lo), faces=F.shape[1], least_room=min(out["least_room"], float(room.min())), doubt=max(out["doubt"], int((kinds == 2).sum(1).max())))
        if room.min() < .02:
            return None, out | dict(why="no room for the change of a restart")
        ways, group, some = [], [], dark(kinds, importance)
        for g, k in enumerate(kinds):                                 # units in doubt: the most important taken both ways, the others in the middle and paid
            i = np.flatnonzero((k == 2) & ~some[g])
            for way in itertools.product((0, 1), repeat=len(i)):
                q = np.where(k == 2, .5, k); q[i] = way
                ways.append(q); group.append(g)
        ways, group = np.array(ways), np.array(group)
        out["matrices"] = max(out["matrices"], len(ways))
        rest, base = [], np.linalg.pinv(F).T
        for i in range(0, len(ways), 200):
            come = np.einsum("nm,am,mf->afn", p["W"][:n], ways[i:i + 200], p["V"] @ new, optimize=True) / room[group[i:i + 200]][:, :, None]
            come = come.reshape(-1, n)
            rest.append(come[abs(come @ base).sum(1) > 1])
        rest, added = np.concatenate(rest), []
        while len(rest):
            if time.perf_counter() > until:
                return None, out | dict(why="time", faces=F.shape[1], missing=len(rest))
            size = abs(rest @ base).sum(1)
            rest = rest[size > 1]; size = size[size > 1]
            pick = np.argsort(-size)[:12]
            for f in rest[pick]:
                if weight(F, f) > 1:
                    F = np.column_stack([F, f]); added.append(f)
            rest = np.delete(rest, pick, 0)
            base = np.linalg.pinv(F).T
            if F.shape[1] > FACES:
                return None, out | dict(why="too many faces", faces=F.shape[1])
        new = np.array(added).T if added else np.zeros((n, 0))
    return F, out | dict(why="", faces=F.shape[1])


def certify(p, coef, j, wider, top, rng, limit=LIMIT):
    until, prog = time.perf_counter() + limit, S.Program(coef)
    n, wide = len(p["u"]), prog.range(top)
    if wide is None:
        return dict(proved=False, why="the program has no limit")
    near = Z.distance(p, prog, j, wide, top, rng, .005)
    if near > .9 * EPS:
        return dict(proved=False, why="output too far", near=near)
    first = np.column_stack([p["r"], p["W"][:n]])
    sides = np.concatenate([[wide], np.full(j + 1, top)])
    z = rng.uniform(-sides, sides, (6000, j + 2))
    z[::2] = np.sign(z[::2]) * sides
    seen = swap(p, prog, j, first, z, z)[0].max(0)
    side = np.maximum(wider * seen, .01 * abs(first).sum(0)) + 1e-6
    side[0] = EPS - near
    begin = side
    lo, hi, side, worst = cut(p, prog, j, first, side, top, wide, time.perf_counter() + limit / 2)
    F, out = close(p, prog, j, first, side, lo, hi, until)
    return dict(proved=F is not None, near=near, seen=float(seen[0]), room=EPS, worst=worst, grown=float((side / begin).max())) | out | (dict(F=F.T.tolist()) if F is not None else {})


def attack(p, prog, j, F, top, rng, runs=2000, length=200):
    """Largest |d . f| found in real sequences. Above 1 there is an error in our tools."""
    x = np.where(rng.random((runs, length)) < rng.choice([0, .3, .9], (runs, 1)), rng.choice([-top, top], (runs, length)), rng.uniform(-top, top, (runs, length)))
    go = lambda h, y: np.maximum(np.column_stack([h, y]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"]
    s, h, worst = [rng.uniform(-1, 1, runs)], None, 0.
    h = s[0][:, None] * p["u"]
    for t in range(1, length + 1):
        h = go(h, x[:, t - 1]); s.append(prog.step(s[-1], x[:, t - 1]))
        if t >= j:
            g = s[t - j][:, None] * p["u"]
            for i in range(t - j, t):
                g = go(g, x[:, i])
            worst = max(worst, float(abs((h - g) @ F).max()))
    return worst


def run(job):
    row, case, (j, wider) = job
    t0, task = time.perf_counter(), row["task"]
    p, _ = R.pieces(row["net"])
    seed = lambda i: np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), row["seed"], 1000 + i])
    coef = S.changed(R.find(p, task, seed(0))[0], case, task)
    out = certify(p, coef, j, wider, T.RULE[task][1], seed(1))
    F = out.pop("F", None)
    if out["proved"]:
        out["attack"] = attack(p, S.Program(coef), j, np.array(F).T, T.RULE[task][1], seed(3))
        out["error_1000"] = R.far(p, coef, task, seed(2))
        out["broken"] = out["error_1000"] > out["room"] or out["attack"] > 1
    out = dict(task=task, arm=row["arm"], seed=row["seed"], case=case, program=coef, j=j, wider=wider) | out | dict(seconds=time.perf_counter() - t0)
    table([out], False)
    return out


def table(rows, total=True):
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} {r['case']:17s} restart {r['j']} wider {r['wider']} | proved {str(r['proved']):5s} {r['seconds']:5.0f} s | {r['why']} | near {r.get('near', 9):.3f} swap seen {r.get('seen', 9):.4f} worst {r.get('worst', 9):.2f} grown {r.get('grown', 0):.0f} cells {r.get('cells', 0)} doubt {r.get('doubt', -1)} matrices {r.get('matrices', 0)} least room {r.get('least_room', 9):.2f} faces {r.get('faces', 0)} turns {r.get('turns', 0)} missing {r.get('missing', 0)}" + (f" | attack {r['attack']:.2f} 1000 steps {r['error_1000']:.4f} broken {r['broken']}" if r["proved"] else ""), flush=True)
    if total:
        S.count(rows)
