"""INV-03 (HYBRID.md, section 9): does a network follow a program with modes for inputs of any length? One map and one box of the rest for each mode (claims 20 and 21).
Usage: modal_exploratory.py --what modes. The bounds and the search that decide are those of whole.py; here are the paths between modes and the choice of the boxes."""
import itertools
import json
import time
from pathlib import Path

import numpy as np

import hidden as H
import hybrid as Y
import whole as U

LIMIT, CELLS = 600., 40
CONFIGS = [(degree, k) for k in (1, 2) for degree in (1, 2)]
WRONG = ("equations exchanged", "change missing", "wrong coefficient")


def jobs():
    here = Path(__file__).parent / "results"
    nets = {(r["task"], r["seed"]): r["net"] for r in Y.jobs()}
    read = [r for r in json.loads((here / "hybrid.json").read_text(encoding="utf8")) if r["good"] and r["margin"]]
    lend = next(r["program"] for r in read if (r["task"], r["seed"]) == ("margin 0.1 memory 4", 1))
    rows = []
    for r in read:
        base = dict(task=r["task"], seed=r["seed"], net=nets[r["task"], r["seed"]])
        if r["task"].startswith("margin"):
            has = bool(r.get("program"))
            rows += [base | dict(case="right" if has else "loses its mode", program=r["program"] if has else lend, degree=d, k=k) for d, k in CONFIGS]
            rows += [base | dict(case=w, program=changed(r["program"], w), degree=1, k=1) for w in WRONG if has]
        elif r["task"] == "by hand: two modes":
            rows.append(base | dict(case="right", program=r["program"], degree=1, k=1))
    return sorted(rows, key=lambda r: -r["k"])                        # the long ones first


def changed(program, case):
    out = json.loads(json.dumps(program))
    home = [next(a for a in laws if a["low"] < 0 < a["high"]) for laws in out["modes"]]
    if case == "equations exchanged":
        home[0]["law"], home[1]["law"] = home[1]["law"], home[0]["law"]
    elif case == "change missing":                                    # the largest inputs no longer leave the first mode
        next(a for a in out["modes"][out["first"]] if a["to"] != out["first"])["to"] = out["first"]
    else:                                                             # mode 1 remembers less
        home[1]["law"][1][0] *= .6
    return out


def expressions(law, z, x):
    """The next variable and the output, for the verifier. x is the real input; the law reads it from -1 to 1 inside its interval."""
    half = (law["high"] - law["low"]) / 2 or 1.
    known = [z, ("*", 1 / half, ("-", x, (law["low"] + law["high"]) / 2))]
    return [U.polynomial(H.powers(1), [row[i] for row in law["law"]], known) for i in (0, 1)]


def area(program):
    """For each mode, the cells of its variable that the program can reach: closed under one step for every allowed input. None if they leave the grid."""
    seen = []
    Y.run_program(program, Y.inputs(4000, 60, np.random.default_rng(0)), seen)
    z = np.concatenate([a[1][:, 0] for a in seen])
    if not np.isfinite(z).all():
        return None
    edges = np.linspace(z.min() - .15 * np.ptp(z) - 1e-3, z.max() + .15 * np.ptp(z) + 1e-3, CELLS + 1)
    on = np.zeros((len(program["modes"]), CELLS), bool)
    new = [(program["first"], int(np.searchsorted(edges, program["start"][0]) - 1))]
    on[new[0]] = True
    while new:
        q, i = new.pop()
        for law in program["modes"][q]:
            cut = np.linspace(law["low"], law["high"], 17)
            mid, rad = np.column_stack([np.full(16, (edges[i] + edges[i + 1]) / 2), (cut[1:] + cut[:-1]) / 2]), np.column_stack([np.full(16, (edges[i + 1] - edges[i]) / 2), np.diff(cut) / 2]) * (1 + 1e-9)
            c, A, err, _ = U.V.affine(expressions(law, ("x", 0), ("x", 1))[0], mid, rad)
            r = (abs(A) * rad).sum(1) + err + 1e-9
            if (c - r).min() <= edges[0] or (c + r).max() >= edges[-1]:
                return None
            for a, b in zip(np.searchsorted(edges, c - r, "right") - 1, np.searchsorted(edges, c + r, "left")):
                for j in range(a, b):
                    if not on[law["to"], j]:
                        on[law["to"], j] = True
                        new.append((law["to"], j))
    return [np.column_stack([edges[:-1][a], edges[1:][a]]) for a in on]


def paths(program, q, k):
    """All the ways of k steps from mode q: the laws used, and the last mode."""
    if k == 0:
        return [([], q)]
    return [([law, *rest], end) for law in program["modes"][q] for rest, end in paths(program, law["to"], k - 1)]


class Way(U.Question):
    """The question of whole.py along one path. Inputs: the variable, the k real inputs, and the rest in units of the box of the first mode."""

    def __init__(self, p, laws, degree, begin, end):
        (E, M, size), (E2, M2, size2), n = begin, end, len(p["u"])
        self.p, self.k, self.d, self.q, self.read = p, len(laws), 1, 1 + len(laws), M2 / size2
        self.move, terms, z = size[:, None] * np.linalg.inv(M), U.monomials(1, degree), ("x", 0)
        self.first = [U.polynomial(terms, E[:, i], [z]) for i in range(n)]
        for t, law in enumerate(laws):
            z, y = expressions(law, z, ("x", 1 + t))
        self.last = [U.polynomial(terms, self.read.T[j] @ E2.T, [z]) for j in range(n)] + [("*", 1 / U.EPS, y)]


def limits(cells, laws, n):
    side, rows = np.ones((len(cells), n)), np.ones((len(cells), 1))
    return (np.hstack([cells[:, :1], rows * [a["low"] for a in laws], -side]), np.hstack([cells[:, 1:], rows * [a["high"] for a in laws], side]))


def values(p, laws, degree, begin, end, v):
    """The same conditions at points, with their sign, only with the network and the program: no bounds."""
    (E, M, size), (E2, M2, size2), k, terms = begin, end, len(laws), U.monomials(1, degree)
    z, net = v[:, :1], H.system(p)
    h = U.table_of(z, terms) @ E + (v[:, 1 + k:] * size) @ np.linalg.inv(M)
    for t, law in enumerate(laws):
        x = v[:, 1 + t]
        new = H.features(z, (x - (law["low"] + law["high"]) / 2) / ((law["high"] - law["low"]) / 2 or 1.)) @ np.array(law["law"])
        z, h = new[:, :1], net[1](h, x)
    return np.column_stack([(h - U.table_of(z, terms) @ E2) @ M2 / size2, (net[2](h) - new[:, 1]) / U.EPS])


def attack(p, laws, degree, begin, end, cells, rng, many=4000, steps=25):
    """Largest and smallest value found of each condition: points at random, many at the limits, and climbing from the best."""
    low, high = limits(cells, laws, len(p["u"]))
    c = rng.integers(0, len(cells), many)
    a, b = low[c], high[c]
    v = np.where(rng.random(a.shape) < .5, np.where(rng.random(a.shape) < .5, a, b), a + (b - a) * rng.random(a.shape))
    both = lambda v: (lambda y: np.hstack([y, -y]))(values(p, laws, degree, begin, end, v))
    y, most = both(v), []
    for j in range(y.shape[1]):
        i = np.argsort(-y[:, j])[:60]
        best, top = v[i], y[i, j]
        for s in range(steps):
            new = np.clip(best + (b - a)[i] * rng.normal(size=best.shape) * .4 * .88 ** s * (rng.random(best.shape) < .5), a[i], b[i])
            got = both(new)[:, j]
            up = got > top
            best[up], top[up] = new[up], got[up]
        most.append(top.max())
    return np.array(most).reshape(2, -1) * [[1], [-1]]


def certify(p, program, degree, k, rng, limit=LIMIT, test=True):
    """`test`: stop when the conditions already fail at points. Without it, the verifier has to say it."""
    t0, n, many, first = time.perf_counter(), len(p["u"]), len(program["modes"]), program["first"]
    out, cells, terms, net = dict(proved=False), area(program), U.monomials(1, degree), H.system(p)
    if cells is None:
        return out | dict(why="the program is not known to stay in a region")
    x = Y.inputs(2000, 60, rng)
    top = max(a["high"] for a in program["modes"][first] if a["high"] < Y.EDGE)
    x[::2, 20:] = np.where(rng.random(x[::2, 20:].shape) < .5, rng.choice([-top, top], x[::2, 20:].shape), rng.uniform(-top, top, x[::2, 20:].shape))     # half of them, long without a large input
    seen, h, h_ = [], H.begin(net, len(x)), []
    Y.run_program(program, x, seen)
    for v in x.T:
        h = net[1](h, v)
        h_.append(h)
    q_, z_, h_ = np.array([a[0] for a in seen]), np.array([a[1][:, :1] for a in seen]), np.array(h_)
    live, maps, wide = [q for q in range(many) if len(cells[q])], {}, {}
    if any((q_ == q).sum() < 100 for q in live):
        return out | dict(why="a mode is hardly seen")
    for q in live:
        maps[q] = np.linalg.lstsq(U.table_of(z_[q_ == q], terms), h_[q_ == q], rcond=None)[0]
    # a mode is one side of a threshold and not a point: one direction is the output, the next ones go from mode to mode, and the limits are not symmetric
    M = np.linalg.qr(np.column_stack([p["r"], *(maps[q][0] - maps[live[0]][0] for q in live[1:]), np.eye(n)]))[0]
    for q in live:
        rest = (h_[q_ == q] - U.table_of(z_[q_ == q], terms) @ maps[q]) @ M
        if q == first:
            rest = np.vstack([rest, (p["u"] - U.table_of(np.array([program["start"]]), terms) @ maps[q]) @ M])
        wide[q] = np.array([rest.min(0) - 1e-4, rest.max(0) + 1e-4])
    ways = [(q, laws, end) for q in live for laws, end in paths(program, q, k)]

    def mode(q, box):
        """The map moved to the middle of the box, and the half of its sides."""
        E = maps[q].copy()
        E[0] += box[q].mean(0) @ np.linalg.inv(M)
        return E, M, np.ptp(box[q], axis=0) / 2

    def back(box, **more):
        """Where the memory comes back, from each box and by all the ways; and the largest condition."""
        low, high, top = {q: np.full(n, np.inf) for q in live}, {q: np.full(n, -np.inf) for q in live}, 0.
        for q, laws, end in ways:
            got = attack(p, laws, degree, mode(q, box), mode(end, box), cells[q], rng, **more)
            middle, half, top = box[end].mean(0), np.ptp(box[end], axis=0) / 2, max(top, abs(got).max())
            high[end], low[end] = np.maximum(high[end], middle + half * got[0, :n]), np.minimum(low[end], middle + half * got[1, :n])
        return {q: np.array([low[q], high[q]]) for q in live}, float(top)
    best, rounds = (np.inf, wide), 0
    for goal in (.7, .8, .9, .95):                                    # each box: what is seen, and what comes back filling only this part of it
        box = wide
        for _ in range(25):
            (came, top), rounds = back(box, many=1500, steps=10), rounds + 1
            if top < best[0]:
                best = top, box
            if top <= goal * 1.02 or top > 20 or time.perf_counter() - t0 > limit / 4:
                break
            box = {q: np.array([np.minimum(wide[q][0], a.mean(0) - np.ptp(a, axis=0) / 2 / goal), np.maximum(wide[q][1], a.mean(0) + np.ptp(a, axis=0) / 2 / goal)]) for q, a in came.items()}
        if best[0] <= goal * 1.05:
            break
    box = best[1]
    best = back(box)[1]
    out |= dict(cells=[len(c) for c in cells], paths=len(ways), rounds=rounds, at_points=best, seen={q: a.tolist() for q, a in wide.items()}, box={q: a.tolist() for q, a in box.items()}, boxes={q: [a.tolist() for a in mode(q, box)] for q in live})
    if test and best > .98:
        return out | dict(why="it does not come back, at single points")
    E, _, size = mode(first, box)
    begin = (p["u"] - U.table_of(np.array([program["start"]]), terms) @ E)[0] @ M / size
    if abs(begin).max() > 1:
        return out | dict(why="the start is outside the box")
    regions, tasks = 0, []
    for t in range(1, k + 1):                                         # the first times, from the real start
        for laws, end in paths(program, first, t):
            low, high = limits(np.array([[program["start"][0]] * 2]), laws, n)
            low[:, 1 + t:] = high[:, 1 + t:] = begin
            tasks.append((f"start, step {t}", first, laws, end, low, high))
    tasks += [("induction", q, laws, end, *limits(cells[q], laws, n)) for q, laws, end in ways]
    for i, (name, q, laws, end, low, high) in enumerate(tasks):
        a = Way(p, laws, degree, mode(q, box), mode(end, box)).solve(low, high, limit - (time.perf_counter() - t0))
        regions += a["regions"]
        if a["status"] != "certified":
            return out | dict(why=f"{name}: {a['status']}", regions=regions, questions=f"{i} of {len(tasks)}", bound=a["bound"], from_mode=q, to_mode=end, inputs=[[b["low"], b["high"]] for b in laws], at=a.get("at"), which=a.get("which"), done=a.get("done"))
    return out | dict(proved=True, why="", regions=regions, questions=f"{len(tasks)} of {len(tasks)}")


def runs(p, program, rng, many=600, steps=5000):
    """Real runs, a third of them with the allowed input that at each step separates most, a third with only small inputs, often at the limits. Largest difference between the outputs."""
    net, far, third = H.system(p), 0., many // 3
    top = max(a["high"] for a in program["modes"][0] if a["high"] < Y.EDGE)
    x = Y.inputs(many, steps, rng)
    small = rng.uniform(-top, top, (third, steps - 5))
    x[third:2 * third, 5:] = np.where(rng.random(small.shape) < .5, np.sign(small) * top, small)
    choices = np.array([-1, -.9, -top, -top / 2, 0, top / 2, top, .9, 1])
    state, h = json.loads(json.dumps(program)), H.begin(net, many)
    q, z = np.full(many, program["first"]), np.full((many, 1), program["start"][0])

    def step(q, z, v):
        new, to = np.zeros((len(q), 2)), q.copy()
        for m, laws in enumerate(state["modes"]):
            which = np.searchsorted([(a["high"] + b["low"]) / 2 for a, b in zip(laws, laws[1:])], v)
            for i, law in enumerate(laws):
                on = (q == m) & (which == i)
                new[on] = H.features(z[on], (v[on] - (law["low"] + law["high"]) / 2) / ((law["high"] - law["low"]) / 2 or 1.)) @ np.array(law["law"])
                to[on] = law["to"]
        return to, new[:, :1], new[:, 1]
    for t in range(steps):
        v = x[:, t]
        gaps = np.array([abs(net[2](net[1](h[:third], np.full(third, c))) - step(q[:third], z[:third], np.full(third, c))[2]) for c in choices])
        v[:third] = choices[gaps.argmax(0)]
        q, z, y = step(q, z, v)
        h = net[1](h, v)
        far = max(far, float(abs(net[2](h) - y).max()))
    return far


def run(row):
    t0, rng = time.perf_counter(), np.random.default_rng([row["seed"], len(row["task"]), row["degree"], row["k"], 968])
    p = {a: np.array(b, float) for a, b in row["net"].items()}
    out = {a: row[a] for a in ("task", "seed", "case", "degree", "k")} | certify(p, row["program"], row["degree"], row["k"], rng, test=row["case"] == "right")
    if out["proved"]:                                                 # attack on the finished proof
        cells, boxes = area(row["program"]), {q: tuple(np.array(a) for a in b) for q, b in out["boxes"].items()}
        out["attack"] = max(float(abs(attack(p, laws, row["degree"], boxes[q], boxes[end], cells[q], rng, 100000, 60)).max()) for q in boxes for laws, end in paths(row["program"], q, row["k"]))
    out["runs"] = runs(p, row["program"], rng, steps=5000 if out["proved"] or row["case"] != "right" else 1000)
    out |= dict(broken=bool(out["proved"] and (out["runs"] > U.EPS or out["attack"] > 1 + 1e-6)), seconds=time.perf_counter() - t0)
    table([out], False)
    return out


def table(rows, total=True):
    for r in rows:
        print(f"{r['task']} seed {r['seed']} | {r['case']:19s} degree {r['degree']} steps {r['k']} | proved {r['proved']} {r['seconds']:.0f} s | {r['why']} | at points {r.get('at_points', 9):.3f} rounds {r.get('rounds')} | questions {r.get('questions')} regions {r.get('regions')} | attack {r.get('attack')} real runs {r['runs']:.3f} broken {r['broken']}", flush=True)
    if total:
        for case in dict.fromkeys(r["case"] for r in rows):
            mine = [r for r in rows if r["case"] == case]
            print(f"{case}: networks proved {len({(r['task'], r['seed']) for r in mine if r['proved']})} of {len({(r['task'], r['seed']) for r in mine})}")
