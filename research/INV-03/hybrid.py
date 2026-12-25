"""INV-03, pilot (HYBRID.md): a network that learns a law with two modes, and a program with modes and equations read from it without being told.
Usage: modal_exploratory.py --what hybrid (controls built by hand), then hybrid_train, then hybrid again (controls and trained networks)"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

import hidden as H
import trained as T

EDGE, TOL, HOLD, MOST = .8, .05, 300, 10                              # where the law changes mode; answers nearer than TOL are the same; steps of waiting; most modes
TRAIN = [(margin, memory, seed) for margin in (.1, 0.) for memory in (2, 4) for seed in range(3)]


def inputs(runs, length, rng, margin=.1, ends=True):
    """Allowed inputs: |x| at most EDGE - margin, or at least EDGE + margin (3 of 10). With `ends`, half of the sequences are often at the limits."""
    low, high = EDGE - margin, EDGE + margin
    x = np.where(rng.random((runs, length)) < .3, rng.uniform(high, 1, (runs, length)) * rng.choice([-1, 1], (runs, length)), rng.uniform(-low, low, (runs, length)))
    if ends:
        x[::2] = np.where(rng.random(x[::2].shape) < .5, rng.choice([-1, -high, -low, low, high, 1], x[::2].shape), x[::2])
    return x


def truth(x):
    """z next = z/2 + x in mode 0 and -z/2 + x in mode 1; output z next. After the step, x > EDGE leaves mode 1 and x < -EDGE mode 0."""
    q, z, y = np.zeros(len(x)), np.zeros(len(x)), [np.zeros(len(x))]
    for v in x.T:
        z = (.5 - q) * z + v
        q = np.where(v > EDGE, 1., np.where(v < -EDGE, 0., q))
        y.append(z)
    return np.array(y)


def train(job):
    margin, memory, seed = job
    t0, key, (steps, batch, rate, starts) = time.perf_counter(), [int(margin * 100), memory, seed], H.RECIPE
    rng = np.random.default_rng(key + [960])

    def draw(_, runs, length, rng):
        x = inputs(runs, length, rng, margin, False)
        return x, truth(x), np.ones(runs)

    def worst(p, last, length=T.LENGTH, runs=10000):
        x = inputs(runs, length, np.random.default_rng(key + [last]), margin)
        return float(abs(T.forward(p, np.ones(runs), x)[0] - truth(x)).max())
    some = [T.learn(T.start(memory, 64, rng), "", 2000, batch, rate, rng, draw=draw)[0] for _ in range(starts)]
    test = draw("", 10000, T.LENGTH, rng)
    p, curve = T.learn(min(some, key=lambda q: T.slopes(q, *test)[0]), "", steps, batch, rate, rng, lambda q: worst(q, 961), draw)
    error = worst(p, 962)
    return dict(task=f"margin {margin} memory {memory}", margin=margin, seed=seed, error=error, good=error <= H.GOOD, error_1000=worst(p, 963, 1000, 500), curve=curve,
                seconds=time.perf_counter() - t0, net={k: v.tolist() for k, v in p.items()})


def by_hand():
    """The law without error in 6 units and 2 numbers of memory (mode, z). The first two units put the mode back at exactly 0 or 1."""
    W = [[16, 16, 0, 0, 2.5, 2.5], [0, 0, .5, -.5, 1, -1], [10, 10, 1, -1, 0, 0]]
    V = [[1, 0], [-1, 0], [0, 1], [0, -1], [0, -1], [0, 1]]
    return {k: np.array(v, float) for k, v in dict(W=W, b=[-7.5, -8.5, 0, 0, -2.5, -2.5], V=V, c=[0, 0], r=[0, 1], d=[0], u=[0, 0]).items()}


def controls():
    """Networks with a known answer: how many modes there are, or None if what stays does not take separate values."""
    two, one, slow = by_hand(), by_hand(), by_hand()
    one["V"][:, 0] = 0
    slow["V"][:, 0] = 0
    slow["W"][1:, 2:4] = [[.999, -.999], [.05, -.05]]
    other = next(r["net"] for r in json.loads((Path(__file__).parent / "results" / "hidden_train.json").read_text(encoding="utf8")) if r["task"] == "average")
    mixed = H.join(two, other, np.random.default_rng(964))
    return [dict(task=f"by hand: {name}", margin=.1, seed=0, error=0., good=True, right=right, net={k: np.asarray(v).tolist() for k, v in p.items()})
            for name, right, p in (("two modes", 2, two), ("two modes, unused memory, mixed", 2, mixed), ("one mode", 1, one), ("fades very slowly", None, slow))]


def groups(points):
    """Points joined by steps of at most TOL: number of groups, group of each point, and if they are separate values (narrow groups, far apart)."""
    label = fcluster(linkage(points, "single", "chebyshev"), TOL, "distance") - 1
    n = label.max() + 1
    if n > MOST:
        return n, label, False
    low, high = (np.array([f(points[label == i], 0) for i in range(n)]) for f in (np.min, np.max))
    width = (high - low).max()
    centre = (low + high) / 2
    gap = min((abs(centre[i] - centre[j]).max() for i in range(n) for j in range(i)), default=np.inf)
    return n, label, bool(width <= min(TOL, gap / 5))


def wait(net, h, v, steps=HOLD):
    for _ in range(steps):
        h = net[1](h, np.full(len(h), v))
    return h


def scaled(net, start, low, high):
    """The network from another first memory, with [-1, 1] for the inputs from low to high."""
    middle, half = (low + high) / 2, (high - low) / 2 or 1.
    return start, lambda h, x: net[1](h, middle + half * x), net[2]


def extract(net, rng, margin):
    """Modes: what is still separate after a long wait with the same input. Then the table of modes, and one law for each mode and interval of inputs."""
    grid = np.round(np.linspace(-1, 1, 41), 2)
    grid = grid[(abs(grid) <= EDGE - margin + 1e-9) | (abs(grid) >= EDGE + margin - 1e-9)]
    futures, h = inputs(20, 3, rng, margin), H.play(net, H.begin(net, 300), inputs(300, 40, rng, margin))[0]
    seen = [groups(H.answers(net, wait(net, h, v), futures)) for v in grid]
    out = dict(modes=None, seen=[[float(v), int(s[0]), s[2]] for v, s in zip(grid, seen)])
    if not all(s[2] for s in seen):
        return out | dict(why="what stays after the wait does not take separate values"), None
    many = max(s[0] for s in seen)
    rest = np.flatnonzero([s[0] == many for s in seen])
    rest = rest[len(rest) // 2]
    end, label = wait(net, h, grid[rest]), seen[rest][1]
    starts = np.array([end[label == q][0] for q in range(many)])
    centres = H.answers(net, starts, futures)
    mode = lambda h: abs(H.answers(net, wait(net, h, grid[rest]), futures)[:, None] - centres).max(2).argmin(1)

    pool = np.vstack([H.play(net, H.begin(net, 1000), inputs(1000, t, rng, margin))[0] for t in (1, 3, 40)])
    now = mode(pool)
    after = np.array([mode(net[1](pool, np.full(len(pool), v))) for v in grid])
    count = np.array([[np.bincount(a[now == q], minlength=many) for a in after] for q in range(many)])     # mode, input, next mode
    out |= dict(modes=int(many), rest=float(grid[rest]), table=count.argmax(2).tolist(), grid=grid.tolist(), agree=float((count.max(2) / count.sum(2)).min()))

    cuts, readings = [], []
    for q in range(many):                                             # neighbours in the grid with the same next mode
        row, parts = count[q].argmax(1), [[0]]
        for i in range(1, len(grid)):
            if row[i] == row[i - 1] and grid[i] - grid[i - 1] < .06:
                parts[-1].append(i)
            else:
                parts.append([i])
        cuts.append([(float(grid[a[0]]), float(grid[a[-1]]), int(row[a[0]]), rest in a) for a in parts])
        low, high = next(c[:2] for c in cuts[q] if c[3])
        own = scaled(net, starts[q], low, high)
        got, read = H.discover(own, rng)
        if read is None:
            return out | dict(why=f"no equations inside mode {q}", tried=got["tried"]), None
        readings.append((own, *read, np.array(got["tried"][-1]["law"])))

    def variables(q, h):
        own, futures, zero, G, _ = readings[q]
        return (H.answers(own, h, futures) - zero) @ G
    first = int(mode(net[0][None])[0])
    program = dict(first=first, start=variables(first, net[0][None])[0].tolist(), modes=[])
    for q in range(many):
        laws, mine = [], pool[now == q]
        for low, high, to, home in cuts[q]:
            part = scaled(net, starts[q], low, high)
            if home:
                law = readings[q][4]
            else:
                h, x = mine[rng.integers(0, len(mine), 2000)], H.inputs(2000, 1, rng)[:, 0]
                new = part[1](h, x)
                law = np.linalg.lstsq(H.features(variables(q, h), x), np.column_stack([variables(to, new), net[2](new)]), rcond=None)[0]
            laws.append(dict(low=low, high=high, to=to, law=law.tolist(), words=H.words(np.round(law, 2))))
        program["modes"].append(laws)
    return out | dict(why="", variables=[r[4].shape[1] - 1 for r in readings], program=program), program


def run_program(program, x, seen=None):
    """Only numbers of the program: no network. In `seen`, the mode and the variables after each step."""
    q, z, y = np.full(len(x), program["first"]), np.zeros((len(x), H.MOST)), []
    z[:, :len(program["start"])] = program["start"]
    for v in x.T:
        q2, z2, out = q.copy(), np.zeros_like(z), np.zeros(len(x))
        for m, laws in enumerate(program["modes"]):
            which = np.searchsorted([(a["high"] + b["low"]) / 2 for a, b in zip(laws, laws[1:])], v)
            for i, one in enumerate(laws):
                on, law = (q == m) & (which == i), np.array(one["law"])
                d, half = law.shape[0], (one["high"] - one["low"]) / 2 or 1.
                d = next(n for n in range(1, H.MOST + 1) if len(H.powers(n)) == d)
                new = H.features(z[on, :d], (v[on] - (one["low"] + one["high"]) / 2) / half) @ law
                z2[on, :law.shape[1] - 1], out[on], q2[on] = new[:, :-1], new[:, -1], one["to"]
        q, z = q2, z2
        if seen is not None:
            seen.append((q, z))
        y.append(out)
    return np.array(y).T


def jobs():
    file = Path(__file__).parent / "results" / "hybrid_train.json"
    return controls() + (json.loads(file.read_text(encoding="utf8")) if file.exists() else [])


def run(row):
    t0, rng, margin = time.perf_counter(), np.random.default_rng([row["seed"], 965]), row["margin"]
    net = H.system(row["net"])
    out, program = extract(net, rng, margin)
    if program:
        grid, table = np.array(out["grid"]), np.array(out["table"])
        if out["modes"] == 2:                                         # only to judge: the first memory is in the mode 0 of the law
            a = program["first"]
            out["right_table"] = bool((table == np.where(grid > EDGE, 1 - a, np.where(grid < -EDGE, a, np.arange(2)[:, None]))).all())
        for name, runs, length in (("far_50", 2000, 50), ("far_1000", 500, 1000)):
            x = inputs(runs, length, rng, margin)
            out[name] = float(abs(run_program(program, x) - H.play(net, H.begin(net, runs), x)[1]).max())
    if not row["task"].startswith("by hand: "):                       # the method that we had, with the same allowed inputs
        usual, H.inputs = H.inputs, lambda runs, length, rng: inputs(runs, length, rng, margin)
        old = H.discover(net, rng)[0]
        H.inputs = usual
        out["without_modes"] = dict(found=old["found"], far=[t["far"] for t in old["tried"]])
    return {k: row[k] for k in ("task", "margin", "seed", "error", "good")} | dict(right=row.get("right", 2), error_1000=row.get("error_1000")) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:45s} seed {r['seed']} good {r['good']} error {r['error']:.3f} in 1000 steps {r['error_1000']} | modes {r['modes']} (right {r['right']}) table right {r.get('right_table')} agree {r.get('agree')} variables {r.get('variables')} | program 50 steps {r.get('far_50')} 1000 steps {r.get('far_1000')} | without modes {r.get('without_modes')} | {r['why']} | {r['seconds']:.0f} s")
        for q, laws in enumerate(r.get("program", {}).get("modes", [])):
            for a in laws:
                print(f"      mode {q}, x from {a['low']} to {a['high']} -> mode {a['to']}: {a['words']}")
