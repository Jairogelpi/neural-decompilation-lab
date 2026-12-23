"""INV-03, development: proof for every length with the program as the coordinates of the memory of the network (claim 6 of README.md).
Usage: modal run research/INV-02/modal_exploratory.py --what shadow_dev

state of the network at time t = anchor(state of the PROGRAM at t, last input) + rest, with the rest in a box.
Proved by the verifier: (1) from any such state, after k steps of both, the new rest is in the same box and the output is within EPS of the program;
The way is cut into short parts, with a box after each one, because the verifier answers short questions;
(2) the same at the times 1 … k, from the real start. By induction both hold at every time. The program does not need to fade."""
import time

import numpy as np

import geometry as G
import one_step as O
import prove as R
import several_steps as Q
import trained as T
import verifier as V

EPS, WAIT, LIMIT = .15, 120., 1500.                                   # bound of the output, the one of TRAINED.md; seconds for a question and for a network
CONFIGS = [("line", q) for q in ((1,), (2,), (3,), (2, 2), (3, 2), (3, 3), (2, 2, 2))] + [("units", q) for q in ((3,), (3, 3), (4,))]
WRONG = ("wrong coefficient", "other task")
ORDER = ("1", "s", "x", "ss", "sx", "xx")


def jobs():
    nets = G.jobs()
    return [(r, "right", c) for r in nets for c in CONFIGS] + [(r, w, c) for r in nets for w in WRONG for c in (("line", (3,)), ("line", (2, 2)), ("units", (3, 3)))]


class Program:
    def __init__(self, coef):
        self.coef, self.c, self.f = coef, np.array([coef.get(k, 0.) for k in ORDER]), R.program(coef)

    def step(self, s, x):
        return R.features(s, x) @ self.c

    def slopes(self, s, x):
        _, a, b, aa, ab, bb = self.c
        return a + 2 * aa * s + ab * x, b + ab * s + 2 * bb * x

    def after(self, first, inputs):
        """The program after some steps, as one expression. `first` and `inputs` are numbers of inputs of the question."""
        def put(e, s, x):
            return s if e == R.S else x if e == R.X else e if not isinstance(e, tuple) else (e[0], put(e[1], s, x), put(e[2], s, x))
        s = ("x", first)
        for i in inputs:
            s = put(self.f, s, ("x", i))
        return s

    def range(self, top):
        """R such that |s| <= R for ever, or None."""
        c, r = abs(self.c), 1.
        for _ in range(200):
            new = max(1., c @ [1, r, top, r * r, r * top, top * top])
            if new <= r:
                return r
            r = new * (1 + 1e-12) if new - r > 1e-9 else r + 1e-6
            if r > 10:
                return None
        return None


def describe(p, prog, kind, top, rng, runs=3000, length=30):
    x = rng.uniform(-top, top, (runs, length))
    x = np.where(rng.random((runs, length)) < rng.choice([0, .3, .9], (runs, 1)), np.sign(x) * top, x)
    s = rng.uniform(-1, 1, runs)
    h, C, H, Z = s[:, None] * p["u"], [], [], []
    for t in range(length):
        z = np.maximum(np.column_stack([h, x[:, t]]) @ p["W"] + p["b"], 0)
        h, s = z @ p["V"] + p["c"], prog.step(s, x[:, t])
        C.append(np.column_stack([np.ones(runs), s, x[:, t]])); H.append(h); Z.append(z)
    C, H, Z = map(np.concatenate, (C, H, Z))
    if kind == "units":
        a = np.linalg.lstsq(C, Z, rcond=None)[0]
        return a, None, np.maximum(abs(Z - C @ a).max(0), 1e-3)
    a = np.linalg.lstsq(C, H, rcond=None)[0]
    d, r = H - C @ a, p["r"]
    M = r[:, None]
    if len(r) > 1:
        rest = np.linalg.svd(r[:, None])[0][:, 1:]
        M = np.column_stack([r, rest @ np.linalg.eigh(np.cov((d @ rest).T))[1]])
    return a, M, np.maximum(abs(d @ M).max(0), 1e-3)


def ends(p, prog, kind, a, M, size, k, z, which, sign, M2=None, size2=None):
    """One coordinate of the new rest for each row, in units of the box (the last one is the output minus the program), and its gradient. z = (s, last input, k inputs, rest)."""
    d = len(size)
    move = size[:, None] * (p["V"] if kind == "units" else np.linalg.inv(M))
    base, shift = (a @ p["V"], p["c"]) if kind == "units" else (a, 0.)
    M, size = M if M2 is None else M2, size if size2 is None else size2
    y = z[:, 1:k + 2]
    h = np.column_stack([np.ones(len(z)), z[:, 0], y[:, 0]]) @ base + shift + z[:, k + 2:] @ move
    on, S = [], [z[:, 0]]
    for i in range(1, k + 1):
        v = np.column_stack([h, y[:, i]]) @ p["W"] + p["b"]
        on.append(v > 0)
        v = np.maximum(v, 0)
        h = v @ p["V"] + p["c"]
        S.append(prog.step(S[-1], y[:, i]))
    C = np.column_stack([np.ones(len(z)), S[-1], y[:, k]])
    new = (v - C @ a) / size if kind == "units" else (h - C @ a) @ M / size
    value = sign * np.column_stack([new, h @ p["r"] + p["d"] - S[-1]])[np.arange(len(z)), which]
    out = which == d
    inner = np.where(out, 0, which)
    if kind == "units":
        gz = np.where(out[:, None], p["V"] @ p["r"], np.eye(d)[inner] / size)
        ga = -(a / size)[:, inner].T
    else:
        gz = np.where(out[:, None], p["r"], (M / size).T[inner]) @ p["V"].T
        ga = -(a @ M / size)[:, inner].T
    ga = np.where(out[:, None], [0., -1., 0.], ga)
    g, gs = np.zeros_like(z), ga[:, 1]
    g[:, k + 1] += ga[:, 2]
    for i in range(k, 0, -1):
        gin = (gz * on[i - 1]) @ p["W"].T
        ds, dx = prog.slopes(S[i - 1], y[:, i])
        g[:, 1 + i] += gin[:, -1] + gs * dx
        gs, gh = gs * ds, gin[:, :-1]
        gz = gh @ p["V"].T
    g[:, 0], g[:, k + 2:] = gs + gh @ base[1], gh @ move.T
    g[:, 1] += gh @ base[2]
    return value, g * sign[:, None]


def far(p, prog, kind, a, M, size, k, hi, rng, M2=None, size2=None, tries=30, rounds=8):
    """How far each coordinate can go, from below."""
    d = len(size)
    which, sign = np.tile(np.arange(d + 1), 2 * tries), np.tile(np.repeat([1., -1.], d + 1), tries)
    z, best = rng.uniform(-hi, hi, (len(which), len(hi))), np.zeros(d + 1)
    top, at = np.full(len(z), -np.inf), z.copy()
    for turn in range(rounds + 12):
        value, g = ends(p, prog, kind, a, M, size, k, z, which, sign, M2, size2)
        np.maximum.at(best, which, value)
        at = np.where((value > top)[:, None], z, at)
        top = np.maximum(top, value)
        # first jump to corners; then smaller and smaller moves from the best point of each one, which may be inside
        z = np.where(g > 0, hi, -hi) if turn < rounds else np.clip(at + np.sign(rng.normal(size=at.shape)) * (rng.random(at.shape) < .2) * hi * .6 ** (turn - rounds) if turn % 2 else at + np.sign(g) * hi * .6 ** (turn - rounds), -hi, hi)
    return best


def early(p, prog, kind, a, M, k, top, rng):
    """Largest rest at the times 1 … k from the real start, on corners and random points."""
    x = rng.uniform(-top, top, (20000, k))
    x[::2] = np.sign(x[::2]) * top
    s = rng.uniform(-1, 1, len(x)); s[::4] = np.sign(s[::4])
    h, most = s[:, None] * p["u"], 0.
    for t in range(k):
        z = np.maximum(np.column_stack([h, x[:, t]]) @ p["W"] + p["b"], 0)
        h, s = z @ p["V"] + p["c"], prog.step(s, x[:, t])
        C = np.column_stack([np.ones(len(x)), s, x[:, t]])
        most = np.maximum(most, abs(z - C @ a if kind == "units" else (h - C @ a) @ M).max(0))
    return most


def turned(p, prog, kind, a, M, size, k, hi, rng):
    """Directions for the rest after a part, from where the box goes: long and thin images stay thin. The first one is always the output."""
    if kind == "units" or len(size) == 1:
        return M
    z = rng.uniform(-hi, hi, (6000, len(hi)))
    z[::2] = np.sign(z[::2]) * hi
    h = np.column_stack([np.ones(len(z)), z[:, 0], z[:, 1]]) @ a + (z[:, k + 2:] * size) @ np.linalg.inv(M)
    s = z[:, 0]
    for i in range(k):
        x = z[:, 2 + i]
        h, s = np.maximum(np.column_stack([h, x]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"], prog.step(s, x)
    d = h - np.column_stack([np.ones(len(z)), s, x]) @ a
    rest = np.linalg.svd(p["r"][:, None])[0][:, 1:]
    return np.column_stack([p["r"], rest @ np.linalg.eigh(np.cov((d @ rest).T))[1]])


def certify(p, net, coef, kind, parts, top, rng, engine=None):
    t0, prog, n, total = time.perf_counter(), Program(coef), len(p["u"]), sum(parts)
    wide = prog.range(top)
    if wide is None:
        return dict(proved=False, why="the program has no limit")
    a, M, first = describe(p, prog, kind, top, rng)
    d = len(first)
    limits = lambda k: np.concatenate([[wide], np.full(k + 1, top), np.ones(d)])

    def cycle(size, given=()):
        """The boxes along the way: [(k, directions and size before, the same after, how far it goes)]. The last one is compared with the first."""
        way, now, width = [], M, size
        for i, k in enumerate(parts):
            if i == len(parts) - 1:
                way.append((k, now, width, M, size, far(p, prog, kind, a, now, width, k, limits(k), rng, M, size)))
            elif i < len(given):
                way.append(given[i])
                now, width = given[i][3], given[i][4]
            else:
                new = turned(p, prog, kind, a, now, width, k, limits(k), rng)
                one = np.ones(d)
                reach = np.maximum(far(p, prog, kind, a, now, width, k, limits(k), rng, new, one)[:-1], 1e-3) * 1.2
                way.append((k, now, width, new, reach, np.full(d + 1, 1 / 1.2)))
                now, width = new, reach
        return way

    fits = lambda way: way[-1][-1][:-1].max() <= .85 and way[-1][-1][-1] <= .6 * EPS
    size = np.maximum(first, early(p, prog, kind, a, M, total, top, rng)) * 1.2
    for _ in range(80):                                               # grow the box, with some room for the verifier
        way = cycle(size)
        best = way[-1][-1]
        if best[:-1].max() <= .85 or not np.isfinite(best).all():
            break
        size = size * np.where(best[:-1] > .85, np.maximum(best[:-1] / .8, 1.02), 1)
        if (size > 1e3 * first).any():
            break
    if fits(way):                                                     # the largest box, not the smallest: a small one asks the verifier for more precision
        groups = [np.ones(d, bool)] * 30 + [size <= np.quantile(size, q) for q in (.75, .5, .25)] * 6
        stop = False
        for group in groups:
            if group.all() and stop:
                continue
            new = np.where(group, size * 1.4, size)
            q = cycle(new)
            if fits(q):
                size, way = new, q
            elif group.all():
                stop = True
    if engine:                                                        # another way to prove it: difference.py
        return engine(p, prog, kind, parts, a, M, first, size, cycle, wide, top, t0)
    out = dict()

    base, shift = (a @ p["V"], p["c"]) if kind == "units" else (a, np.zeros(n))

    def question(steps, start, i, inputs, M, size):
        """|coordinate i of the rest| after `steps` steps, in the box given; i = d is the output minus the program."""
        whole = Q.unroll(net, n, 1, steps)
        if i == d:
            whole, P = O.after(whole, p["r"][:, None], p["d"]), prog.after(0, inputs)
        else:
            if kind == "units":
                whole, A = whole[:-1] + [(np.eye(d)[:, i:i + 1] / size[i], np.zeros(1))], a[:, i] / size[i]
            else:
                whole, A = O.after(whole, M[:, i:i + 1] / size[i], np.zeros(1)), a @ M[:, i] / size[i]
            whole = O.after(whole, np.eye(1), -A[:1])
            P = ("+", ("*", float(A[1]), prog.after(0, inputs)), ("*", float(A[2]), ("x", inputs[-1])))
        return O.before(*start, whole), P

    asked = 0
    def ask(steps, start, i, inputs, box, M, size, wait):
        nonlocal asked
        asked += 1
        left = LIMIT - (time.perf_counter() - t0)
        if left <= 0:
            return dict(status="no time")
        try:
            return V.verify(*question(steps, start, i, inputs, M, size), [(-box, box)], EPS if i == d else 1., min(wait, left))
        except ValueError as e:                                       # the verifier does not accept the question
            return dict(status="refused: " + str(e))

    def attempt(size, way):
        """None if everything is proved. Otherwise the reason, and a larger first box to try, if there is one."""
        larger = lambda i, by: size * np.where(np.arange(d) == i, by, 1)
        for part in range(len(parts)):
            k, M1, size1, M2, size2, best = way[part]
            last, size2 = part == len(parts) - 1, size2.copy()
            W = np.zeros((k + 2 + d, n + k))
            W[0, :n], W[1, :n], W[2:k + 2, n:], W[k + 2:, :n] = base[1], base[2], np.eye(k), size1[:, None] * (p["V"] if kind == "units" else np.linalg.inv(M1))
            start = W, np.concatenate([base[0] + shift, np.zeros(k)])
            for i in np.argsort(-best / np.append(np.ones(d), EPS)):  # the hardest first
                if i == d and not last:
                    continue
                for _ in range(6):
                    q = ask(k, start, i, range(2, k + 2), limits(k), M2, size2, WAIT if last else 20.)
                    by = q["error"] * 1.1 if q["status"] == "counterexample" else q.get("bound", np.inf) * 1.0001
                    if q["status"] == "certified" or last or not np.isfinite(by):
                        break
                    size2[i] *= by                                    # an intermediate box can be as large as the verifier needs
                    if q["status"] == "undetermined":                 # `bound` is already proved: it is the size of the box
                        q["status"] = "certified"
                        break
                if q["status"] != "certified":
                    return f"part {part + 1}: {q['status']}", larger(i, by) if last and i < d and np.isfinite(by) and by < 30 else None
            if not last and (size2 != way[part][4]).any():            # the boxes after this one have to be made again
                way = cycle(size, way[:part] + [(k, M1, size1, M2, size2, best)])
                if way[-1][-1][:-1].max() > 1 or way[-1][-1][-1] > EPS:
                    i = int(way[-1][-1][:-1].argmax())
                    return "the rest does not come back with proved boxes", larger(i, way[-1][-1][i] * 1.1) if way[-1][-1][i] > 1 else None
        for t in range(1, total + 1):                                 # from the real start, in the first box
            W = np.zeros((1 + t, n + t)); W[0, :n], W[1:, n:] = p["u"], np.eye(t)
            for i in range(d + 1):
                q = ask(t, (W, np.zeros(n + t)), i, range(1, t + 1), np.concatenate([[1.], np.full(t, top)]), M, size, WAIT)
                if q["status"] != "certified":
                    by = q["error"] * 1.1 if q["status"] == "counterexample" else q.get("bound", np.inf) * 1.0001
                    return f"start, step {t}: {q['status']}", larger(i, by) if i < d and np.isfinite(by) and by < 30 else None
        return None, None

    for tries in range(1, 13):
        best = way[-1][-1]
        out = dict(largest=float(best[:-1].max()), output=float(best[-1]), tries=tries, asked=asked)
        if not best[:-1].max() <= 1 or not best[-1] <= EPS:
            return out | dict(proved=False, why=out.get("why", "output too far" if best[:-1].max() <= 1 else "the rest does not come back"))
        why, new = attempt(size, way)
        if why is None:
            zero = float(abs(p["u"] @ p["r"] - 1) + abs(p["d"][0]))
            return out | dict(proved=zero <= EPS, why="", asked=asked)
        if new is None or time.perf_counter() - t0 > LIMIT:
            break
        size = new
        for _ in range(20):                                           # a larger side may make the others larger
            way = cycle(size)
            q = way[-1][-1][:-1]
            if q.max() <= .97 or not np.isfinite(q).all() or (size > 1e3 * first).any():
                break
            size = size * np.where(q > .97, q * 1.05, 1)
    return out | dict(proved=False, why=why, asked=asked)


def changed(coef, case, task):
    """The program found, or a wrong one for the control."""
    if case == "wrong coefficient":
        big = max(coef, key=lambda q: abs(coef[q]))
        return coef | {big: round(coef[big] + .3, 2)}
    if case == "other task":
        return {"sx": 1.} if task == "average" else {"s": .5, "x": .5}
    return coef


def run(job):
    row, case, (kind, k) = job
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    seed = lambda i: np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), row["seed"], 940 + i])
    coef = changed(R.find(p, task, seed(0))[0], case, task)
    out = certify(p, net, coef, kind, tuple(k), T.RULE[task][1], seed(1))
    if out["proved"]:
        out["error_1000"] = R.far(p, coef, task, seed(2))
        out["broken"] = out["error_1000"] > EPS
    return dict(task=task, arm=row["arm"], seed=row["seed"], case=case, program=coef, kind=kind, parts=k) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} {r['case']:17s} {r['kind']:5s} {'+'.join(map(str, r['parts'])):8s} | proved {str(r['proved']):5s} {r['seconds']:5.0f} s | {r['why']} | tries {r.get('tries', 0)} rest {r.get('largest', 9):.2f} output {r.get('output', 9):.3f} questions {r.get('asked', 0)}" + (f" | 1000 steps {r['error_1000']:.4f} broken {r['broken']}" if r["proved"] else ""))
    count(rows)


def count(rows):
    for case in ("right",) + WRONG:
        some = {}
        for r in rows:
            if r["case"] == case:
                some[r["task"], r["arm"]] = some.get((r["task"], r["arm"]), False) or r["proved"]
        print(f"{case}: proved with some description {sum(some.values())} of {len(some)}")
