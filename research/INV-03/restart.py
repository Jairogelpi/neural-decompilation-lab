"""INV-03, development: the anchor is the network itself, restarted from the state of the program j steps before (claim 7 of README.md).
Usage: modal run research/INV-02/modal_exploratory.py --what restart_dev

state at time t = (the network started from the state of the PROGRAM at t - j, with the last j inputs) + rest, with the rest in a box.
Proved: from any such state, k steps later the new rest is in the same box. The new rest has two parts, and both are differences between two copies of the network:
  what is left of the old rest, and what is left of having restarted k steps later.
Rounding: as in difference.py, a margin and not a proof."""
import time

import numpy as np

import difference as D
import geometry as G
import prove as R
import shadow as S
import trained as T
import verifier as V

LIMIT, EPS = 1500., S.EPS
CONFIGS = [(1, k) for k in (1, 2, 3, 4)] + [(j, k) for j in (2, 3, 4) for k in (1, 2, 3, 4, 6) if (j, k) != (4, 1)]


def jobs():
    nets = G.jobs()
    return [(r, "right", c) for r in nets for c in CONFIGS] + [(r, w, (2, 2)) for r in nets for w in S.WRONG]


class Question(D.Question):
    """Inputs: state of the program, j + k inputs, and the rest at time j if there is one. The answer is the new rest at time j + k, read with `read`."""

    def __init__(self, p, prog, j, k, back, read):
        self.p, self.j, self.k, self.back, self.read = p, j, k, back, read
        self.q, self.d, self.start, self.output = 1 + j + k, 0 if back is None else len(back), False, True
        self.expr, self.size2 = prog.after(0, range(1, k + 1)), np.ones(read.shape[1] - 1)

    def bound(self, lo, hi):
        p, B, q, d = self.p, len(lo), self.q, self.d
        n, m = p["V"].shape[1], p["V"].shape[0]
        Wh, wx = p["W"][:n], p["W"][n]
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        dims = q + d
        c, A, E = mid[:, :1] * p["u"], np.zeros((B, q, n)), np.zeros((B, 0, n))                # the first copy, without rest: centre, inputs, errors
        A[:, 0] = rad[:, :1] * p["u"]
        why = np.zeros((B, dims, 0))                                                          # what each input has to do with each error
        parts = []                                                                            # differences with the first copy: [centre, inputs, errors, causes, sign]
        for t in range(self.j + self.k + 1):
            if t == self.j and d:
                F = np.zeros((B, dims, n))
                F[:, q:] = rad[:, q:, None] * self.back
                parts.append([mid[:, q:] @ self.back, F, np.zeros((B, 0, n)), np.zeros((B, dims, 0)), 1])
            if t == self.k:                                                                   # the copy restarted from the program
                sc, sA, se, sw = V.affine(self.expr, mid[:, :q], rad[:, :q])
                F = np.zeros((B, dims, n))
                F[:, :q] = (sA * rad[:, :q])[:, :, None] * p["u"] - A
                share = np.concatenate([sw / (1e-300 + sw.sum(1, keepdims=True)), np.zeros((B, d))], 1)
                parts.append([sc[:, None] * p["u"] - c, F, np.concatenate([E, se[:, None, None] * p["u"]], 1), np.concatenate([why, share[:, :, None]], 2), -1])
            if t == self.j + self.k:
                break
            a, Ah, Eh = c @ Wh + mid[:, t + 1:t + 2] * wx + p["b"], A @ Wh, E @ Wh
            Ah[:, t + 1] += rad[:, t + 1:t + 2] * wx
            ra = abs(Ah).sum(1) + abs(Eh).sum(1)
            la, ua = a - ra, a + ra
            for part in parts:
                e, F, H = part[0] @ Wh, part[1] @ Wh, part[2] @ Wh
                rb = abs(F).sum(1) + abs(H).sum(1)
                slope, centre, err = D.change(la, ua, e - rb, e + rb)
                on = (err > 0).any(0)
                cause = abs(F)
                cause[:, :q] += abs(Ah)
                part[0] = (slope * e + centre) @ p["V"]
                part[1] = (F * slope[:, None]) @ p["V"]
                part[2] = np.concatenate([H * slope[:, None], err[:, None] * np.eye(m)[on]], 1) @ p["V"]
                part[3] = np.concatenate([part[3], (cause / (1e-300 + ra + rb)[:, None])[:, :, on]], 2)
            mixed = (la < 0) & (ua > 0)
            slope = np.where(mixed, ua / np.where(mixed, ua - la, 1), la >= 0)
            half, keep = np.where(mixed, -slope * la / 2, 0), mixed.any(0)
            c, A = (slope * a + half) @ p["V"] + p["c"], (Ah * slope[:, None]) @ p["V"]
            E = np.concatenate([Eh * slope[:, None], half[:, None] * np.eye(m)[keep]], 1) @ p["V"]
            cause = np.zeros((B, dims, m)); cause[:, :q] = abs(Ah) / (1e-300 + ra)[:, None]
            why = np.concatenate([why, cause[:, :, keep]], 2)
        centre = abs(sum(sign * (e @ self.read) for e, *_, sign in parts))
        straight = abs(sum(sign * (F @ self.read) for _, F, _, _, sign in parts)).sum(1)
        errors = [abs(H @ self.read) for _, _, H, _, _ in parts]
        wrong = sum(e.sum(1) for e in errors)
        total = centre + straight + wrong
        at, row = total.argmax(1), np.arange(B)
        blame = sum(np.einsum("bdu,bu->bd", part[3], e[row, :, at]) for part, e in zip(parts, errors))
        return total * (1 + D.MARGIN) + D.MARGIN, blame, centre + straight - wrong


def distance(p, prog, j, wide, top, rng, extra, factor=1.5):
    """Bound of |output of the network restarted from the program - program| for 0, ..., j inputs after the restart. The guess only sets the scale."""
    far = float(abs(p["u"] @ p["r"] - 1) * wide + abs(p["d"][0]))
    for lag in range(j):
        read = np.hstack([p["r"][:, None], np.zeros((len(p["u"]), 1))])
        q, sides = Question(p, prog, lag, 1, None, read), np.concatenate([[wide], np.full(lag + 1, top)])
        z = rng.uniform(-1, 1, (4000, lag + 2)) * sides
        z[::2] = np.sign(z[::2]) * sides
        guess = max(q.bound(z[i:i + 250], z[i:i + 250])[0][:, 0].max() for i in range(0, 4000, 250)) * factor + extra
        while True:
            q.read = read / guess
            a = q.solve(wide, top, 60)
            if a["status"] != "counterexample":                       # with a counterexample, "bound" is not an upper bound
                break
            guess *= 1.5
        far += float(a["bound"][0] * guess)
    return far


def certify(p, coef, j, k, top, rng, limit=LIMIT):
    t0, prog, n = time.perf_counter(), S.Program(coef), len(p["u"])
    left = lambda: limit - (time.perf_counter() - t0)
    wide = prog.range(top)
    if wide is None:
        return dict(proved=False, why="the program has no limit")
    none = np.zeros((n, 1))                                           # solve() expects one more column, the output; here it is not used
    sides = np.concatenate([[wide], np.full(j + k, top)])
    points = rng.uniform(-sides, sides, (2000, len(sides)))
    points[::2] = np.sign(points[::2]) * sides

    def seen(q):
        """Largest bound of each coordinate with the inputs of the program at single points and the rest in its whole box."""
        z = np.hstack([points, np.zeros((len(points), q.d))])
        r = np.concatenate([np.zeros(len(sides)), np.ones(q.d)])
        return np.max([q.bound(z[i:i + 250] - r, z[i:i + 250] + r)[0].max(0) for i in range(0, len(z), 250)], 0)[:-1]

    # directions of the rest: the output first, the others from real sequences
    x, s = rng.uniform(-top, top, (2000, 40)), [rng.uniform(-1, 1, 2000)]
    x = np.where(rng.random(x.shape) < rng.choice([0, .3, .9], (2000, 1)), np.sign(x) * top, x)
    go = lambda h, y: np.maximum(np.column_stack([h, y]) @ p["W"] + p["b"], 0) @ p["V"] + p["c"]
    h = [s[0][:, None] * p["u"]]
    for t in range(40):
        h.append(go(h[-1], x[:, t])); s.append(prog.step(s[-1], x[:, t]))
    rest = []
    for t in range(j + 1, 41):
        g = s[t - j][:, None] * p["u"]
        for i in range(j):
            g = go(g, x[:, t - j + i])
        rest.append(h[t] - g)
    rest = np.concatenate(rest)
    M = p["r"][:, None]
    if n > 1:
        other = np.linalg.svd(M)[0][:, 1:]
        M = np.column_stack([M, other @ np.linalg.eigh(np.cov((rest @ other).T))[1]])
    inverse = np.linalg.inv(M)
    size = np.maximum(abs(rest @ M).max(0), 1e-4 * abs(np.concatenate(h) @ M).max(0)) * 1.3
    size[0] = max(size[0], .4 * EPS)                                  # the output has this room: a smaller side would only ask for more precision
    ask = lambda size, steps, with_rest: Question(p, prog, j, steps, size[:, None] * inverse if with_rest else None, np.hstack([M / size, none]))
    out = dict(rest_seen=float(np.linalg.norm(rest, axis=1).max() / np.linalg.norm(np.concatenate(h), axis=1).max()))
    best = None
    for _ in range(40):                                               # grow the box; keep the one that leaves most room
        b = seen(ask(size, k, True))
        if not np.isfinite(b).all():
            break
        if size[0] < .8 * EPS and (best is None or b.max() < best[0]):
            best = b.max(), size
        size = size * np.clip(np.maximum(b, b.max() * .3) * 1.25, 1, 20)
        if size[0] > EPS:
            break
    if best is None:
        return out | dict(proved=False, why="output too far")
    size = best[1]
    out |= dict(at_points=float(best[0]), box_output=float(size[0]))
    if best[0] > .97:
        return out | dict(proved=False, why="the rest does not come back, even at single points")

    order = [size <= np.quantile(size, f) for f in (.25, .5, .75)] * 8 + [np.ones(n, bool)] * 6
    for group in order:                                               # larger sides, while there is room
        new = np.where(group & (np.arange(n) > 0), size * 1.4, size)
        b = seen(ask(new, k, True)).max()
        if b <= max(.7, best[0]):
            size, best = new, (b, new)
    out["at_points"] = float(best[0])

    # the output: how far the first copy is from the program, one restart at a time
    far = distance(p, prog, j, wide, top, rng, (EPS - size[0]) / 20)
    out["output"] = far + float(size[0])
    if out["output"] > EPS:
        return out | dict(proved=False, why="output too far")
    regions = 0
    for steps in [k] + list(range(1, k)):                             # with the rest; and the first times, when there is no rest yet
        a = ask(size, steps, steps == k).solve(wide, top, max(left() * (.7 if steps == k else 1), 1))
        regions += a["regions"]
        if a["status"] != "certified":
            return out | dict(proved=False, why=f"{'induction' if steps == k else 'first times'}: {a['status']}", bound=float(a["bound"].max()), open=a.get("open", 0), regions=regions)
    return out | dict(proved=True, why="", regions=regions)


def run(job):
    row, case, (j, k) = job
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    seed = lambda i: np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), row["seed"], 960 + i])
    coef = S.changed(R.find(p, task, seed(0))[0], case, task)
    out = certify(p, coef, j, k, T.RULE[task][1], seed(1))
    if out["proved"]:
        out["error_1000"] = R.far(p, coef, task, seed(2))
        out["broken"] = out["error_1000"] > out["output"]
    return dict(task=task, arm=row["arm"], seed=row["seed"], case=case, program=coef, j=j, k=k) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} {r['case']:17s} restart {r['j']} steps {r['k']} | proved {str(r['proved']):5s} {r['seconds']:5.0f} s | {r['why']} | rest seen {r.get('rest_seen', 9):.4f} at points {r.get('at_points', 9):.2f} output {r.get('output', 9):.3f} regions {r.get('regions', 0)} open {r.get('open', 0)} bound {r.get('bound', 0):.2f}" + (f" | 1000 steps {r['error_1000']:.4f} broken {r['broken']}" if r["proved"] else ""))
    S.count(rows)
