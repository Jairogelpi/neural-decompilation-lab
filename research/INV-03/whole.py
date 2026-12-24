"""INV-03, development (WHOLE.md): hidden variables found without being told, their program, and a proof that the network follows it for every length.
Usage: modal run research/INV-02/modal_exploratory.py --what whole_train, then whole_dev"""
import itertools
import json
import time
from pathlib import Path

import numpy as np

import forget_look as K
import hidden as H
import verifier as V

EPS, LIMIT, MARGIN, BATCH, GRID = .15, 1500., 1e-9, 512, 80
TRAIN = [("variance", 20), ("variance", 21)]
CONFIGS = [(degree, k) for degree in (2, 3) for k in (1, 2, 3)]
WRONG = ("wrong coefficient", "missing term")


def train(job):
    H.ARM = (2, 64)
    return H.train(job)


def jobs():
    rows = json.loads((Path(__file__).parent / "results" / "whole_train.json").read_text(encoding="utf8"))
    return [(r, "right", c) for r in rows for c in CONFIGS] + [(r, w, (2, k)) for r in rows for w in WRONG for k in (1, 2)]


def monomials(d, degree):
    return [t for n in range(degree + 1) for t in itertools.combinations_with_replacement(range(d), n)]


def table_of(z, terms):
    return np.column_stack([np.prod(z[:, list(t)], 1) if t else np.ones(len(z)) for t in terms])


def polynomial(terms, coef, inputs):
    """An expression for the verifier; `inputs` are the expressions of the variables."""
    out = None
    for t, c in zip(terms, coef):
        if c == 0:
            continue
        e = float(c)
        for i in t:
            e = ("*", e, inputs[i])
        out = e if out is None else ("+", out, e)
    return 0. if out is None else out


def area(law, grid=GRID, margin=.15):
    """Cells of the plane of z that the program can reach from 0: closed under one step for every input. None if they leave the grid."""
    d, rng = law.shape[1] - 1, np.random.default_rng(0)
    z, x = [np.zeros((2000, d))], H.inputs(2000, 60, rng)
    for t in range(60):
        z.append(H.features(z[-1], x[:, t]) @ law[:, :-1])
    z = np.concatenate(z)
    if not np.isfinite(z).all() or abs(z).max() > 1e3:
        return None
    low, high = z.min(0), z.max(0)
    low, high = low - margin * (high - low) - 1e-3, high + margin * (high - low) + 1e-3
    step, many = (high - low) / grid, 32
    rules = [polynomial(H.powers(d), law[:, i], [("x", j) for j in range(d + 1)]) for i in range(d)]
    on = np.zeros((grid,) * d, bool)
    new = np.floor((np.zeros((1, d)) - low) / step).astype(int)
    on[tuple(new.T)] = True
    xs = (np.arange(many) + .5) / many * 2 - 1
    while len(new):
        mid = np.column_stack([np.repeat(low + (new + .5) * step, many, 0), np.tile(xs, len(new))])
        rad = np.tile(np.append(step / 2, 1 / many) * (1 + 1e-9), (len(mid), 1))
        ends = []
        for e in rules:
            c, A, err, _ = V.affine(e, mid, rad)
            r = (abs(A) * rad).sum(1) + err + 1e-9
            ends.append((c - r, c + r))
        a = np.floor((np.array([q[0] for q in ends]).T - low) / step).astype(int)
        b = np.floor((np.array([q[1] for q in ends]).T - low) / step).astype(int)
        if (a < 0).any() or (b >= grid).any():
            return None
        next_ = np.zeros_like(on)
        for p, q in np.unique(np.hstack([a, b]), axis=0).reshape(-1, 2, d):
            next_[tuple(slice(i, j + 1) for i, j in zip(p, q))] = True
        new = np.argwhere(next_ & ~on)
        on |= next_
    cells = np.argwhere(on)
    return low + cells * step, low + (cells + 1) * step


class Question:
    """Inputs: z, k numbers, and the rest in units of its box. Answer: the new rest in units of the box, and the output minus the program in units of EPS."""

    def __init__(self, p, law, terms, E, k, M, size):
        d, n = law.shape[1] - 1, len(p["u"])
        self.p, self.k, self.d, self.q, self.read = p, k, d, d + k, M / size
        self.move = size[:, None] * np.linalg.inv(M)
        z = [("x", i) for i in range(d)]
        self.first = [polynomial(terms, E[:, i], z) for i in range(n)]
        for t in range(k):
            known = [*z, ("x", d + t)]
            z, y = [polynomial(H.powers(d), law[:, i], known) for i in range(d)], polynomial(H.powers(d), law[:, d], known)
        self.last = [polynomial(terms, self.read.T[j] @ E.T, z) for j in range(n)] + [("*", 1 / EPS, y)]

    def bound(self, lo, hi):
        """For each region: a bound of each coordinate, what each input has to do with the error, and the value at the centre from below."""
        p, q, n, m = self.p, self.q, len(self.p["u"]), len(self.p["b"])
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        B, dims = lo.shape
        side = rad[:, :q]
        c, A, E, why = mid[:, q:] @ self.move, np.zeros((B, dims, n)), np.zeros((B, n, n)), np.zeros((B, dims, n))
        A[:, q:] = rad[:, q:, None] * self.move
        for i, e in enumerate(self.first):
            v, slope, err, who = V.affine(e, mid[:, :q], side)
            c[:, i] += v
            A[:, :q, i] += slope * side
            E[:, i, i] = err
            why[:, :q, i] = who / (1e-300 + who.sum(1, keepdims=True))
        for t in range(self.k):
            x = self.d + t
            a, Ah, Eh = c @ p["W"][:n] + mid[:, x:x + 1] * p["W"][n] + p["b"], A @ p["W"][:n], E @ p["W"][:n]
            Ah[:, x] += rad[:, x:x + 1] * p["W"][n]
            ra = abs(Ah).sum(1) + abs(Eh).sum(1) + 1e-12
            l, u = a - ra, a + ra
            mixed = (l < 0) & (u > 0)
            slope = np.where(mixed, u / np.where(mixed, u - l, 1), l >= 0)
            half, keep = np.where(mixed, -slope * l / 2, 0), mixed.any(0)
            c, A = (slope * a + half) @ p["V"] + p["c"], (Ah * slope[:, None]) @ p["V"]
            E = np.concatenate([Eh * slope[:, None], half[:, None] * np.eye(m)[keep]], 1) @ p["V"]
            why = np.concatenate([why, (abs(Ah) / ra[:, None])[:, :, keep]], 2)
        read = np.column_stack([self.read, p["r"] / EPS])
        centre, straight, errors = c @ read, A @ read, abs(E @ read)
        centre[:, -1] += p["d"][0] / EPS
        extra, blame = np.zeros((B, n + 1)), []
        for j, e in enumerate(self.last):
            v, slope, err, who = V.affine(e, mid[:, :q], side)
            centre[:, j] -= v
            straight[:, :q, j] -= slope * side
            extra[:, j] = err
            blame.append(who)
        straight = abs(straight).sum(1)
        wrong = errors.sum(1) + extra
        total = abs(centre) + straight + wrong
        at, row = total.argmax(1), np.arange(B)
        out = np.einsum("bdu,bu->bd", why, errors[row, :, at])
        out[:, :q] += np.array(blame)[at, row]
        return total * (1 + MARGIN) + MARGIN, out, abs(centre) - wrong

    def solve(self, lo, hi, seconds):
        t0, regions, done, whole = time.perf_counter(), 0, 0., (hi - lo + 1e-12).prod(1).sum()
        root = np.maximum(hi.max(0) - lo.min(0), 1e-300)             # a fixed input has no width
        while len(lo):
            a, b = lo[-BATCH:], hi[-BATCH:]
            lo, hi = lo[:-BATCH], hi[:-BATCH]
            total, blame, sure = self.bound(a, b)
            regions += len(a)
            if (sure > 1 + 1e-6).any():
                i = sure.max(1).argmax()
                return dict(status="counterexample", bound=float(sure.max()), which=int(sure[i].argmax()), at=((a + b) / 2)[i].tolist(), regions=regions)
            bad = total.max(1) > 1
            done += float((b - a + 1e-12)[~bad].prod(1).sum() / whole)
            if time.perf_counter() - t0 > seconds:
                return dict(status="undetermined", bound=float(total.max()), regions=regions, open=int(bad.sum()) + len(lo), done=done)
            a, b, blame = a[bad], b[bad], blame[bad]
            score = blame / (1e-300 + blame.sum(1, keepdims=True)) + .2 * (b - a) / root
            i, row = score.argmax(1), np.arange(len(a))
            half = (a + b)[row, i] / 2
            a, b = np.concatenate([a, a]), np.concatenate([b, b])
            b[row, i], a[row + len(row), i] = half, half
            lo, hi = np.concatenate([lo, a]), np.concatenate([hi, b])
        return dict(status="certified", bound=1., regions=regions)


def follow(p, law, x):
    """States of the network and of the program along sequences, from the start."""
    net, d = H.system(p), law.shape[1] - 1
    h, z = [H.begin(net, len(x))], [np.zeros((len(x), d))]
    for t in range(x.shape[1]):
        h.append(net[1](h[-1], x[:, t])); z.append(H.features(z[-1], x[:, t]) @ law[:, :-1])
    return np.array(h), np.array(z)


def certify(p, law, degree, k, rng, limit=LIMIT, test=True):
    t0, d, n = time.perf_counter(), law.shape[1] - 1, len(p["u"])
    cells = area(law)
    if cells is None:
        return dict(proved=False, why="the program is not known to stay in a region")
    terms = monomials(d, degree)
    x = H.inputs(2000, 40, rng)
    h, z = follow(p, law, x)
    h_, z_ = h.reshape(-1, n), z.reshape(-1, d)
    E = np.linalg.lstsq(table_of(z_, terms), h_, rcond=None)[0]
    rest = h_ - table_of(z_, terms) @ E
    on = np.array([np.column_stack([h[t], x[:, t]]) @ p["W"] + p["b"] > 0 for t in range(40)])
    J = K.matrices(p, on.reshape(-1, len(p["b"]))).reshape(40, 2000, n, n)
    P = J[:40 - k + 1]
    for i in range(1, k):
        P = P @ J[i:40 - k + 1 + i]
    P = P.reshape(-1, n, n)
    growth, M = K.coordinates(P[rng.permutation(len(P))[:3000]], rng, 30.)
    norm = np.linalg.norm(M, axis=0)
    M = M / norm
    unit = abs(rest @ M).max(0)
    unit = np.maximum(unit, .05 * unit.max()) + 1e-6
    out = dict(cells=len(cells[0]), rest=float(np.linalg.norm(rest, axis=1).max()), size_of_memory=float(np.linalg.norm(h_ - h_.mean(0), axis=1).max()), growth=float(growth))
    # the size of the box that leaves most room, with real values: single points, with the rest at the corners of the box or inside
    pick = rng.integers(0, len(z_), 3000)
    side = rng.uniform(-1, 1, (3000, n))
    side[:2400] = np.sign(side[:2400])
    points = np.column_stack([z_[pick], H.inputs(3000, k, rng), side])
    best = None
    even = (unit * norm).max() / norm                                 # the proportions with which the rest shrinks (`growth`)
    for size, tries in [(unit * 1.1, 30)] + [(even * s, 8) for s in np.geomspace(.5, 6, 14)]:
        for _ in range(tries):
            b = Question(p, law, terms, E, k, M, size).bound(points, points)[0].max(0)
            if best is None or b.max() < best[0]:
                best = float(b.max()), size
            size = size * np.clip(b[:-1] / b[:-1].max(), .7, 1) * 1.15
    out |= dict(at_points=best[0], box=best[1].tolist())
    if not limit:                                                     # only to look for the cause
        there = Question(p, law, terms, E, k, M, best[1])
        centre, width = points.copy(), np.concatenate([np.zeros(d + k), np.ones(n)])
        centre[:, d + k:] = 0
        middle, all_, loose = there.bound(centre, centre)[0], there.bound(points, points)[0], there.bound(centre - width, centre + width)[0]
        worst = all_.max(1).argmax()
        return out | dict(whole_box=float(loose.max()), parts=[[float(middle[:, j].max()), float((all_ - middle)[:, j].max()), float(all_[:, j].max())] for j in range(n + 1)], typical=float(np.quantile(all_.max(1), .99)), at=points[worst].tolist())
    if test and best[0] > .97:
        return out | dict(proved=False, why="it does not come back, at single points")
    q = Question(p, law, terms, E, k, M, best[1])
    begin = ((p["u"] - table_of(np.zeros((1, d)), terms) @ E)[0] @ M) / best[1]
    if abs(begin).max() > 1:
        return out | dict(proved=False, why="the start is outside the box")
    regions = 0
    for t in range(1, k + 1):                                         # the first times, from the real start
        low = np.concatenate([np.zeros(d), np.full(t, -1.), begin])[None]
        high = np.concatenate([np.zeros(d), np.full(t, 1.), begin])[None]
        a = Question(p, law, terms, E, t, M, best[1]).solve(low, high, 120)
        regions += a["regions"]
        if a["status"] != "certified":
            return out | dict(proved=False, why=f"start, step {t}: {a['status']}", bound=a["bound"], regions=regions)
    N = len(cells[0])
    side = np.ones((N, k + n))
    a = q.solve(np.hstack([cells[0], -side]), np.hstack([cells[1], side]), limit - (time.perf_counter() - t0))
    out |= dict(regions=regions + a["regions"], bound=a["bound"], open=a.get("open", 0), done=a.get("done"), at=a.get("at"), which=a.get("which"))
    return out | dict(proved=a["status"] == "certified", why="" if a["status"] == "certified" else "induction: " + a["status"], E=E.tolist(), M=M.tolist())


def why(job):
    """After the failure: at single points, how much is the network leaving the program (middle of the box) and how much is the size of the box."""
    row, degree, k = job
    rng, p = np.random.default_rng([row["seed"], 995]), {a: np.array(b) for a, b in row["net"].items()}
    law = np.array(H.discover(H.system(p), rng)[0]["tried"][-1]["law"])
    x, net = rng.uniform(-1, 1, (1000, 1000)), H.system(p)
    out = dict(seed=row["seed"], degree=degree, k=k) | certify(p, law, degree, k, rng, 0)
    out["ordinary"] = float(abs(H.run_alone(law, x)[1] - H.play(net, H.begin(net, 1000), x)[1]).max())
    print(f"network {out['seed']} degree {degree} steps {k} | rest {out['rest']:.3f} growth {out['growth']:.2f} | at points {out['at_points']:.2f}, 99 of 100 below {out['typical']:.2f} | middle, difference, both: " + "; ".join(" ".join(f"{v:.2f}" for v in a) for a in out["parts"]) + f" | whole box at once {out['whole_box']:.2f} | worst at {np.round(out['at'], 2)} | ordinary inputs {out['ordinary']:.3f}", flush=True)
    return out


def direct(job):
    """The wrong programs, straight to the verifier: no filter with samples."""
    row, case, k = job
    t0, rng, p = time.perf_counter(), np.random.default_rng([row["seed"], 995]), {a: np.array(b) for a, b in row["net"].items()}
    law = changed(np.array(H.discover(H.system(p), rng)[0]["tried"][-1]["law"]), case)
    out = dict(seed=row["seed"], good=row["good"], case=case, degree=2, k=k, found=law.shape[1] - 1, law=law.tolist(), words=H.words(law)) | certify(p, law, 2, k, rng, 600, False)
    out["seconds"] = time.perf_counter() - t0
    table([out], False)
    return out


def audit(job):
    """Attack on a finished proof with separate code: no bounds, only the network and the program. Largest values found; each must be at most 1."""
    row, r = job
    rng, p = np.random.default_rng([row["seed"], 994]), {a: np.array(b) for a, b in row["net"].items()}
    net, law, E, M, size, k = H.system(p), *(np.array(r[a]) for a in ("law", "E", "M", "box")), r["k"]
    d, n, (low, high), back = law.shape[1] - 1, len(p["u"]), area(law), np.linalg.inv(M)
    terms = monomials(d, r["degree"])

    def inside(z):
        return np.concatenate([((q[:, None] >= low) & (q[:, None] <= high)).all(2).any(1) for q in np.array_split(z, max(1, len(z) // 500))])

    def value(v):
        z = v[:, :d]
        h = table_of(z, terms) @ E + (v[:, d + k:] * size) @ back
        for t in range(k):
            new = H.features(z, v[:, d + t]) @ law
            z, h = new[:, :d], net[1](h, v[:, d + t])
        return np.column_stack([abs((h - table_of(z, terms) @ E) @ M) / size, abs(net[2](h) - new[:, d]) / EPS]), z

    most, left = np.zeros(n + 1), 0
    for part in range(20):
        c = rng.integers(0, len(low), 100000)
        a, b = np.column_stack([low[c], -np.ones((len(c), k + n))]), np.column_stack([high[c], np.ones((len(c), k + n))])
        v = a + (b - a) * rng.random(a.shape)
        ends = rng.random(a.shape) < .4
        v[ends] = np.where(rng.random(a.shape) < .5, a, b)[ends]
        y, z = value(v)
        left += int((~inside(z[:5000])).sum())
        for j in range(n + 1):                                        # climb from the best 200 of each condition
            i = np.argsort(-y[:, j])[:200]
            best, top, A, B = v[i], y[i, j], a[i], b[i]
            for s in range(60):
                new = np.clip(best + (B - A) * rng.normal(size=best.shape) * .3 * .93 ** s * (rng.random(best.shape) < .5), A, B)
                got = value(new)[0][:, j]
                up = got > top
                best[up], top[up] = new[up], got[up]
            most[j] = max(most[j], top.max())
    # real runs from the start, long, half of them with the input that at each step separates most
    N, h, z, far, rest, out_of = 1000, H.begin(net, 1000), np.zeros((1000, d)), 0., 0., 0
    for t in range(1, 5001):
        x = H.inputs(N, 1, rng)[:, 0]
        choices = np.linspace(-1, 1, 9)
        gaps = np.array([abs(net[2](net[1](h[:500], np.full(500, c))) - H.features(z[:500], np.full(500, c)) @ law[:, d]) for c in choices])
        x[:500] = choices[gaps.argmax(0)]
        new = H.features(z, x) @ law
        z, h = new[:, :d], net[1](h, x)
        far = max(far, float(abs(net[2](h) - new[:, d]).max()))
        if t % k == 0:
            rest = max(rest, float((abs((h - table_of(z, terms) @ E) @ M) / size).max()))
        if t % 100 == 0:
            out_of += int((~inside(z)).sum())
    out = dict(seed=row["seed"], degree=r["degree"], k=k, conditions=most.tolist(), left_the_cells=left + out_of, runs_error=far, runs_rest=rest)
    print(f"audit network {out['seed']} degree {out['degree']} steps {k} | largest conditions found {np.round(most, 3)} (must be at most 1) | outside the cells {out['left_the_cells']} | 1,000 runs of 5,000 steps: error {far:.3f} (at most {EPS}), rest {rest:.3f} (at most 1)", flush=True)
    return out


def changed(law, case):
    law, d = law.copy(), law.shape[1] - 1
    terms = H.powers(d)
    if case == "wrong coefficient":                                   # the first variable remembers less
        law[terms.index((0,)), 0] *= .6
    elif case == "missing term":                                      # the largest term of the output with a variable
        i = max((i for i, t in enumerate(terms) if any(j < d for j in t)), key=lambda i: abs(law[i, d]))
        law[i, d] = 0
    return law


def run(job):
    row, case, (degree, k) = job
    t0 = time.perf_counter()
    rng = np.random.default_rng([row["seed"], 995])
    p = {a: np.array(b) for a, b in row["net"].items()}
    got, _ = H.discover(H.system(p), rng)
    out = dict(seed=row["seed"], error=row["error"], good=row["good"], case=case, degree=degree, k=k, found=got["found"])
    if got["found"] is None:
        out |= dict(proved=False, why="no program found", tried=got["tried"])
    else:
        law = changed(np.array(got["tried"][-1]["law"]), case)
        out |= dict(law=law.tolist(), words=H.words(law)) | certify(p, law, degree, k, rng)
        x = H.inputs(1000, 1000, rng)
        far = float(abs(H.run_alone(law, x)[1] - H.play(H.system(p), H.begin(H.system(p), 1000), x)[1]).max())
        out |= dict(error_1000=far, broken=bool(out["proved"] and far > EPS))
    out["seconds"] = time.perf_counter() - t0
    table([out], False)
    return out


def table(rows, total=True):
    for r in rows:
        print(f"network {r['seed']} good {r['good']} {r['case']:17s} degree {r['degree']} steps {r['k']} | variables {r['found']} proved {r['proved']} {r['seconds']:.0f} s | {r['why']} | cells {r.get('cells', 0)} rest {r.get('rest', 9):.3f} of {r.get('size_of_memory', 9):.2f} growth {r.get('growth', 9):.2f} at points {r.get('at_points', 9):.2f} regions {r.get('regions', 0)} open {r.get('open', 0)} done {r.get('done')} bound {r.get('bound', 9):.2f} | 1000 steps {r.get('error_1000', 9):.3f} broken {r.get('broken')} | {r.get('words')}", flush=True)
    if total:
        for case in ("right", *WRONG):
            print(f"{case}: networks proved {len({r['seed'] for r in rows if r['case'] == case and r['proved']})} of {len({r['seed'] for r in rows})}")
