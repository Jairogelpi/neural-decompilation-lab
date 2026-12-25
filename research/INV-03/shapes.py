"""Other shapes for what the memory can differ from E(z): an ellipse, one polygon for all the states, or one polygon for each zone of states (SHARP.md, section 14).

A shape is a polygon of 2m sides for each zone of z: low <= (h - E(z)) Q u_j <= high, for m directions u_j. An ellipse is one zone, with Q its axes and the regular polygon around it.
`grow` makes it larger from states of real runs until nothing leaves it: only a proposal. `verify` decides, with bounds. What `verify` finds wrong goes back to `grow`."""
import json
import multiprocessing
import time

import numpy as np

import box_why as B

S, U, V, H, X = B.S, B.U, B.V, B.H, B.X
M, EDGE = 8, .1                                                               # directions; how near an edge, in cells, a state counts for the neighbour too
TURN = np.arange(M) * np.pi / M
UNIT = np.array([np.cos(TURN), np.sin(TURN)])                                 # the directions 0 and M/2 are the axes
SLACK = ((.2, .1), (.08, .1), (.03, .1), (.012, .05), (.004, .02), (.001, .01))
WAYS = {"ellipse, 2 steps": ("ellipse", 2), "ellipse, 3 steps": ("ellipse", 3), "one polygon, 2 steps": (0, 2), "one polygon, 3 steps": (0, 3),
        "zones of 10, 1 step": (10, 1), "zones of 10, 2 steps": (10, 2), "zones of 4, 1 step": (4, 1), "zones of 4, 2 steps": (4, 2)}    # side of the zone, in cells


class Case:
    """A network, a program, its region and E."""

    def __init__(self, p, law, rng, E=None, grid=1):
        self.p, self.net = p, H.system(p)
        self.law, self.cells = S.for_proof(law, rng)
        self.cells = B.region(self.law, grid) if grid > 1 else self.cells
        self.terms = U.monomials(2, 2)
        x = np.concatenate([H.inputs(4000, 60, rng), X.starts(4000, 60, rng)])
        h, z = U.follow(p, self.law, x)
        self.h, self.z = h[1:].reshape(-1, 2), z[1:].reshape(-1, 2)           # the start is checked apart
        self.E = np.linalg.lstsq(U.table_of(self.z, self.terms), self.h, rcond=None)[0] if E is None else np.array(E)
        self.low, self.wide = self.cells[0].min(0), (self.cells[1] - self.cells[0])[0]
        self.place = np.round((self.cells[0] - self.low) / self.wide).astype(int)

    def go(self, z, x, h):
        for t in range(x.shape[1]):
            new = H.features(z, x[:, t]) @ self.law
            z, h = new[:, :2], self.net[1](h, x[:, t])
        return z, h, self.net[2](h) - new[:, 2]


class Shape:
    def __init__(self, case, side, k, Q=None):
        self.case, self.k, self.Q = case, k, np.eye(2) if Q is None else Q
        self.slack, self.more = 0., .01                                       # how much is left over when it grows: with nothing, the verifier needs tiny regions
        self.side = side or int(case.place.max()) + 1
        self.many = int(case.place.max()) // self.side + 1
        self.on = np.zeros((self.many, self.many), bool)
        self.on[tuple((case.place // self.side).T)] = True
        self.home = self.number(case.place // self.side)
        self.lo, self.hi = np.full((self.many ** 2, M), np.inf), np.full((self.many ** 2, M), -np.inf)
        self.mid = np.full((self.many ** 2, 2), np.nan)

    def number(self, a):
        return a[:, 0] * self.many + a[:, 1]

    def rest(self, z, h):
        return (h - U.table_of(z, self.case.terms) @ self.case.E) @ self.Q

    def zones(self, z):
        return np.floor((z - self.case.low) / self.case.wide / self.side).astype(int)

    def add(self, z, e):
        """Grow to hold these states. How many were out."""
        out = 0
        for move in ((0, 0), (EDGE, EDGE), (EDGE, -EDGE), (-EDGE, EDGE), (-EDGE, -EDGE)):
            a = self.zones(z + np.array(move) * self.case.wide)
            ok = ((a >= 0) & (a < self.many)).all(1)
            ok[ok] = self.on[tuple(a[ok].T)]
            i, r = self.number(a[ok]), e[ok]
            new = np.isnan(self.mid[i, 0])
            if new.any():
                q, first = np.unique(i[new], return_index=True)
                self.mid[q] = r[new][first]
            v, c = r @ UNIT, self.mid[i] @ UNIT
            bad = ((v > self.hi[i]) | (v < self.lo[i])).any(1)
            out += int(bad.sum()) if move == (0, 0) else 0
            i, v, c = i[bad], v[bad], c[bad]
            v = c + (v - c) * (1 + self.more)
            np.maximum.at(self.hi, i, v + self.slack)
            np.minimum.at(self.lo, i, v - self.slack)
        return out

    def fill(self):
        """Zones where no state was seen take the polygon of the nearest one."""
        have, want = np.nonzero(~np.isnan(self.mid[:, 0]))[0], [i for i in np.flatnonzero(self.on) if np.isnan(self.mid[i, 0])]
        at = lambda i: np.column_stack(np.divmod(i, self.many))
        for i in want:
            j = have[abs(at(np.array([i])) - at(have)).sum(1).argmin()]
            self.lo[i], self.hi[i], self.mid[i] = self.lo[j], self.hi[j], self.mid[j]

    def draw(self, n, rng):
        """States of the shape and inputs: many at the edges."""
        c = rng.integers(0, len(self.home), n)
        i = self.home[c]
        z = self.case.cells[0][c] + self.case.wide * np.where(rng.random((n, 2)) < .3, rng.integers(0, 2, (n, 2)), rng.random((n, 2)))
        turn = rng.uniform(0, 2 * np.pi, n)
        ray = np.column_stack([np.cos(turn), np.sin(turn)])
        a, b = ray @ UNIT, self.mid[i] @ UNIT
        with np.errstate(all="ignore"):
            far = np.where(a > 0, (self.hi[i] - b) / a, np.where(a < 0, (self.lo[i] - b) / a, np.inf)).min(1)
        e = self.mid[i] + ray * (np.maximum(far, 0) * np.where(rng.random(n) < .7, 1, np.sqrt(rng.random(n))))[:, None]
        x = rng.uniform(-1, 1, (n, self.k))
        return z, np.where(rng.random(x.shape) < .4, np.sign(x), x), e

    def after(self, z, x, e):
        z2, h2, out = self.case.go(z, x, U.table_of(z, self.case.terms) @ self.case.E + e @ np.linalg.inv(self.Q))
        return z2, self.rest(z2, h2), abs(out) / U.EPS

    def grow(self, rng, rounds=300, most_=1.):
        """Until nothing leaves it in five rounds of few states and five of many, or an output is out of the limit: then no shape of this kind holds these states."""
        calm, most, n = 0, 0., 40000
        for t in range(rounds):
            states = self.draw(n, rng)
            z2, e2, out = self.after(*states)
            most = max(most, float(out.max()))
            self.last = states, out
            if most > most_:
                return dict(closed=False, why="output", rounds=t + 1, output=most)
            calm = 0 if self.add(z2, e2) else calm + 1
            if calm == 5 and n == 40000:
                calm, n = 0, 200000
            if calm == 5:
                return dict(closed=True, why="closed", rounds=t + 1, output=most)
        return dict(closed=False, why="still growing", rounds=rounds, output=most)

    def save(self):
        return dict(slack=self.slack, more=self.more, Q=self.Q.tolist(), side=self.side, k=self.k, lo=np.where(np.isfinite(self.lo), self.lo, 0).tolist(), hi=np.where(np.isfinite(self.hi), self.hi, 0).tolist(), mid=np.nan_to_num(self.mid).tolist())


class Ellipse(S.Box):
    """The search of the box of sharp.py, with the unit circle in place of the square."""

    def shape(self, a):
        s, c = np.sin(a[0]), np.cos(a[0])
        return np.array([[c, -s], [s, c]]), np.exp(a[1:])

    def values(self, a, v, side):
        side = side / np.maximum(1, np.linalg.norm(side, axis=1, keepdims=True))
        y = S.Box.values(self, a, v, side)
        return np.column_stack([np.hypot(y[:, 0], y[:, 1]), y[:, 2], y[:, 2]])

    def worst(self, a, v, side):
        if abs(a[1:]).max() > 12:
            return 1e6
        turn, size = self.shape(a)
        return max(float(self.values(a, v, side).max()), float(np.linalg.norm(self.early @ turn / size, axis=1).max()) * 1.02)


def ellipse(case, k, rng, limit=300.):
    """Its axes, or None. As `certify` of sharp.py: choose, look for what breaks it, and choose again."""
    from scipy.optimize import minimize
    t0, rest = time.perf_counter(), case.h - U.table_of(case.z, case.terms) @ case.E
    first = len(rest) // 60 * k                                               # the states after inputs 1 to k
    box, some = Ellipse(case.p, case.law, case.terms, case.E, k, rest[:first]), rng.integers(0, len(case.z), 1000)
    v = np.repeat(np.column_stack([case.z[some], H.inputs(1000, k, rng)]), 6, 0)
    turn = np.tile(np.arange(6) * np.pi / 3, 1000)
    side = np.column_stack([np.cos(turn), np.sin(turn)])
    options = []
    for a in np.linspace(0, np.pi, 6, endpoint=False):
        unit = np.log(abs(rest @ box.shape(np.array([a, 0, 0]))[0]).max(0) + 1e-5)
        options += [np.array([a, *(unit + s)]) for s in (.3, 1., 1.8)]
    options, best = sorted(options, key=lambda a: box.worst(a, v, side))[:4], (np.inf, None)
    for t in range(15):
        a = min((minimize(box.worst, a, (v, side), method="Nelder-Mead", options=dict(maxiter=120, xatol=1e-4, fatol=1e-4, initial_simplex=np.vstack([a, a + .25 * np.eye(3)]))) for a in options), key=lambda r: r.fun).x
        found, top = box.attack(a, case.cells, rng)
        best = min(best, (top, a), key=lambda b: b[0])
        if top < .9 or time.perf_counter() - t0 > limit:
            break
        v, side, options = np.concatenate([v, found[:, :2 + k]]), np.concatenate([side, found[:, 2 + k:]]), [a, best[1]]
    turn, size = box.shape(best[1])
    return best[0], turn / size


class Check:
    """Bounds after k steps, for regions of z, inputs and rest (in the axes of Q)."""

    def __init__(self, shape, k=None):
        c = self.c = shape.case
        self.shape, self.p, self.k = shape, c.p, k or shape.k
        self.q, self.move, self.read = 2 + self.k, np.linalg.inv(shape.Q), shape.Q @ UNIT
        z = [("x", 0), ("x", 1)]
        self.first = [U.polynomial(c.terms, c.E[:, i], z) for i in range(2)]
        for t in range(self.k):
            known = [*z, ("x", 2 + t)]
            z, y = [U.polynomial(H.powers(2), c.law[:, i], known) for i in range(2)], U.polynomial(H.powers(2), c.law[:, 2], known)
        self.z = z
        self.last = [U.polynomial(c.terms, c.E @ self.read[:, j], z) for j in range(M)] + [("*", 1 / U.EPS, y)]

    def bound(self, lo, hi):
        """Centre and radius of each condition and of the next z, and what each input has to do with them. As `Question.bound` of whole.py."""
        p, q, n, m = self.p, self.q, 2, len(self.p["b"])
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        many, dims = lo.shape
        side = rad[:, :q]
        c, A, E, why = mid[:, q:] @ self.move, np.zeros((many, dims, n)), np.zeros((many, n, n)), np.zeros((many, dims, n))
        A[:, q:] = rad[:, q:, None] * self.move
        for i, e in enumerate(self.first):
            v, slope, err, who = U.V.affine(e, mid[:, :q], side)
            c[:, i] += v
            A[:, :q, i] += slope * side
            E[:, i, i] = err
            why[:, :q, i] = who / (1e-300 + who.sum(1, keepdims=True))
        for t in range(self.k):
            x = 2 + t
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
        read = np.column_stack([self.read, p["r"] / U.EPS])
        centre, straight, errors = c @ read, A @ read, abs(E @ read)
        centre[:, -1] += p["d"][0] / U.EPS
        extra, blame = np.zeros((many, M + 1)), np.zeros((many, dims, M + 1))
        for j, e in enumerate(self.last):
            v, slope, err, who = U.V.affine(e, mid[:, :q], side)
            centre[:, j] -= v
            straight[:, :q, j] -= slope * side
            extra[:, j], blame[:, :q, j] = err, who
        blame += np.einsum("bdu,buj->bdj", why, errors) + .5 * abs(straight)
        radius = (abs(straight).sum(1) + errors.sum(1) + extra) * (1 + 1e-9) + 1e-9
        nz, rz, bz = np.zeros((many, 2)), np.zeros((many, 2)), np.zeros((many, dims, 2))
        for i, e in enumerate(self.z):
            v, slope, err, who = U.V.affine(e, mid[:, :q], side)
            nz[:, i], rz[:, i] = v, ((abs(slope) * side).sum(1) + err) * (1 + 1e-9) + 1e-9
            bz[:, :q, i] = abs(slope) * side + who
        return centre, radius, blame, nz, rz, bz

    def look(self, lo, hi, home):
        """Which regions are not proved, what to cut in them, and a state that really leaves, if the centre of one does. home: the zone, or -1 for the real start."""
        s, q = self.shape, self.q
        centre, radius, blame, nz, rz, bz = self.bound(lo, hi)
        a, b = s.zones(nz - rz), s.zones(nz + rz)
        span = (b - a).max(1)
        low, high, any_ = np.full((len(lo), M), -np.inf), np.full((len(lo), M), np.inf), np.zeros(len(lo), bool)
        for i in range(3):
            for j in range(3):
                g = a + (i, j)
                ok = ((g <= b) & (g >= 0) & (g < s.many)).all(1)
                ok[ok] = s.on[tuple(g[ok].T)]
                n = s.number(g[ok])
                low[ok], high[ok], any_[ok] = np.maximum(low[ok], s.lo[n]), np.minimum(high[ok], s.hi[n]), True
        low, high = np.column_stack([low, -np.ones(len(lo))]), np.column_stack([high, np.ones(len(lo))])
        size = np.maximum(np.where(np.isfinite(high - low), high - low, 1), 1e-9)
        over = np.maximum(centre + radius - high, low - centre + radius) / size
        bad = (over > 0).any(1) | (span > 2) | ~any_
        at, row = over.argmax(1), np.arange(len(lo))
        score = blame[row, :, at] / (1e-300 + blame[row, :, at].sum(1, keepdims=True))
        far = bz.sum(2)
        score += np.where(span > 0, np.where(span > 2, 5., .5), 0.)[:, None] * far / (1e-300 + far.sum(1, keepdims=True))
        i = np.flatnonzero(bad)
        if len(i):                                                            # calculated without bounds
            mid = ((lo + hi) / 2)[i]
            v, g = mid[:, q:] @ UNIT, home[i]
            inside = (g < 0) | ((v <= s.hi[g]) & (v >= s.lo[g])).all(1)
            z2, h2, out = s.case.go(mid[:, :2], mid[:, 2:q], np.where(g[:, None] < 0, self.p["u"], U.table_of(mid[:, :2], self.c.terms) @ self.c.E + mid[:, q:] @ self.move))
            e2, to = s.rest(z2, h2), s.zones(z2)
            ok = ((to >= 0) & (to < s.many)).all(1)
            ok[ok] = s.on[tuple(to[ok].T)]
            leaves = np.zeros(len(i), bool)
            w, n = e2[ok] @ UNIT, s.number(to[ok])
            leaves[ok] = ((w > s.hi[n] + 1e-7) | (w < s.lo[n] - 1e-7)).any(1)
            wrong = abs(out) > U.EPS * (1 + 1e-6)
            if (inside & (leaves | wrong)).any():
                k = inside & (leaves | wrong)
                return bad, score, dict(z=z2[k][:50].tolist(), e=e2[k][:50].tolist(), output=bool((inside & wrong).any()), start=bool((g[k] < 0).any()))
        return bad, score, None

    def solve(self, lo, hi, home, seconds):
        t0, regions = time.perf_counter(), 0
        root = np.maximum(hi.max(0) - lo.min(0), 1e-300)
        while len(lo):
            a, b, g = lo[-512:], hi[-512:], home[-512:]
            lo, hi, home = lo[:-512], hi[:-512], home[:-512]
            if g[0] >= 0:                                                     # the parts out of the polygon of their zone do not matter
                c, r = (a + b)[:, self.q:] / 2 @ UNIT, (b - a)[:, self.q:] / 2 @ abs(UNIT)
                keep = ((c - r <= self.shape.hi[g] + 1e-9) & (c + r >= self.shape.lo[g] - 1e-9)).all(1)
                a, b, g = a[keep], b[keep], g[keep]
                if not len(a):
                    continue
            bad, score, wrong = self.look(a, b, g)
            regions += len(a)
            if wrong:
                return dict(status="counterexample", at=wrong, regions=regions)
            if time.perf_counter() - t0 > seconds:
                return dict(status="undetermined", regions=regions)
            a, b, g = a[bad], b[bad], g[bad]
            i, row = (score[bad] + .2 * (b - a) / root).argmax(1), np.arange(len(a))
            half = (a + b)[row, i] / 2
            a, b, g = np.concatenate([a, a]), np.concatenate([b, b]), np.concatenate([g, g])
            b[row, i], a[row + len(row), i] = half, half
            lo, hi, home = np.concatenate([lo, a]), np.concatenate([hi, b]), np.concatenate([home, g])
        return dict(status="certified", regions=regions)


HELD = None


def part(rows):
    check, lo, hi, home, end = HELD
    return check.solve(lo[rows], hi[rows], home[rows], end - time.time())


def verify(shape, seconds, cores, slow=False):
    """The first k steps from the real start, and one round from every state of the shape. slow: the round with `Check`, that needs no compiler."""
    global HELD
    case, end, regions = shape.case, time.time() + seconds, 0
    e = shape.rest(np.zeros((1, 2)), case.p["u"][None])[0]
    for t in range(1, shape.k + 1):
        box = [np.concatenate([np.zeros(2), np.full(t, s), e])[None] for s in (-1., 1.)]
        r = Check(shape, t).solve(*box, np.array([-1]), min(120., end - time.time()))
        regions += r["regions"]
        if r["status"] != "certified":
            return r | dict(where=f"start, step {t}", regions=regions)
    if not slow:
        import fast
        r = fast.round_(shape, end - time.time(), cores)
        return r | dict(regions=regions + r["regions"])
    axes, one = [0, M // 2], np.ones((len(shape.home), shape.k))
    lo, hi = np.hstack([case.cells[0], -one, shape.lo[shape.home][:, axes]]), np.hstack([case.cells[1], one, shape.hi[shape.home][:, axes]])
    HELD, out = (Check(shape), lo, hi, shape.home, end), []
    parts = np.array_split(np.random.default_rng(0).permutation(len(lo)), min(len(lo), 16 * cores))
    if cores == 1:
        for rows in parts:
            out.append(part(rows))
            if out[-1]["status"] == "counterexample":
                break
    else:
        with multiprocessing.get_context("fork").Pool(cores) as pool:
            for a in pool.imap_unordered(part, parts):
                out.append(a)
                if a["status"] == "counterexample":
                    break
    regions += sum(a["regions"] for a in out)
    if out[-1]["status"] == "counterexample":
        return out[-1] | dict(where="round", regions=regions)
    whole = len(out) == len(parts) and all(a["status"] == "certified" for a in out)
    return dict(status="certified" if whole else "undetermined", where="round", regions=regions, done=sum(a["status"] == "certified" for a in out) / len(parts))


def program(job):
    held, row, start, r = job
    return np.array(r["reading"]) if "reading" in r else S.program(row, start)[0]


def why(job):
    """Where the shape breaks, starting from states of real runs, with zones as small as one cell. visited: only the cells where a real run has been, that is not a proof."""
    net, side, only = job
    row, t0 = net[1], time.perf_counter()
    case = Case(V.net(row), program(net), V.key(row, 971))
    on, place, seen = B.visited(case.law, case.cells, V.key(row, 958))
    out = dict(seed=row["seed"], side=side, visited=only)
    if only:
        case.place, case.cells = case.place[on], (case.cells[0][on], case.cells[1][on])
        case.low = case.cells[0].min(0)
        case.place = case.place - case.place.min(0)
    shape = Shape(case, side, 2)
    shape.slack, shape.more = SLACK[-1]
    shape.add(case.z, shape.rest(case.z, case.h))
    had = ~np.isnan(shape.mid[:, 0])
    shape.fill()
    out |= shape.grow(V.key(row, 975))
    (z, x, e), y = shape.last
    i = np.argsort(-y)[:200]
    zone = shape.number(np.clip(shape.zones(z[i]), 0, shape.many - 1))
    out |= dict(real_output=float(max(abs(case.go(case.z[a:a + 100000], np.zeros((len(case.z[a:a + 100000]), 1)), case.h[a:a + 100000])[2]).max() for a in range(0, len(case.z), 100000)) / U.EPS),
                worst=[dict(z=z[j].tolist(), x=x[j].tolist(), e=e[j].tolist(), output=float(y[j])) for j in i[:5]],
                in_visited_cells=float(np.mean([tuple(q) in seen for q in place(z[i])])), in_zones_with_real_states=float(had[zone].mean()),
                width=(shape.hi - shape.lo)[shape.home].mean(0).tolist(), seconds=time.perf_counter() - t0)
    print(f"{out['seed']:5d} zones of {side}, {'visited' if only else 'all    '} {out['why']:13s} rounds {out['rounds']:3d} output {out['output']:.2f} (real runs {out['real_output']:.2f}) | worst: in visited cells {out['in_visited_cells']:.2f}, in zones with real states {out['in_zones_with_real_states']:.2f}, z {np.round(z[i[0]], 2)} x {np.round(x[i[0]], 2)} e {np.round(e[i[0]], 3)} | width {np.round(out['width'], 3)[[0, 2, 4, 6]]} | {out['seconds']:.0f} s", flush=True)
    return out


def direct(job):
    """A wrong program with the shape of the right one, straight to the verifier. It must not be accepted."""
    row, r = job
    t0, p, rng = time.perf_counter(), V.net(row), V.key(row, 976)
    shape = load(p, r)
    law = V.changed(shape.case.law, "random coefficient", rng)
    out = dict(task=r["task"], seed=r["seed"], way=r["way"], distance=V.distance(p, law, rng))
    out["wrong"] = out["distance"] > U.EPS
    shape.case.law = law
    v = verify(shape, 60., 4)
    out |= dict(proved=v["status"] == "certified", why=f"{v['where']}: {v['status']}")
    print(f"{out['seed']:5d} {out['way']:22s} wrong, direct: distance {out['distance']:.2f} accepted {out['proved']} | {out['why']} | {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def nets():
    return B.nets()


def propose(job):
    """The shape, on one core. wrong: with a wrong program, that must have none."""
    net, way, wrong = job
    row, (kind, k), t0 = net[1], WAYS[way], time.perf_counter()
    p, law, rng = V.net(row), program(net), V.key(row, 971 + wrong)
    out = dict(task=row["task"], seed=row["seed"], way=way, wrong=wrong)
    if wrong:
        law = V.changed(law, "random coefficient", rng)
        out["distance"] = V.distance(p, law, rng)
        if out["distance"] <= U.EPS:
            return out | dict(closed=None, why="it is still near the network")
        if S.region(law) is None:
            return out | dict(closed=False, why="no region")
    case, Q = Case(p, law, rng), None
    out |= dict(law=case.law.tolist(), E=case.E.tolist())
    if kind == "ellipse":
        top, Q = ellipse(case, k, rng)
        out["at_points"] = top
        shape = Shape(case, 0, k, Q)
        shape.lo[:], shape.hi[:], shape.mid[:] = -1, 1, 0
        out |= dict(closed=top < 1, why="closed" if top < 1 else "no ellipse")
    else:
        for slack, more in SLACK:                                             # the loosest that closes
            shape = Shape(case, kind, k)
            shape.slack, shape.more = slack, more
            shape.add(case.z, shape.rest(case.z, case.h))
            shape.fill()
            out |= dict(slack=slack) | shape.grow(rng, most_=1. if slack == SLACK[-1][0] else .9)
            if out["closed"]:
                break
    out |= dict(shape=shape.save() if out["closed"] else None, seconds=time.perf_counter() - t0)
    print(f"{out['seed']:5d} {way:22s} {'wrong program ' if wrong else ''}{out['why']:14s} | rounds {out.get('rounds')} slack {out.get('slack')} output {out.get('output', 9):.2f} at points {out.get('at_points', 9):.2f} | {out['seconds']:.0f} s", flush=True)
    return out


def square(r, way):
    """A box of sharp.py as a shape: a square, in its own coordinates."""
    law, grid, far = np.array(r["law"]), r.get("grid", 1), abs(UNIT).sum(0).tolist()
    cells = B.region(law, grid) if grid > 1 else S.region(law)
    side = int(np.round((cells[0] - cells[0].min(0)) / (cells[1] - cells[0])).max()) + 1
    shape = dict(slack=0., more=.01, Q=(np.array(r["M"]) / np.array(r["box"])).tolist(), side=side, k=r["k"], lo=[[-v for v in far]], hi=[far], mid=[[0., 0.]])
    return dict(task=r["task"], seed=r["seed"], way=way, wrong=False, closed=True, law=r["law"], E=r["E"], grid=grid, shape=shape)


def boxes():
    """Those of section 13."""
    rows = json.loads((S.RESULTS / "box_why.json").read_text(encoding="utf8"))["boxes"]
    return [square(r, "box, " + r["way"]) for r in rows if r["why"] == "box found" and r["way"] != "only visited" and r["degree"] == 2]


def load(p, r):
    case = Case(p, np.array(r["law"]), np.random.default_rng(0), r["E"], r.get("grid", 1))
    s = r["shape"]
    shape = Shape(case, s["side"], s["k"], np.array(s["Q"]))
    shape.slack, shape.more = s["slack"], s["more"]
    shape.lo, shape.hi, shape.mid = (np.array(s[a]) for a in ("lo", "hi", "mid"))
    return shape


def prove(job, cores=4, limit=300.):
    """Verify; what is wrong makes the shape grow, and again."""
    row, r = job
    t0, shape, rng, rounds, regions = time.perf_counter(), load(V.net(row), r), V.key(row, 973), 0, 0
    out = dict(task=r["task"], seed=r["seed"], way=r["way"], wrong=r["wrong"], law=r["law"], E=r["E"], grid=r.get("grid", 1), proved=False)
    while True:
        left = limit - (time.perf_counter() - t0)
        v = verify(shape, left, cores) if left > 5 else dict(status="undetermined", where="time", regions=0)
        rounds, regions = rounds + 1, regions + v["regions"]
        if v["status"] != "counterexample" or v["at"]["output"]:
            break
        shape.add(np.array(v["at"]["z"]), np.array(v["at"]["e"]))
        g = shape.grow(rng, 60)
        if g["why"] == "output":
            v = dict(status="the shape grew too much", where="grow", regions=0)
            break
    out |= dict(proved=v["status"] == "certified", why="" if v["status"] == "certified" else f"{v['where']}: {v['status']}", rounds=rounds, regions=regions, done=v.get("done"), shape=shape.save(), seconds=time.perf_counter() - t0)
    print(f"{out['seed']:5d} {out['way']:22s} {'wrong program ' if r['wrong'] else ''}proved {out['proved']} | {out['why']} | rounds {rounds} regions {regions} done {out['done']} | {out['seconds']:.0f} s", flush=True)
    return out


def audit(job):
    """Attack on a finished proof with points, without the bounds: states drawn in another way, and climbing. Every value must be at most 1."""
    row, r = job
    s, rng, most = load(V.net(row), r), V.key(row, 974), 0.

    def value(c, z, x, e):
        z2, e2, out = s.after(z, x, e)
        n = s.number(s.zones(z2))
        v, mid, half = e2 @ UNIT, (s.hi[n] + s.lo[n]) / 2, (s.hi[n] - s.lo[n]) / 2 + 1e-9
        return np.maximum((abs(v - mid) / half).max(1), out)
    for _ in range(20):
        c = rng.integers(0, len(s.home), 200000)
        i, w = s.home[c], rng.random((len(c), 2))
        e = s.lo[i][:, [0, M // 2]] + w * (s.hi[i] - s.lo[i])[:, [0, M // 2]]
        inside = ((e @ UNIT <= s.hi[i]) & (e @ UNIT >= s.lo[i])).all(1)
        c, i, e = c[inside], i[inside], e[inside]
        z, x = s.case.cells[0][c] + s.case.wide * rng.random((len(c), 2)), rng.uniform(-1, 1, (len(c), s.k))
        y = value(c, z, x, e)
        t = np.argsort(-y)[:300]
        c, i, z, x, e, y = c[t], i[t], z[t], x[t], e[t], y[t]
        for j in range(60):
            d = .3 * .92 ** j
            z2 = np.clip(z + s.case.wide * d * rng.normal(size=z.shape), s.case.cells[0][c], s.case.cells[1][c])
            x2, e2 = np.clip(x + d * rng.normal(size=x.shape), -1, 1), e + d * rng.normal(size=e.shape) * (s.hi[i] - s.lo[i])[:, [0, M // 2]]
            y2 = np.where(((e2 @ UNIT <= s.hi[i]) & (e2 @ UNIT >= s.lo[i])).all(1), value(c, z2, x2, e2), 0)
            up = y2 > y
            z[up], x[up], e[up], y[up] = z2[up], x2[up], e2[up], y2[up]
        most = max(most, float(y.max()))
    found = X.search(V.net(row), np.array(r["law"]), rng)[0]
    print(f"{r['seed']:5d} {r['way']:22s} attack: largest condition {most:.4f} (at most 1), error in runs {found:.3f} (at most {U.EPS})", flush=True)
    return dict(task=r["task"], seed=r["seed"], way=r["way"], wrong=r["wrong"], condition=most, runs=found)
