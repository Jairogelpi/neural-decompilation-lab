"""INV-03 (HYBRID.md, section 11): the proof with modes, with a region of small cells in place of a box.
The state is (mode, z, m, e.., o): z is the variable of the program; m, e.., o are coordinates of the memory of the network, m the one that keeps the mode and o the one of the output; e and o
are measured from a map E(z, m). A cell is a mode and an interval of each number but o, and keeps the limits of what can be inside it. From the real start, every cell that one step can
reach with any allowed input is added, until nothing new appears.
Two parts: `close` looks for the region with quick bounds, and does not need to be trusted; `verify` is the proof: it only reads the region, and its arithmetic is that of checker.py, which covers
its own rounding, with an error of ETA in each number at each step of a run. Usage: modal_exploratory.py --what cells"""
import multiprocessing
import time

import numpy as np

import checker as C
import hidden as H
import hybrid as Y
import modes as M
import whole as U

ETA, TERMS = 1e-11, [(), (0,), (1,), (0, 0), (0, 1), (1, 1)]
WORK = None


class Region:
    def __init__(self, p, program, rng, sizes=(.1, .05, .05), pieces=.1, loose=(.3, .004), deep=8):
        """Coordinates, maps and grid: nothing here needs to be trusted. sizes: of the cells in z, m and the others; pieces: of the inputs; loose: slack allowed, in cells and in o; deep: most cuts."""
        self.p, self.program, self.n, n, self.deep = p, program, len(p["u"]), len(p["u"]), deep
        cells = M.area(program)
        self.many, live = len(cells), [q for q in range(len(cells)) if len(cells[q])]
        q, z, h = sequences(p, program, rng)
        centre = [np.linalg.lstsq(U.table_of(z[q == a][:, None], [(), (0,)]), h[q == a], rcond=None)[0][0] for a in live]
        r = p["r"] / np.linalg.norm(p["r"])
        way = centre[-1] - centre[0] if len(live) > 1 else np.eye(n)[abs(r).argmin()]
        T = np.linalg.qr(np.column_stack([r, way, np.eye(n)]))[0]
        self.T = T[:, [*range(1, n), 0]]
        self.back, self.back_bar = C.inverse(self.T)
        c, self.E, rest = h @ self.T, {}, []
        for a in live:
            A = U.table_of(np.column_stack([z[q == a], c[q == a, 0]]), TERMS)
            self.E[a] = np.linalg.lstsq(A, c[q == a, 1:], rcond=None)[0]
            rest.append(c[q == a, 1:] - A @ self.E[a])
        rest = np.concatenate(rest)
        first = program["first"]
        begin = p["u"] @ self.T
        c = np.vstack([c, begin])
        rest = np.vstack([rest, begin[1:] - (U.table_of(np.array([[program["start"][0], begin[0]]]), TERMS) @ self.E[first])[0]])
        ends = [(min(a.min() for a in cells if len(a)), max(a.max() for a in cells if len(a)))] + [(v.min() - .5 * np.ptp(v) - .1, v.max() + .5 * np.ptp(v) + .1) for v in (c[:, 0], *rest[:, :-1].T)]
        self.grid = [np.linspace(a, b, int(np.ceil((b - a) / s)) + 1) for (a, b), s in zip(ends, (*sizes[:2], *[sizes[2]] * (n - 2)))]
        self.shape = (self.many, *(len(g) - 1 for g in self.grid))
        self.goal = np.array([np.inf, *(loose[0] * (g[1] - g[0]) for g in self.grid[1:]), loose[1]])
        self.laws = {a: [(law, u, v) for law in program["modes"][a] for cut in [np.linspace(law["low"], law["high"], int(np.ceil((law["high"] - law["low"]) / pieces - 1e-9)) + 1)] for u, v in zip(cut, cut[1:])] for a in live}
        self.W1, self.V1, self.c1, self.r1 = self.back @ p["W"][:n], p["V"] @ self.T, p["c"] @ self.T, float(p["r"] @ self.T[:, -1])
        self.keys, self.low, self.high, self.until = np.zeros(0, int), np.zeros((0, n + 1)), np.zeros((0, n + 1)), np.inf
        self.stop = multiprocessing.Event()                          # seen by all the processes: the work of this round is no longer needed

    # ---- quick bounds, only to look for the region

    def quick(self, a, lo, hi, law):
        """One step from boxes of (z, m, e.., o, x): limits of the new (z, m, e.., o), the difference of the outputs, the loose part of each, and what each input has to do with it."""
        p, n, (B, q) = self.p, self.n, lo.shape
        c, r, E = (lo + hi) / 2, (hi - lo) / 2, self.E[a]
        z, m, rz, rm = (w[:, None] for w in (c[:, 0], c[:, 1], r[:, 0], r[:, 1]))
        at, G, s = np.empty((B, n)), np.zeros((B, q, n)), np.zeros((B, n))
        at[:, 0], at[:, 1:] = c[:, 1], E[0] + E[1] * z + E[2] * m + E[3] * z * z + E[4] * z * m + E[5] * m * m + c[:, 2:n + 1]
        G[:, 0, 1:], G[:, 1, 1:], G[:, 1, 0] = (E[1] + 2 * E[3] * z + E[4] * m) * rz, (E[2] + 2 * E[5] * m + E[4] * z) * rm, r[:, 1]
        G[:, np.arange(2, n + 1), np.arange(1, n)] = r[:, 2:n + 1]
        s[:, 1:] = abs(E[3]) * rz * rz + abs(E[4]) * rz * rm + abs(E[5]) * rm * rm
        v, g, t = at @ self.W1 + c[:, -1:] * p["W"][n] + p["b"], G @ self.W1, s @ abs(self.W1)
        g[:, -1] += r[:, -1:] * p["W"][n]
        size = abs(g).sum(1) + t
        l, u = v - size, v + size
        mixed = (l < 0) & (u > 0)
        L = np.where(mixed, u / np.where(mixed, u - l, 1), l >= 0)
        half = np.where(mixed, -L * l / 2, 0)
        at, G, s = (L * v + half) @ self.V1 + self.c1, (g * L[:, None]) @ self.V1, (L * t + half) @ abs(self.V1)
        k, width = np.array(law["law"]), (law["high"] - law["low"]) / 2 or 1.
        x, rx, z, rz = (c[:, -1] - (law["low"] + law["high"]) / 2) / width, r[:, -1] / width, z[:, 0], rz[:, 0]
        new = [k[0, i] + k[1, i] * z + k[2, i] * x + k[3, i] * z * z + k[4, i] * z * x + k[5, i] * x * x for i in (0, 1)]
        by_z, by_x = ([(k[1, i] + 2 * k[3, i] * z + k[4, i] * x) * rz for i in (0, 1)], [(k[2, i] + 2 * k[5, i] * x + k[4, i] * z) * rx for i in (0, 1)])
        more = [abs(k[3, i]) * rz * rz + abs(k[4, i]) * rz * rx + abs(k[5, i]) * rx * rx for i in (0, 1)]
        gap, slope, slack = at[:, -1] * self.r1 + p["d"][0] - new[1], G[:, :, -1] * self.r1, s[:, -1] * abs(self.r1) + more[1]
        slope[:, 0] -= by_z[1]; slope[:, -1] -= by_x[1]
        gap = abs(gap) + abs(slope).sum(1) + slack
        # the rest, measured from the map of the next mode at the new z and m
        E, z, m, sz, sm = self.E[law["to"]], new[0][:, None], at[:, :1].copy(), more[0][:, None], s[:, :1].copy()
        dz, dm, Gz, Gm = E[1] + 2 * E[3] * z + E[4] * m, E[2] + 2 * E[5] * m + E[4] * z, np.zeros((B, q, 1)), G[:, :, :1].copy()
        Gz[:, 0, 0], Gz[:, -1, 0] = by_z[0], by_x[0]
        at[:, 1:] -= E[0] + E[1] * z + E[2] * m + E[3] * z * z + E[4] * z * m + E[5] * m * m
        G[:, :, 1:] -= Gz * dz[:, None] + Gm * dm[:, None]
        Rz, Rm = abs(Gz).sum(1) + sz, abs(Gm).sum(1) + sm
        s[:, 1:] += abs(dz) * sz + abs(dm) * sm + abs(E[3]) * Rz * Rz + abs(E[4]) * Rz * Rm + abs(E[5]) * Rm * Rm
        at, all_, s = np.hstack([z, at]), np.hstack([Rz, abs(G).sum(1) + s]) + 1e-8, np.hstack([sz, s])
        return at - all_, at + all_, gap, s, (abs(g), half / np.maximum(size, 1e-300))

    def leaves(self, a, low, high):
        """The boxes cut until the bounds are not loose: next law, box, limits after one step, difference of the outputs."""
        for law, u, v in self.laws[a]:
            lo, hi = (np.column_stack([b, np.full(len(b), w)]) for b, w in ((low, u), (high, v)))
            cuts, root = np.zeros(len(lo), int), np.maximum(hi - lo, 1e-9)
            while len(lo):
                if time.time() > self.until or self.stop.is_set():
                    raise TimeoutError
                (A, lo), (B, hi), (deep, cuts), (first, root) = ((w[-4096:], w[:-4096]) for w in (lo, hi, cuts, root))
                x, y, gap, s, (g, unit) = self.quick(a, A, B, law)
                share = s[:, 1:] / self.goal[1:]
                bad = (share.max(1) > 1) & (deep < self.deep)
                if bad.any():
                    j, row, P, Q = share[bad].argmax(1), np.arange(int(bad.sum())), A[bad], B[bad]
                    score = np.einsum("bqm,bm->bq", g[bad], unit[bad] * abs(self.V1).T[j])
                    score = score / (score.sum(1, keepdims=True) + 1e-300) + .1 * (Q - P) / first[bad]
                    at = score.argmax(1)
                    half = (P[row, at] + Q[row, at]) / 2
                    P, Q = np.concatenate([P, P]), np.concatenate([Q, Q])
                    Q[row, at], P[row + len(row), at] = half, half
                    lo, hi, cuts, root = np.concatenate([lo, P]), np.concatenate([hi, Q]), np.concatenate([cuts, deep[bad] + 1, deep[bad] + 1]), np.concatenate([root, first[bad], first[bad]])
                if not bad.all():
                    yield law, A[~bad], B[~bad], x[~bad], y[~bad], gap[~bad]

    def touched(self, x, y):
        """First and last cell of each box in each direction of the grid; None if it leaves the grid."""
        first = np.column_stack([np.searchsorted(g, v, "right") - 1 for g, v in zip(self.grid, x.T)])
        last = np.column_stack([np.searchsorted(g, v, "left") - 1 for g, v in zip(self.grid, y.T)])
        return None if not (np.isfinite(x).all() and np.isfinite(y).all()) or (first < 0).any() or (last >= np.array(self.shape[1:])).any() else (first, last)

    def expand(self, to, first, last, x, y):
        """The key of each cell touched, and the part of each box that is in it."""
        many = last - first + 1
        size = many.prod(1)
        k = np.repeat(np.arange(len(first)), size)
        left, at = np.arange(len(k)) - np.repeat(np.cumsum(size) - size, size), []
        for j in range(len(self.grid) - 1, -1, -1):
            at.append(first[k, j] + left % many[k, j])
            left = left // many[k, j]
        at = at[::-1]
        low, high = x[k], y[k]
        for j, g in enumerate(self.grid):
            low[:, j], high[:, j] = np.maximum(low[:, j], g[at[j]]), np.minimum(high[:, j], g[at[j] + 1])
        return np.ravel_multi_index((np.full(len(k), to), *at), self.shape), low, high

    def start(self):
        c = self.p["u"] @ self.T
        z = self.program["start"][0]
        return self.program["first"], np.array([z, c[0], *(c[1:] - (U.table_of(np.array([[z, c[0]]]), TERMS) @ self.E[self.program["first"]])[0])])

    def close(self, seconds, stop=.5, say=False, cores=1, most=400000):
        """Grow the region until it is closed. Gives the reason if it is not."""
        t0, (a, at), self.until = time.perf_counter(), self.start(), time.time() + seconds
        self.keys, self.low, self.high = merged([self.expand(a, *self.touched(at[None] - 1e-6, at[None] + 1e-6), at[None] - 1e-6, at[None] + 1e-6)])
        dirty, rounds, worst, regions = np.arange(len(self.keys)), 0, 0., 0
        why = ""
        while len(dirty) and not why:
            rounds += 1
            new = []
            for got, gap, seen, out in shared(self, touch, dirty, cores):
                new, worst, regions = [*new, got], max(worst, gap), regions + seen           # got is None if there is a reason to stop
                why = why or (out if out else "the outputs separate" if worst > stop else "time over" if time.perf_counter() - t0 > seconds else "")
                if why:                                               # no break: to leave a pool with work inside can block it for ever
                    self.stop.set()
            if why:
                break
            keys, low, high = merged(new)
            place = np.searchsorted(self.keys, keys)
            known = self.keys[np.minimum(place, len(self.keys) - 1)] == keys
            old, mine = place[known], np.flatnonzero(known)
            pad = .03 * (high[mine] - low[mine]) + 1e-6 if rounds > 6 else 1e-6                               # a little more than needed, so that it ends
            less, more = low[mine] < self.low[old], high[mine] > self.high[old]
            self.low[old], self.high[old] = np.where(less, low[mine] - pad, self.low[old]), np.where(more, high[mine] + pad, self.high[old])
            again = self.keys[old[(less | more).any(1)]]
            self.keys, self.low, self.high = merged([(self.keys, self.low, self.high), (keys[~known], low[~known], high[~known])])
            index = np.unravel_index(self.keys, self.shape)[1:]
            for j, g in enumerate(self.grid):
                self.low[:, j], self.high[:, j] = np.maximum(self.low[:, j], g[index[j]]), np.minimum(self.high[:, j], g[index[j] + 1])
            dirty = np.searchsorted(self.keys, np.concatenate([again, keys[~known]]))
            if say:
                print(rounds, "cells", len(self.keys), "to do", len(dirty), "regions", regions, "error", round(worst, 4), "width of o", round(float((self.high - self.low)[:, -1].max()), 3), round(time.perf_counter() - t0), "s", flush=True)
            if len(self.keys) > most:
                why = "too many cells"
        self.until = np.inf
        self.stop.clear()
        return dict(closed=not why, why=why, rounds=rounds, regions=regions, cells=len(self.keys), error=worst)

    # ---- the proof

    def step(self, a, low, high, law):
        """Bounds after one step, with their rounding. Inputs: z, m, e.., o, x. Returns z and m, the rest measured from the map of the next mode, and the difference of the outputs."""
        p, n, (B, q) = self.p, self.n, low.shape
        c = (low + high) / 2
        sym = C.Symbols(B, q)
        given = C.Form(c, C.up(np.maximum(high - c, c - low), 1)[:, :, None] * np.eye(q), np.zeros((B, q)))
        z, m, x = given[[0]], given[[1]], given[[q - 1]]
        rest = C.add(sym.loose(C.polynomial(given[[0, 1]], TERMS, self.E[a])), given[np.arange(2, n + 1)])
        h = C.linear(C.join(m, rest), self.back, 0., self.back_bar)
        h = C.linear(sym.relu(C.linear(C.join(h, x), p["W"], p["b"])), p["V"], p["c"])
        h.s = C.up(h.s + ETA, 1)
        half = (law["high"] - law["low"]) / 2 or 1.
        slope, shift, coef = np.array([[1 / half]]), -(law["low"] + law["high"]) / 2 / half, np.array(law["law"])
        inside = C.linear(x, slope, shift, 8 * C.U * abs(slope))      # x from -1 to 1 inside its interval, with the rounding of these three numbers
        inside.s = C.up(inside.s + 8 * C.U * abs(shift) + 8 * C.U, 2)
        new = C.polynomial(C.join(z, inside), H.powers(1), coef, C.up(C.U * abs(coef), 1))
        new.s = C.up(new.s + ETA, 1)
        gap = C.add(C.linear(h, p["r"][:, None], p["d"][0]), new[[1]], -1)
        gap.s = C.up(gap.s + ETA, 1)
        to = C.linear(h, self.T)
        place = C.join(new[[0]], to[[0]])
        return C.join(place, C.add(to[np.arange(1, n)], C.polynomial(place, TERMS, self.E[law["to"]]), -1)), gap

    def ends(self, f):
        r = C.up(f.reach()[0] + f.s, 1)
        slip = 4 * C.U * (abs(f.c) + r) + C.TINY
        return f.c - r - slip, f.c + r + slip

    def holds_boxes(self, to, x, y):
        """If each box is inside the region: every cell that it touches is there, and its limits hold the part of the box inside the cell."""
        got = self.touched(x, y)
        if got is None:
            return False
        for s in range(0, len(x), 2000):
            keys, low, high = self.expand(to, got[0][s:s + 2000], got[1][s:s + 2000], x[s:s + 2000], y[s:s + 2000])
            at = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
            if not ((self.keys[at] == keys).all() and (self.low[at] <= low).all() and (self.high[at] >= high).all()):
                return False
        return True

    def verify(self, cores=1):
        """The start is inside, and every step from every cell falls inside: the largest difference of the outputs, at any time. None if something is not inside."""
        n = self.n
        given = C.linear(C.Form(self.p["u"][None], np.zeros((1, 1, n)), np.zeros((1, n))), self.T)
        place = C.join(C.Form(np.array([[float(self.program["start"][0])]]), np.zeros((1, 1, 1)), np.zeros((1, 1))), given[[0]])
        a = self.program["first"]
        if not self.holds_boxes(a, *self.ends(C.join(place, C.add(given[np.arange(1, n)], C.polynomial(place, TERMS, self.E[a]), -1)))):
            return None
        worst, whole = 0., True
        for good, gap in shared(self, inside, np.arange(len(self.keys)), cores):
            whole, worst = whole and good, max(worst, gap)
            if not whole:
                self.stop.set()
        self.stop.clear()
        return worst if whole else None

    def run_error(self):
        """Above the error of one step of a run in each number, with sums in any order ([15] of ROUNDING.md): it must be at most ETA."""
        p, n, m, top = self.p, self.n, len(self.p["b"]), [float(abs(g).max()) for g in self.grid[:2]]
        rest, big = np.maximum(abs(self.low), abs(self.high)).max(0)[2:], float(abs(p["u"]).max())
        for a in self.E:
            f = C.Form(np.zeros((1, 2)), np.array(top)[None, :, None] * np.eye(2), np.zeros((1, 2)))
            c = np.append(top[1], C.polynomial(f, TERMS, self.E[a]).reach()[1][0] + rest)
            big = max(big, float(C.up((c @ (abs(self.back) + self.back_bar)).max(), n + 4)))
        inside = C.up(np.append(np.full(n, big), 1.) @ abs(p["W"]) + abs(p["b"]), n + 3)
        e = C.up(C.gamma(n + 3) * inside, 2)
        memory = C.up((inside + e) @ abs(p["V"]) * C.gamma(m + 2) + e @ abs(p["V"]) + C.gamma(m + 2) * abs(p["c"]), m + 6).max()
        output = C.up(C.gamma(n + 2) * (big * abs(p["r"]).sum() + abs(p["d"][0])), n + 4)
        law = max(C.up(C.gamma(20) * (max(1., top[0]) ** 2 * abs(np.array(l["law"])).sum(0) * (1 + 2 / ((l["high"] - l["low"]) or 1.))).max(), 20) for rows in self.program["modes"] for l in rows)
        return float(max(memory, output, law))

    def holds(self, q, z, h):
        """Which real states (mode, variable, memory) are in the region. Separate from the proof."""
        c, out = h @ self.T, np.zeros(len(z), bool)
        for a in self.E:
            on = np.flatnonzero(q == a)
            s = np.column_stack([z[on], c[on, 0], c[on, 1:] - U.table_of(np.column_stack([z[on], c[on, 0]]), TERMS) @ self.E[a]])
            at = [np.searchsorted(g, v, "right") - 1 for g, v in zip(self.grid, s.T)]
            ok = np.all([(i >= 0) & (i < len(g) - 1) for i, g in zip(at, self.grid)], 0)
            on, s = on[ok], s[ok]
            keys = np.ravel_multi_index((np.full(len(on), a), *(i[ok] for i in at)), self.shape)
            k = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
            out[on] = (self.keys[k] == keys) & (s >= self.low[k] - 1e-9).all(1) & (s <= self.high[k] + 1e-9).all(1)
        return out


def merged(parts):
    """One row for each key: the smallest lower limit and the largest upper one."""
    keys, low, high = (np.concatenate(w) for w in zip(*parts))
    order = np.argsort(keys, kind="stable")
    keys, low, high = keys[order], low[order], high[order]
    first = np.flatnonzero(np.append(True, keys[1:] != keys[:-1])) if len(keys) else np.zeros(0, int)
    return (keys[first], np.minimum.reduceat(low, first), np.maximum.reduceat(high, first)) if len(keys) else (keys, low, high)


def by_mode(g, rows):
    mode = np.unravel_index(g.keys[rows], g.shape)[0]
    return [(a, rows[mode == a]) for a in np.unique(mode)]


def touch(rows):
    try:
        return reached(rows)
    except TimeoutError:
        return None, 0., 0, "time over"


def reached(rows):
    """What some cells reach in one step, with the quick bounds, and a reason to stop if there is one."""
    g, worst, seen, parts, waiting = WORK, 0., 0, [], 0
    for a, mine in by_mode(g, rows):
        for law, _, _, x, y, gap in g.leaves(a, g.low[mine], g.high[mine]):
            worst, seen, got = max(worst, float(gap.max())), seen + len(x), g.touched(x, y)
            if got is None or (got[1] - got[0] + 1).prod(1).max() > 1e6:
                return None, worst, seen, "it leaves the grid"
            size = (got[1] - got[0] + 1).prod(1)
            for part in np.split(np.arange(len(x)), np.flatnonzero(np.diff(np.cumsum(size) // 1000000)) + 1):
                parts.append(merged([g.expand(law["to"], got[0][part], got[1][part], x[part], y[part])]))
                waiting += len(parts[-1][0])
            if waiting > 2000000:
                parts, waiting = [merged(parts)], 0
    return merged(parts), worst, seen, ""


def inside(rows):
    try:
        return proved(rows)
    except TimeoutError:                                              # another part has already failed
        return False, 0.


def proved(rows):
    """The proof for some cells: the pieces come from the quick bounds, and it is enough that they cover the cell; what is said of each piece is calculated again with the arithmetic of the checker."""
    g, worst = WORK, 0.
    for a, mine in by_mode(g, rows):
        for law, lo, hi, _, _, _ in g.leaves(a, g.low[mine], g.high[mine]):
            for s in range(0, len(lo), 512):
                state, gap = g.step(a, lo[s:s + 512], hi[s:s + 512], law)
                l, u = g.ends(gap)
                far = float(np.maximum(-l, u).max())
                if not np.isfinite(far) or not g.holds_boxes(law["to"], *g.ends(state)):
                    return False, worst
                worst = max(worst, far)
    return True, worst


def shared(region, what, rows, cores):
    """The same work for all the cells, in several processes."""
    global WORK
    WORK = region
    if cores == 1 or len(rows) < 50:
        yield what(rows)
        return
    with multiprocessing.get_context("fork").Pool(cores) as pool:
        yield from pool.imap_unordered(what, np.array_split(np.random.default_rng(0).permutation(rows), min(len(rows) // 10, 6 * cores)))
        pool.close()
        pool.join()


def sequences(p, program, rng, runs=3000, length=60):
    """Real states: ordinary inputs, long stretches of small ones, and only the limits."""
    x, third = Y.inputs(runs, length, rng), runs // 3
    x[:third, 20:] = np.where(rng.random((third, length - 20)) < .5, rng.choice([-.7, .7], (third, length - 20)), rng.uniform(-.7, .7, (third, length - 20)))
    x[third:2 * third] = rng.choice([-1, -.9, -.7, 0, .7, .9, 1], (third, length))
    net, seen, hs = H.system(p), [], []
    Y.run_program(program, x, seen)
    h = H.begin(net, runs)
    for v in x.T:
        h = net[1](h, v)
        hs.append(h)
    return np.concatenate([a[0] for a in seen]), np.concatenate([a[1][:, 0] for a in seen]), np.concatenate(hs)


# ---- what is tried (HYBRID.md, section 11)

EPS, LIMIT, CONTROL, CORES, HAND = .15, 700., 250., 4, dict(sizes=(.14, .05, .05), pieces=.2, loose=(.3, .002), deep=14)
CONFIGS = [dict(sizes=(.1, .05, .05), pieces=.05, loose=(.3, .004), deep=6), dict(sizes=(.1, .035, .05), pieces=.05, loose=(.5, .004), deep=6)]


def jobs():
    rows, right = M.jobs(), []
    first = lambda task, seed, case: next(r for r in rows if r["task"].endswith(task) and r["seed"] == seed and r["case"] == case)
    hand = first("two modes", 0, "right")
    out = [hand | dict(config=HAND)] + [hand | dict(case=w, program=M.changed(hand["program"], w), config=HAND) for w in M.WRONG]
    out += [first("memory 2", 1, "right") | dict(case="broken by the attack", config=CONFIGS[0]), first("memory 4", 0, "loses its mode") | dict(config=CONFIGS[0])]
    for seed in (1, 2):
        out += [first("memory 4", seed, w) | dict(config=CONFIGS[0]) for w in M.WRONG]
    return out + [first("memory 4", seed, "right") | dict(config=c) for c in CONFIGS for seed in (2, 1)]


def run(row):
    t0, p = time.perf_counter(), {a: np.array(b, float) for a, b in row["net"].items()}
    out = {a: row[a] for a in ("task", "seed", "case", "config")} | dict(proved=False, bound=None, eta=ETA)
    try:
        g = Region(p, row["program"], np.random.default_rng([row["seed"], 970]), **row["config"])
        print(row["task"], row["seed"], row["case"], "grid", g.shape, flush=True)
        out |= g.close(LIMIT if row["case"] == "right" else CONTROL, say=row["case"] == "right", cores=CORES)
        if out["closed"]:
            out |= dict(bound=g.verify(CORES), run_error=g.run_error(), held=float(g.holds(*sequences(p, row["program"], np.random.default_rng([row["seed"], 971]))).mean()))
            out["proved"] = bool(out["bound"] is not None and out["bound"] <= EPS and out["run_error"] <= ETA)
    except Exception as error:                                        # it counts as not proved, and it is shown
        out |= dict(closed=False, why=f"error: {error!r}")
    out["seconds"] = time.perf_counter() - t0
    table([out])
    return out


def table(rows):
    for r in rows:
        print(f"{r['task']} seed {r['seed']} | {r['case']:20s} | proved {r['proved']} bound {r['bound']} | region closed {r['closed']} {r['why']} | cells {r.get('cells')} rounds {r.get('rounds')} regions {r.get('regions')} error {r.get('error')} | error of a run {r.get('run_error')} real states inside {r.get('held')} | {r['seconds']:.0f} s", flush=True)
