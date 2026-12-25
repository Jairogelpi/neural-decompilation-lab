"""The largest relation, by taking away (SHARP.md, section 16). No shape is chosen.

The states are pairs (z, rest), rest = (h - E(z)) Q, in a grid of 4 dimensions. For each cell and slice of the input, the bounds of fast.py say in which cells the next state can be and if the output is near.
The next z is always in the region of the program, that `area` of whole.py proves closed for every input: the cells out of it do not count.
A cell goes away if its output can go out of the limit, or if it can go to a cell that is not there. When no more go away, what is left is a relation that is kept: if the real start enters it, the program is proved for every length."""
import json
import time

import numpy as np
from numba import njit, prange

import ceiling as C
import fast as F

Z, S, U, V, H, B = C.Z, C.S, C.U, C.V, C.H, C.B
LEVELS = ((1, 64, 1.), (1, 128, 1.), (2, 128, 1.), (2, 192, 1.))              # cells of z (1: 80 a side), cells of the rest a side, how large the grid is
pjit = njit(parallel=True, cache=False, error_model="numpy")


@pjit
def gone(dead, total):
    """How many dead cells there are before each corner, in the 4 dimensions."""
    a, n = dead.shape[0], dead.shape[2]
    for p in prange(a):
        for q in range(a):
            for i in range(n):
                row = 0
                for j in range(n):
                    row += dead[p, q, i, j]
                    total[p + 1, q + 1, i + 1, j + 1] = total[p + 1, q + 1, i, j + 1] + row
        for q in range(a):
            total[p + 1, q + 1] += total[p + 1, q]
    for q in prange(a):
        for p in range(a):
            total[p + 1, q + 1] += total[p, q + 1]


@njit(error_model="numpy")
def lost(g, total):
    """How many dead cells in a block of cells: first and last in each dimension."""
    n = 0
    for m in range(16):
        k = (np.int64(g[1]) + 1 if m & 1 else np.int64(g[0]), np.int64(g[3]) + 1 if m & 2 else np.int64(g[2]), np.int64(g[5]) + 1 if m & 4 else np.int64(g[4]), np.int64(g[7]) + 1 if m & 8 else np.int64(g[6]))
        n += total[k] if ((m & 1) + (m >> 1 & 1) + (m >> 2 & 1) + (m >> 3)) % 2 == 0 else -total[k]
    return n


@njit(error_model="numpy")
def clear(g, total):
    return lost(g, total) == 0


@njit(error_model="numpy")
def check(z, i, j, n, limit, a, c, g, hull, low, wide, nz, half, step, total, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """Can a state of this cell of z, with a rest in these n x n cells, leave for any input? 1: no, and hull has all the cells where it goes. 0: not known after `limit` regions. -1: the centre of one does."""
    centre, radius, blame, nzc, rz, bz = np.zeros(3), np.zeros(3), np.zeros((5, 3)), np.zeros(2), np.zeros(2), np.zeros((5, 2))
    mid, rad, h, nr = np.zeros(5), np.zeros(5), np.zeros(2), total.shape[2] - 1
    for d in range(2):
        a[0, d], c[0, d] = z[d], z[d] + wide[d]
    a[0, 2], c[0, 2] = -1., 1.
    a[0, 3], c[0, 3], a[0, 4], c[0, 4] = -half[0] + i * step[0], -half[0] + (i + n) * step[0], -half[1] + j * step[1], -half[1] + (j + n) * step[1]
    for d in range(4):
        hull[2 * d], hull[2 * d + 1] = 255, 0
    top, regions = 1, 0
    while top:
        top -= 1
        regions += 1
        for d in range(5):
            mid[d], rad[d] = (a[top, d] + c[top, d]) / 2, (c[top, d] - a[top, d]) / 2 * (1 + 1e-9)
        F.bound(mid, rad, 1, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3, centre, radius, blame, nzc, rz, bz)
        good = abs(centre[2]) + radius[2] <= 1                                # so written, a number that is not one is not good
        for d in range(2):
            p, q = max(np.floor((nzc[d] - rz[d] - low[d]) / wide[d]), 0.), min(np.floor((nzc[d] + rz[d] - low[d]) / wide[d]), nz - 1.)      # the next z is in the region, that is proved closed apart
            u, v = np.floor((centre[d] - radius[d] + half[d]) / step[d]), np.floor((centre[d] + radius[d] + half[d]) / step[d])
            if not (p <= q and u >= 0 and v < nr):
                good = False
            else:
                g[2 * d], g[2 * d + 1], g[4 + 2 * d], g[5 + 2 * d] = int(p), int(q), int(u), int(v)
        if good and clear(g, total):
            for d in range(4):
                hull[2 * d], hull[2 * d + 1] = min(hull[2 * d], g[2 * d]), max(hull[2 * d + 1], g[2 * d + 1])
            continue
        for d in range(2):                                                    # the centre, calculated without bounds
            e = Ec[d]
            h[d] = e[0] + e[1] * mid[0] + e[2] * mid[1] + e[3] * mid[0] ** 2 + e[4] * mid[0] * mid[1] + e[5] * mid[1] ** 2 + mid[3] * move[0, d] + mid[4] * move[1, d]
        z0, z1, h0, h1, y = F.follow(mid[:2], mid[2:3], h, 1, W, b, Vo, co, ro, do, law)
        if not abs(y) <= F.EPS:
            return -1
        u, v = int(np.floor((z0 - low[0]) / wide[0])), int(np.floor((z1 - low[1]) / wide[1]))
        if 0 <= u < nz and 0 <= v < nz:
            g[0], g[1], g[2], g[3] = u, u, v, v
            inside = True
            for d in range(2):
                e = Er[d]
                w = np.floor((h0 * read[0, d] + h1 * read[1, d] - (e[0] + e[1] * z0 + e[2] * z1 + e[3] * z0 * z0 + e[4] * z0 * z1 + e[5] * z1 * z1) + half[d]) / step[d])
                if not (0 <= w < nr):
                    inside = False
                else:
                    g[4 + 2 * d], g[5 + 2 * d] = int(w), int(w)
            if not inside or not clear(g, total):
                return -1
        if regions + top + 2 > limit:
            return 0
        at, most = 0, -1.
        for d in range(5):
            v = blame[d, 0] / step[0] + blame[d, 1] / step[1] + .3 * (bz[d, 0] / wide[0] + bz[d, 1] / wide[1]) + (nr * blame[d, 2] if abs(centre[2]) + radius[2] > 1 else 0.)
            if v > most:
                at, most = d, v
        for d in range(5):
            a[top + 1, d], c[top + 1, d] = a[top, d], c[top, d]
        c[top, at], a[top + 1, at] = mid[at], mid[at]
        top += 2
    return 1


@pjit
def points(place, dead, xs, low, wide, half, step, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """The same with the centre of each cell and some inputs, without bounds: cheap, and what goes away so could not stay. How many go away."""
    nz, nr, went = dead.shape[0], dead.shape[2], 0
    for c in prange(len(place)):
        p, q = place[c]
        z, h, x = low + (np.array([p, q]) + .5) * wide, np.zeros(2), np.zeros(1)
        base = np.zeros(2)
        for d in range(2):
            e = Ec[d]
            base[d] = e[0] + e[1] * z[0] + e[2] * z[1] + e[3] * z[0] ** 2 + e[4] * z[0] * z[1] + e[5] * z[1] ** 2
        for i in range(nr):
            for j in range(nr):
                if dead[p, q, i, j]:
                    continue
                r0, r1 = -half[0] + (i + .5) * step[0], -half[1] + (j + .5) * step[1]
                for d in range(2):
                    h[d] = base[d] + r0 * move[0, d] + r1 * move[1, d]
                for m in range(len(xs)):
                    x[0] = xs[m]
                    z0, z1, h0, h1, y = F.follow(z, x, h, 1, W, b, Vo, co, ro, do, law)
                    good = abs(y) <= F.EPS
                    if good:
                        u, v = int(np.floor((z0 - low[0]) / wide[0])), int(np.floor((z1 - low[1]) / wide[1]))
                        w = np.zeros(2)
                        for d in range(2):
                            e = Er[d]
                            w[d] = np.floor((h0 * read[0, d] + h1 * read[1, d] - (e[0] + e[1] * z0 + e[2] * z1 + e[3] * z0 * z0 + e[4] * z0 * z1 + e[5] * z1 * z1) + half[d]) / step[d])
                        good = 0 <= u < nz and 0 <= v < nz and 0 <= w[0] < nr and 0 <= w[1] < nr and not dead[u, v, int(w[0]), int(w[1])]
                    if not good:
                        dead[p, q, i, j] = 1
                        went += 1
                        break
    return went


@pjit
def cut(place, dead, total, hulls, count, block, few, many, low, wide, half, step, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """One pass. How many cells go away. What was good is looked at again only if something has gone from where it goes."""
    nz, nr, went = dead.shape[0], dead.shape[2], 0
    for c in prange(len(place)):
        p, q = place[c]
        z = low + np.array([p, q]) * wide
        lo, hi, g, hull = np.zeros((many + 2, 5)), np.zeros((many + 2, 5)), np.zeros(8, np.int64), np.zeros(8, np.int64)
        for i0 in range(0, nr, block):
            for j0 in range(0, nr, block):
                old, live = False, 0
                for i in range(i0, i0 + block):
                    for j in range(j0, j0 + block):
                        if not dead[p, q, i, j]:
                            live += 1
                            if count[c, i, j] < 0 or lost(hulls[c, i, j], total) != count[c, i, j]:
                                old = True
                if not old:
                    continue
                if live == block * block and check(z, i0, j0, block, few, lo, hi, g, hull, low, wide, nz, half, step, total, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3) == 1:
                    n = lost(hull, total)
                    for i in range(i0, i0 + block):
                        for j in range(j0, j0 + block):
                            hulls[c, i, j], count[c, i, j] = hull, n
                    continue
                for i in range(i0, i0 + block):
                    for j in range(j0, j0 + block):
                        if dead[p, q, i, j] or (count[c, i, j] >= 0 and lost(hulls[c, i, j], total) == count[c, i, j]):
                            continue
                        if check(z, i, j, 1, many, lo, hi, g, hull, low, wide, nz, half, step, total, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3) == 1:
                            hulls[c, i, j], count[c, i, j] = hull, lost(hull, total)
                        else:
                            dead[p, q, i, j] = 1
                            went += 1
    return went


class Carve:
    def __init__(self, case, cells, nr, times):
        self.case, self.nr = case, nr
        self.low, self.wide = cells[0].min(0), (cells[1] - cells[0])[0]
        self.place = np.round((cells[0] - self.low) / self.wide).astype(int)
        self.nz = int(self.place.max()) + 1
        self.on = np.zeros((self.nz, self.nz), bool)
        self.on[tuple(self.place.T)] = True
        assert max(self.nz, nr) < 255                                         # they are kept in one byte
        rest = case.h - U.table_of(case.z, case.terms) @ case.E
        z, x = np.repeat((cells[0] + cells[1]) / 2, 21, 0), np.tile(np.linspace(-1, 1, 21), len(cells[0]))[:, None]

        def after(z, x, e):
            z2, h2, _ = case.go(z, x, U.table_of(z, case.terms) @ case.E + e)
            return h2 - U.table_of(z2, case.terms) @ case.E
        new, rng = after(z, x, 0), np.random.default_rng(0)                   # what one step adds to a rest of zero, in all the region
        i, e = rng.integers(len(z), size=1500), rng.uniform(-3, 3, (1500, 2)) * abs(new).max(0)
        J = np.stack([after(z[i], x[i], e + d) - after(z[i], x[i], e - d) for d in np.eye(2) * 1e-5], 1) / 2e-5
        self.growth, self.Q = U.K.coordinates(J, rng, 60., 1500)              # the axes in which one step shrinks the rest most
        most, small = abs(new @ self.Q).max() / max(1 - self.growth, .2), 1.2 * abs(rest @ self.Q).max(0)
        z, x, back = z[i], x[i], np.linalg.inv(self.Q)
        room = [[abs(case.go(z, x, U.table_of(z, case.terms) @ case.E + t * most * d)[2]) > U.EPS for t in np.linspace(-1, 1, 82)] for d in back]
        near = [np.where(o.any(0), abs(np.linspace(-1, 1, 82))[np.where(o, abs(np.linspace(-1, 1, 82))[:, None], 9.).argmin(0)], 1.) for o in np.array(room)]
        self.half = times * np.maximum(small, most * np.median(near, 1))      # along each axis, until the output goes out of the limit: past it there is little that can stay
        f = lambda a: np.ascontiguousarray(np.asarray(a, float))
        p = case.p
        self.fixed = (f(p["W"]), f(p["b"]), f(p["V"].T), f(p["c"]), f(p["r"]).ravel(), float(np.ravel(p["d"])[0]), f(np.linalg.inv(self.Q)), f(self.Q),
                      f(case.E.T), f((case.E @ self.Q).T), f(case.law.T), F.PAIRS2, F.PAIRS3)

    def run(self, block=8, few=60, many=400, seconds=np.inf, say=False):
        """Take away until nothing goes. How many passes, or None without time."""
        t0, order = time.perf_counter(), np.random.default_rng(0).permutation(len(self.place))      # so that the threads have the same work
        place, step = self.place[order], 2 * self.half / self.nr
        self.dead, self.total = np.zeros((self.nz, self.nz, self.nr, self.nr), np.uint8), np.zeros((self.nz + 1, self.nz + 1, self.nr + 1, self.nr + 1), np.int32)
        first, xs = 1, np.linspace(-1, 1, 17)
        while points(place, self.dead, xs, self.low, self.wide, self.half, step, *self.fixed):
            first += 1
        self.live = [float(1 - self.dead[tuple(self.place.T)].mean())]        # what is left before the bounds
        if say:
            print(f"   points: {first} passes, left {self.live[0]:.4f}, {time.perf_counter() - t0:.0f} s", flush=True)
        if say == "points" or not self.live[0]:
            return first
        hulls, count = np.zeros((len(place), self.nr, self.nr, 8), np.uint8), np.full((len(place), self.nr, self.nr), -1, np.int32)
        passes, live = 0, int(round(self.live[0] * len(place) * self.nr ** 2))
        while time.perf_counter() - t0 < seconds:
            self.total[:] = 0
            gone(self.dead, self.total)
            passes += 1
            went = 0
            for a in range(0, len(place), 256):                                   # by parts, to look at the clock
                went += cut(place[a:a + 256], self.dead, self.total, hulls[a:a + 256], count[a:a + 256], block, few, many, self.low, self.wide, self.half, step, *self.fixed)
                if time.perf_counter() - t0 > seconds:
                    break
            else:
                live -= went
                if not went or not live:
                    return passes
                if say:
                    print(f"   pass {passes}: {went} went, left {live / len(place) / self.nr ** 2:.4f}, {time.perf_counter() - t0:.0f} s", flush=True)
                continue
            break
        self.dead[:] = 1                                                      # not finished: nothing is proved
        return None

    def start(self, steps=3, most=300000):
        """The real start, that needs not be in the relation: after some step, for all the inputs, the state is in it, and the outputs until then are near. Which step, or None."""
        self.total[:] = 0                                                     # counted again: the one of the last pass can be old
        gone(self.dead, self.total)
        e = (self.case.p["u"] - U.table_of(np.zeros((1, 2)), self.case.terms)[0] @ self.case.E) @ self.Q
        step = 2 * self.half / self.nr
        for k in range(1, steps + 1):
            n = 4 + k
            todo, regions, inside, near = [(np.full(k, -1.), np.full(k, 1.))], 0, True, True
            while todo and near and regions < most:
                a, c = todo.pop()
                regions += 1
                mid, rad = np.concatenate([np.zeros(2), (a + c) / 2, e]), np.concatenate([np.zeros(2), (c - a) / 2, np.zeros(2)])
                centre, radius, blame, nz, rz, bz = np.zeros(3), np.zeros(3), np.zeros((n, 3)), np.zeros(2), np.zeros(2), np.zeros((n, 2))
                F.bound(mid, rad, k, *self.fixed, centre, radius, blame, nz, rz, bz)
                far = abs(centre[2]) + radius[2] > 1
                at = np.floor(np.concatenate([(nz - rz - self.low) / self.wide, (nz + rz - self.low) / self.wide, (centre[:2] - radius[:2] + self.half) / step, (centre[:2] + radius[:2] + self.half) / step]))
                g = at[[0, 2, 1, 3, 4, 6, 5, 7]]
                g[[0, 2]], g[[1, 3]] = np.maximum(g[[0, 2]], 0), np.minimum(g[[1, 3]], self.nz - 1)
                ok = g[0] <= g[1] and g[2] <= g[3] and min(g[4], g[6]) >= 0 and max(g[5], g[7]) < self.nr and clear(g.astype(np.int64), self.total)
                if (far or (inside and not ok)):
                    if (c - a).max() < 2 ** -9:
                        inside, near = False, near and not far
                        if far:
                            break
                        continue
                    i = (c - a).argmax()
                    m, x, y = (a[i] + c[i]) / 2, a.copy(), c.copy()
                    x[i], y[i] = m, m
                    todo += [(a, y), (x, c)]
            if not near or todo:
                return None
            if inside:
                return k
        return None

    def has(self, z, h):
        """Which states are in the relation, without bounds."""
        i = np.floor(np.column_stack([(z - self.low) / self.wide, ((h - U.table_of(z, self.case.terms) @ self.case.E) @ self.Q + self.half) / (2 * self.half / self.nr)])).astype(int)
        ok = ((i >= 0) & (i < [self.nz, self.nz, self.nr, self.nr])).all(1)
        ok[ok] = (self.dead[tuple(i[ok].T)] == 0) & self.on[tuple(i[ok, :2].T)]
        return ok

    def attack(self, rng, many=200000):
        """Points of the relation, most of them in cells of its edge. How many leave it in one step, and the largest error of a future, as a part of the limit."""
        live = np.argwhere((self.dead == 0) & self.on[:, :, None, None])
        near = np.zeros(len(live), bool)
        for d in range(2, 4):
            for s in (-1, 1):
                a = live.copy()
                a[:, d] += s
                ok = (a[:, d] >= 0) & (a[:, d] < self.nr)
                near |= ~ok
                near[ok] |= self.dead[tuple(a[ok].T)] == 1
        c = np.concatenate([p[rng.integers(len(p), size=many // 2)] for p in (live, live[near] if near.any() else live)])
        u = np.where(rng.random((many, 4)) < .5, rng.random((many, 4)), rng.choice([1e-6, 1 - 1e-6], (many, 4)))      # half of them on the sides of the cell
        z = self.low + (c[:, :2] + u[:, :2]) * self.wide
        h = U.table_of(z, self.case.terms) @ self.case.E + (-self.half + (c[:, 2:] + u[:, 2:]) * 2 * self.half / self.nr) @ np.linalg.inv(self.Q)      # the axes are not perpendicular
        assert self.has(z, h).mean() > .999                                   # the points are of the relation: only on the sides of the cells can the rounding change it
        x = np.where(rng.random((many, 1)) < .5, rng.uniform(-1, 1, (many, 1)), rng.choice([-1., 1.], (many, 1)))
        z2, h2, out = self.case.go(z, x, h)
        some = rng.integers(many, size=20000)
        return int((~self.has(z2, h2)).sum()), max(float(abs(out).max()), C.worst(self.case, z[some], h[some], rng)[0]) / U.EPS


def other(p, law, rng, grid):
    """A wrong program that has a region, and its distance to the network as a part of the limit. None if none is found."""
    for _ in range(50):
        new = V.changed(law, "random coefficient", rng)
        far = float(V.distance(p, new, rng)) / U.EPS
        if far > 1 and S.for_proof(new, rng)[1] is not None and B.region(S.for_proof(new, rng)[0], grid) is not None:
            return new, far
    return None, far


def job(net, level, wrong=False, seconds=np.inf, say=False):
    (held, row, start, r), t0 = net, time.perf_counter()
    grid, nr, times = LEVELS[level]
    p, rng, law = V.net(row), V.key(row, 977), Z.program(net)
    out = dict(task=row["task"], seed=row["seed"], held=held, level=level, wrong=wrong)
    if wrong:                                                                 # with its own region and map: the region of another program proves nothing of this one
        law, out["distance"] = other(p, law, rng, grid)
        if law is None:
            return out | dict(proved=False, why="no wrong program with a region")
    case = Z.Case(p, law, rng)
    c = Carve(case, B.region(case.law, grid), nr, times)
    out |= dict(passes=c.run(seconds=seconds, say=say), left_by_points=c.live[0], left=float(((c.dead == 0) & c.on[:, :, None, None]).sum() / (len(c.place) * nr * nr)), start=c.start())
    out["proved"] = out["start"] is not None and out["passes"] is not None and out["left"] > 0
    keep = c.has(case.z, case.h)
    out |= dict(real_states_in=float(keep.mean()), seconds=time.perf_counter() - t0)
    if out["left"] and not wrong:
        out["left_in_a_step"], out["future"] = c.attack(rng)
    print(f"{out['seed']:5d} level {level} {'wrong, distance %.1f' % out['distance'] if wrong else 'right'} | proved {out['proved']} (start {out['start']}) | left {out['left']:.4f} (points {out['left_by_points']:.4f}) after {out['passes']} passes, real states in it {out['real_states_in']:.3f} | "
          f"attack: {out.get('left_in_a_step')} leave, future {out.get('future', 0):.2f} of the limit | {out['seconds']:.0f} s", flush=True)
    return out


def look(net):
    """Only with points, in all the grids: what could be left at best."""
    row = net[1]
    case, out = Z.Case(V.net(row), Z.program(net), V.key(row, 977)), []
    for level, (grid, nr, times) in enumerate(LEVELS):
        t0, c = time.perf_counter(), Carve(case, B.region(case.law, grid), nr, times)
        passes = c.run(say="points")
        out.append(dict(seed=row["seed"], level=level, passes=passes, left=c.live[0], real_states_in=float(c.has(case.z, case.h).mean()), growth=c.growth, half=c.half.tolist(), cells=len(c.place)))
        print(f"{row['seed']:5d} level {level} points: left {c.live[0]:.4f} after {passes} passes, real states in it {out[-1]['real_states_in']:.4f} | growth {c.growth:.2f} | {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def main(seconds=2400., each=300.):
    """First points for all; then the bounds, from the coarse grid to the fine one until a network is proved; and a wrong program for each."""
    t0, nets, out, path = time.perf_counter(), B.nets(), dict(points=[], proofs=[]), S.RESULTS / "carve.json"

    def save():
        path.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
    for net in nets:
        out["points"] += look(net)
        save()
    some = {(r["seed"], r["level"]) for r in out["points"] if r["left"]}
    for level in range(len(LEVELS)):
        for net in nets:
            seed, done = net[1]["seed"], {r["seed"] for r in out["proofs"] if r["proved"] and not r["wrong"]}
            if time.perf_counter() - t0 > seconds or seed in done:
                continue
            if (seed, level) in some:
                out["proofs"].append(job(net, level, seconds=each, say=True))
            if level == 1 or (out["proofs"] and out["proofs"][-1]["seed"] == seed and out["proofs"][-1]["proved"]):
                out["proofs"].append(job(net, level, True, seconds=each))
            save()


def again():
    """The proofs of the first run, repeated with the attack that is right: that one threw points that were not of the relation."""
    path, nets = S.RESULTS / "carve.json", {n[1]["seed"]: n for n in B.nets()}
    out = json.loads(path.read_text(encoding="utf8"))
    out["again"] = []
    for r in [r for r in out["proofs"] if r["proved"]]:
        out["again"].append(job(nets[r["seed"]], r["level"], r["wrong"], say=False))
        path.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
