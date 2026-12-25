"""The round of `shapes.verify`, compiled: the same bounds as `Check.bound`, one region at a time, and only the units that can change of side cost something (SHARP.md, section 14).
As before, rounding is covered by a margin and not by a proof of each operation."""
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from numba import njit

import shapes as Z

EPS, U, H = Z.U.EPS, Z.U, Z.H
LONG = 3000000                                                               # regions for one cell: past them it is given up
jit = njit(nogil=True, cache=False, error_model="numpy", fastmath={"reassoc", "contract", "nsz"})       # the order of the sums may change, and the margin covers it
PAIRS2, PAIRS3 = np.array([(0, 0), (0, 1), (1, 1)]), np.array([(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)])


@jit
def poly(coef, pairs, nv, c, S, e, D, out):
    """A polynomial of degree 2 of nv forms c + S.t + error, |t| <= 1. Writes the new S in out; gives the centre and the error."""
    v, err = coef[0], 0.
    out[:D] = 0
    R = np.zeros(3)
    for i in range(nv):
        for d in range(D):
            R[i] += abs(S[i, d])
        a = coef[1 + i]
        v += a * c[i]
        err += abs(a) * e[i]
        for d in range(D):
            out[d] += a * S[i, d]
    size = abs(v)
    for q in range(len(pairs)):
        a = coef[1 + nv + q]
        if a == 0:
            continue
        i, j = pairs[q]
        v += a * c[i] * c[j]
        err += abs(a) * (R[i] * R[j] + (abs(c[i]) + R[i]) * e[j] + (abs(c[j]) + R[j]) * e[i] + e[i] * e[j])
        size += abs(a) * (abs(c[i]) + R[i] + e[i]) * (abs(c[j]) + R[j] + e[j])
        for d in range(D):
            out[d] += a * (c[i] * S[j, d] + c[j] * S[i, d])
    return v, err + 1e-13 * size


@jit
def bound(mid, rad, k, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3, centre, radius, blame, nz, rz, bz):
    """As `Check.bound`, for one region."""
    D, m, many = 2 + k + 2, read.shape[1], len(b)
    q = 2 + k
    zc, zS, ze = np.zeros(3), np.zeros((3, D)), np.zeros(3)
    for i in range(2):
        zc[i], zS[i, i] = mid[i], rad[i]
    hc, hS = np.zeros(2), np.zeros((D, 2))
    ER, share, rows = np.zeros((2 + k * many, 2)), np.zeros((2 + k * many, D)), 2
    tmp = np.zeros(D)
    for i in range(2):
        v, err = poly(Ec[i], P2, 2, zc, zS, ze, D, tmp)
        hc[i] = v + mid[q] * move[0, i] + mid[q + 1] * move[1, i]
        hS[:, i] = tmp
        hS[q, i] += rad[q] * move[0, i]
        hS[q + 1, i] += rad[q + 1] * move[1, i]
        ER[i, i] = err
        s = 1e-300 + rad[0] + rad[1]
        share[i, 0], share[i, 1] = rad[0] / s, rad[1] / s
    hc2, hS2, ER2, Ah = np.zeros(2), np.zeros((D, 2)), np.zeros((2 + k * many, 2)), np.zeros((D, many))
    mean, reach, sV = np.zeros(many), np.zeros(many), np.zeros((2, many))
    y, ye, yS = 0., 0., np.zeros(D)
    for t in range(k):
        x = 2 + t
        hc2[:] = co
        hS2[:] = 0
        new = rows
        for u in range(many):
            mean[u], reach[u] = hc[0] * W[0, u] + hc[1] * W[1, u] + mid[x] * W[2, u] + b[u], 1e-12
        for d in range(D):
            g0, g1, g2 = hS[d, 0], hS[d, 1], rad[x] if d == x else 0.
            for u in range(many):
                Ah[d, u] = g0 * W[0, u] + g1 * W[1, u] + g2 * W[2, u]
                reach[u] += abs(Ah[d, u])
        for r in range(rows):
            g0, g1 = ER[r, 0], ER[r, 1]
            for u in range(many):
                reach[u] += abs(g0 * W[0, u] + g1 * W[1, u])
        for u in range(many):
            a, ra = mean[u], reach[u]
            s, half = (0., 0.) if a + ra <= 0 else (1., 0.)
            if a + ra > 0 and a - ra < 0:
                s = (a + ra) / (2 * ra)
                half = -s * (a - ra) / 2
                ER2[new, 0], ER2[new, 1] = half * Vo[0, u], half * Vo[1, u]
                for d in range(D):
                    share[new, d] = abs(Ah[d, u]) / ra
                new += 1
            sV[0, u], sV[1, u] = s * Vo[0, u], s * Vo[1, u]
            hc2[0] += (s * a + half) * Vo[0, u]
            hc2[1] += (s * a + half) * Vo[1, u]
        # what follows is linear, so the 64 units make one table of 3 x 2
        T00, T01, T10, T11, T20, T21 = 0., 0., 0., 0., 0., 0.
        for u in range(many):
            T00 += W[0, u] * sV[0, u]
            T01 += W[0, u] * sV[1, u]
            T10 += W[1, u] * sV[0, u]
            T11 += W[1, u] * sV[1, u]
            T20 += W[2, u] * sV[0, u]
            T21 += W[2, u] * sV[1, u]
        for d in range(D):
            g0, g1, g2 = hS[d, 0], hS[d, 1], rad[x] if d == x else 0.
            hS2[d, 0], hS2[d, 1] = g0 * T00 + g1 * T10 + g2 * T20, g0 * T01 + g1 * T11 + g2 * T21
        for r in range(rows):
            g0, g1 = ER[r, 0], ER[r, 1]
            ER2[r, 0], ER2[r, 1] = g0 * T00 + g1 * T10, g0 * T01 + g1 * T11
        rows = new
        hc[:], hS[:] = hc2, hS2
        ER[:rows] = ER2[:rows]
        zc[2], ze[2] = mid[x], 0.
        zS[2] = 0
        zS[2, x] = rad[x]
        y, ye = poly(law[2], P3, 3, zc, zS, ze, D, yS)
        a0, e0 = poly(law[0], P3, 3, zc, zS, ze, D, tmp)
        keep = tmp.copy()
        a1, e1 = poly(law[1], P3, 3, zc, zS, ze, D, tmp)
        zc[0], zc[1], ze[0], ze[1] = a0, a1, e0, e1
        zS[0], zS[1] = keep, tmp
    for i in range(2):
        nz[i], rz[i] = zc[i], ze[i]
        for d in range(D):
            bz[d, i] = abs(zS[i, d])
            rz[i] += bz[d, i]
        rz[i] = rz[i] * (1 + 1e-9) + 1e-9
    moved = 1e-300
    for d in range(D):
        moved += bz[d, 0] + bz[d, 1]
    for j in range(m + 1):
        if j < m:
            g0, g1 = read[0, j], read[1, j]
            v, err = poly(Er[j], P2, 2, zc, zS, ze, D, tmp)
            centre[j] = hc[0] * g0 + hc[1] * g1 - v
        else:
            g0, g1 = ro[0] / EPS, ro[1] / EPS
            err = ye / EPS
            tmp[:] = yS / EPS
            centre[j] = hc[0] * g0 + hc[1] * g1 + (do - y) / EPS
        total = err
        for d in range(D):
            s = abs(hS[d, 0] * g0 + hS[d, 1] * g1 - tmp[d])
            total += s
            blame[d, j] = .5 * s + err * (bz[d, 0] + bz[d, 1]) / moved       # its error comes from what moves the next z, inputs too
        for r in range(rows):
            s = abs(ER[r, 0] * g0 + ER[r, 1] * g1)
            total += s
            for d in range(D):
                blame[d, j] += s * share[r, d]
        radius[j] = total * (1 + 1e-9) + 1e-9


@jit
def follow(z, x, h, k, W, b, Vo, co, ro, do, law):
    """One run, without bounds. The next z and h, and the output minus that of the program."""
    z0, z1, h0, h1, y = z[0], z[1], h[0], h[1], 0.
    for t in range(k):
        f = (1., z0, z1, x[t], z0 * z0, z0 * z1, z0 * x[t], z1 * z1, z1 * x[t], x[t] * x[t])
        n0, n1, y = 0., 0., 0.
        for i in range(10):
            n0 += f[i] * law[0, i]
            n1 += f[i] * law[1, i]
            y += f[i] * law[2, i]
        g0, g1 = co[0], co[1]
        for u in range(len(b)):
            a = h0 * W[0, u] + h1 * W[1, u] + x[t] * W[2, u] + b[u]
            if a > 0:
                g0 += a * Vo[0, u]
                g1 += a * Vo[1, u]
        z0, z1, h0, h1 = n0, n1, g0, g1
    return z0, z1, h0, h1, h0 * ro[0] + h1 * ro[1] + do - y


@jit
def search(start, stop, most, low, wide, side, many, on, lo_, hi_, unit, cells, k, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """The cells from start on, one at a time, until `most` regions. status 0: go on from the cell given; 1: a state that leaves; 2: a cell that takes too long."""
    D, m, regions = 2 + k + 2, unit.shape[1], 0
    centre, radius, blame, nz, rz, bz = np.zeros(m + 1), np.zeros(m + 1), np.zeros((D, m + 1)), np.zeros(2), np.zeros(2), np.zeros((D, 2))
    a, c, score, root, found = np.zeros((600, D)), np.zeros((600, D)), np.zeros(D), np.zeros(D), np.zeros(5)
    need_lo, need_hi, size_z = np.zeros(m), np.zeros(m), wide * side
    ax = m // 2
    for cell in range(start, stop):
        if regions > most:
            return 0, cell, regions, found
        i0, i1 = int(np.round((cells[cell, 0] - low[0]) / wide[0])) // side, int(np.round((cells[cell, 1] - low[1]) / wide[1])) // side
        g = i0 * many + i1
        for d in range(2):
            a[0, d], c[0, d] = cells[cell, d], cells[cell, d] + wide[d]
        for d in range(2, 2 + k):
            a[0, d], c[0, d] = -1., 1.
        a[0, D - 2], c[0, D - 2], a[0, D - 1], c[0, D - 1] = lo_[g, 0], hi_[g, 0], lo_[g, ax], hi_[g, ax]
        for d in range(D):
            root[d] = max(c[0, d] - a[0, d], 1e-300)
        top, before = 1, regions
        while top:
            top -= 1
            mid, rad = (a[top] + c[top]) / 2, (c[top] - a[top]) / 2
            out = False                                               # out of the polygon of its zone: it does not matter
            inside = True
            for j in range(m):
                v, r = mid[D - 2] * unit[0, j] + mid[D - 1] * unit[1, j], rad[D - 2] * abs(unit[0, j]) + rad[D - 1] * abs(unit[1, j])
                if v - r > hi_[g, j] + 1e-9 or v + r < lo_[g, j] - 1e-9:
                    out = True
                    break
                if v > hi_[g, j] or v < lo_[g, j]:
                    inside = False
            if out:
                continue
            regions += 1
            bound(mid, rad, k, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3, centre, radius, blame, nz, rz, bz)
            p0, p1 = int(np.floor((nz[0] - rz[0] - low[0]) / size_z[0])), int(np.floor((nz[0] + rz[0] - low[0]) / size_z[0]))
            q0, q1 = int(np.floor((nz[1] - rz[1] - low[1]) / size_z[1])), int(np.floor((nz[1] + rz[1] - low[1]) / size_z[1]))
            span, some = max(p1 - p0, q1 - q0), False
            need_lo[:], need_hi[:] = -np.inf, np.inf
            if span <= 2:
                for i in range(max(p0, 0), min(p1, many - 1) + 1):
                    for l in range(max(q0, 0), min(q1, many - 1) + 1):
                        if on[i, l]:
                            some = True
                            for j in range(m):
                                need_lo[j], need_hi[j] = max(need_lo[j], lo_[i * many + l, j]), min(need_hi[j], hi_[i * many + l, j])
            bad, at, worst = not some, m, -np.inf
            for j in range(m + 1):
                lo, hi = (need_lo[j], need_hi[j]) if j < m else (-1., 1.)
                if not np.isfinite(hi - lo):
                    lo, hi = -1e9, 1e9
                over = max(centre[j] + radius[j] - hi, lo - centre[j] + radius[j])
                if over > 0:
                    bad = True
                over /= max(hi - lo, 1e-9)
                if over > worst:
                    worst, at = over, j
            if not bad:
                continue
            if inside:                                                # the centre, calculated without bounds
                near = some and rz[0] < .05 * wide[0] and rz[1] < .05 * wide[1]
                f0, f1, f2, z0, z1 = Ec[0], Ec[1], 0., mid[0], mid[1]
                h = np.empty(2)
                h[0] = f0[0] + f0[1] * z0 + f0[2] * z1 + f0[3] * z0 * z0 + f0[4] * z0 * z1 + f0[5] * z1 * z1 + mid[D - 2] * move[0, 0] + mid[D - 1] * move[1, 0]
                h[1] = f1[0] + f1[1] * z0 + f1[2] * z1 + f1[3] * z0 * z0 + f1[4] * z0 * z1 + f1[5] * z1 * z1 + mid[D - 2] * move[0, 1] + mid[D - 1] * move[1, 1]
                z0, z1, h0, h1, f2 = follow(mid[:2], mid[2:2 + k], h, k, W, b, Vo, co, ro, do, law)
                leaves = abs(f2) > EPS * (1 + 1e-6)
                i, l = int(np.floor((z0 - low[0]) / size_z[0])), int(np.floor((z1 - low[1]) / size_z[1]))
                if not leaves and 0 <= i < many and 0 <= l < many and on[i, l]:
                    for j in range(m):
                        e = Er[j]
                        v = h0 * read[0, j] + h1 * read[1, j] - (e[0] + e[1] * z0 + e[2] * z1 + e[3] * z0 * z0 + e[4] * z0 * z1 + e[5] * z1 * z1)
                        if v > hi_[i * many + l, j] + 1e-7 or v < lo_[i * many + l, j] - 1e-7:
                            leaves = True
                        elif near and (v > need_hi[j] + 1e-7 or v < need_lo[j] - 1e-7):      # on an edge: the zone beside has to hold it too
                            leaves = True
                if leaves:
                    found[0], found[1], found[2], found[3], found[4] = z0, z1, h0, h1, f2
                    return 1, cell, regions, found
            if top > 597 or regions - before > LONG:
                return 2, cell, regions, found
            s = 1e-300
            for d in range(D):
                s += blame[d, at]
            for d in range(D):
                score[d] = blame[d, at] / s + .2 * 2 * rad[d] / root[d]
            if span > 0:
                s = 1e-300
                for d in range(D):
                    s += bz[d, 0] + bz[d, 1]
                for d in range(D):
                    score[d] += (5. if span > 2 else .5) * (bz[d, 0] + bz[d, 1]) / s
            cut = 0
            if top % 4 == 3:                                          # now and then the widest one, so that it never cuts the same for ever
                for d in range(D):
                    score[d] = rad[d] / root[d]
            for d in range(D):
                if score[d] > score[cut]:
                    cut = d
            half, x, y = mid[cut], a[top].copy(), c[top].copy()
            a[top + 1], c[top + 1] = x, y
            c[top, cut], a[top + 1, cut] = half, half
            top += 2
    return 0, stop, regions, found


def pack(shape):
    """What the compiled part needs."""
    c, p = shape.case, shape.case.p
    read = shape.Q @ Z.UNIT
    f = lambda a: np.ascontiguousarray(np.asarray(a, float))
    return dict(k=shape.k, W=f(p["W"]), b=f(p["b"]), Vo=f(p["V"].T), co=f(p["c"]), ro=f(p["r"]).ravel(), do=float(np.ravel(p["d"])[0]), move=f(np.linalg.inv(shape.Q)), read=f(read),
                Ec=f(c.E.T), Er=f((c.E @ read).T), law=f(c.law.T), P2=PAIRS2, P3=PAIRS3)


def round_(shape, seconds, cores=None):
    """One round from every state of the shape. Threads share the cells; each one is proved or cut until it is."""
    c, t0, regions, done = shape.case, time.perf_counter(), 0, 0
    order = np.random.default_rng(0).permutation(len(shape.home))
    cells, fixed = np.ascontiguousarray(c.cells[0][order]), pack(shape)
    given = (c.low, c.wide, shape.side, shape.many, shape.on, np.ascontiguousarray(shape.lo), np.ascontiguousarray(shape.hi), np.ascontiguousarray(Z.UNIT), cells)
    cores, stop = cores or os.cpu_count(), [False]

    def some(rows):
        start, n = rows[0], 0
        while start < rows[1] and not stop[0] and time.perf_counter() - t0 < seconds:
            status, start, r, found = search(start, rows[1], 20000, *given, *fixed.values())
            n += r
            if status:
                stop[0] = True
                return status, start - rows[0], n, found
        return 0 if start == rows[1] else 3, start - rows[0], n, None
    edges = np.linspace(0, len(cells), min(len(cells), 16 * cores) + 1).astype(int)
    wrong = None
    with ThreadPoolExecutor(cores) as pool:
        for f in as_completed([pool.submit(some, r) for r in zip(edges[:-1], edges[1:])]):
            status, n, r, found = f.result()
            regions, done = regions + r, done + n
            if status == 1 and wrong is None:
                wrong = found
    if wrong is not None:
        z, h = wrong[None, :2], wrong[None, 2:4]
        return dict(status="counterexample", where="round", regions=regions, at=dict(z=z.tolist(), e=shape.rest(z, h).tolist(), output=bool(abs(wrong[4]) > EPS * (1 + 1e-6)), start=False))
    return dict(status="certified" if done == len(cells) else "undetermined", where="round", regions=regions, done=done / len(cells))
