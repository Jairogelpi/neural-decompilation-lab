"""The cells where the network can go, and only those (SHARP.md, section 17).

Same states, axes and bounds as carve.py, from the other side: it begins at the real start and adds every cell where a step can go. If no more are added and no output can go out of the limit, the cells are a relation that is kept and has the start: the program is proved for every length.
With the same cells and the same steps it proves the same as taking away. What changes is the price: a cell where the network cannot go costs nothing, so the cells can be much smaller."""
import copy
import json
import time

import numpy as np
from numba import njit, prange

import carve as A

F, U, V, S, B, Z = A.F, A.U, A.V, A.S, A.B, A.Z
LEVELS = ((1, 64), (2, 128), (4, 128), (4, 256))                              # in how many parts each cell of z is divided, and cells of the rest a side


@njit(error_model="numpy")
def spread(a, c, depth, seen, on, again, low, wide, half, step, deep, cap, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """Marks every cell where the states of the box a[0], c[0] can go in one step. 0: done. 1: an output can go out of the limit. 2: a rest can go out of the grid. 3: too many regions."""
    centre, radius, blame, nzc, rz, bz = np.zeros(3), np.zeros(3), np.zeros((5, 3)), np.zeros(2), np.zeros(2), np.zeros((5, 2))
    mid, rad, nz, nr, g = np.zeros(5), np.zeros(5), seen.shape[0], seen.shape[2], np.zeros(8, np.int64)
    top, regions, depth[0] = 1, 0, 0
    while top:
        top -= 1
        regions += 1
        if regions > cap:
            return 3
        for d in range(5):
            mid[d], rad[d] = (a[top, d] + c[top, d]) / 2, (c[top, d] - a[top, d]) / 2 * (1 + 1e-9)
        F.bound(mid, rad, 1, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3, centre, radius, blame, nzc, rz, bz)
        near, inside, small = abs(centre[2]) + radius[2] <= 1, True, True     # so written, a number that is not one is not good
        for d in range(2):
            p, q = max(np.floor((nzc[d] - rz[d] - low[d]) / wide[d]), 0.), min(np.floor((nzc[d] + rz[d] - low[d]) / wide[d]), nz - 1.)      # the next z is in the region, that is proved closed apart
            u, v = np.floor((centre[d] - radius[d] + half[d]) / step[d]), np.floor((centre[d] + radius[d] + half[d]) / step[d])
            if not (p <= q and u >= 0 and v < nr):
                inside = False
            else:
                g[2 * d], g[2 * d + 1], g[4 + 2 * d], g[5 + 2 * d] = int(p), int(q), int(u), int(v)
            small = small and rz[d] <= wide[d] / 2 and radius[d] <= step[d] / 2
        last = depth[top] >= deep
        if near and inside:
            new, some = False, False
            for p in range(g[0], g[1] + 1):
                for q in range(g[2], g[3] + 1):
                    if on[p, q]:
                        some = True
                        for u in range(g[4], g[5] + 1):
                            for v in range(g[6], g[7] + 1):
                                if not seen[p, q, u, v]:
                                    new = True
                                    break
                            if new:
                                break
                    if new:
                        break
                if new:
                    break
            if some and not new:                                              # nothing would be added: it needs not be divided
                continue
            if some and (small or last):
                for p in range(g[0], g[1] + 1):
                    for q in range(g[2], g[3] + 1):
                        if on[p, q]:
                            for u in range(g[4], g[5] + 1):
                                for v in range(g[6], g[7] + 1):
                                    if not seen[p, q, u, v]:
                                        seen[p, q, u, v] = 1
                                        again[p, q] = 1
                continue
        if last:
            return 2 if near else 1
        at, most = 0, -1.
        for d in range(5):
            v = blame[d, 0] / step[0] + blame[d, 1] / step[1] + bz[d, 0] / wide[0] + bz[d, 1] / wide[1] + (0. if near else nr * blame[d, 2])
            if v > most:
                at, most = d, v
        depth[top] += 1
        depth[top + 1] = depth[top]
        for d in range(5):
            a[top + 1, d], c[top + 1, d] = a[top, d], c[top, d]
        c[top, at], a[top + 1, at] = mid[at], mid[at]
        top += 2
    return 0


@njit(parallel=True, error_model="numpy")
def expand(place, seen, on, again, wrong, low, wide, half, step, deep, cap, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3):
    """Every cell that waits in these cells of z, once. seen: 0 no, 1 waits, 2 done. `again` is another table than the one of this round, so that no mark is lost between threads."""
    nr, done = seen.shape[2], 0
    for n in prange(len(place)):
        p, q = place[n]
        a, c, depth, bad = np.zeros((deep + 3, 5)), np.zeros((deep + 3, 5)), np.zeros(deep + 3, np.int64), 0
        for i in range(nr):
            for j in range(nr):
                if seen[p, q, i, j] != 1:
                    continue
                seen[p, q, i, j] = 2
                done += 1
                a[0, 0], a[0, 1], a[0, 2], a[0, 3], a[0, 4] = low[0] + p * wide[0], low[1] + q * wide[1], -1., -half[0] + i * step[0], -half[1] + j * step[1]
                c[0, 0], c[0, 1], c[0, 2], c[0, 3], c[0, 4] = a[0, 0] + wide[0], a[0, 1] + wide[1], 1., a[0, 3] + step[0], a[0, 4] + step[1]
                bad = spread(a, c, depth, seen, on, again, low, wide, half, step, deep, cap, W, b, Vo, co, ro, do, move, read, Ec, Er, law, P2, P3)
                if bad:
                    break
            if bad:
                break
        wrong[n] = bad
    return done


def reach(case, base, parts, nr, seconds=np.inf, deep=14, cap=2 ** 15, say=False, times=1.):
    """A Carve object, as base, with the cells reached in place of those left, and what happened: why is None only if nothing more can be reached and nothing is bad."""
    t0, c = time.perf_counter(), copy.copy(base)
    c.half = base.half * times
    c.wide, c.nz, c.nr, c.on = c.wide / parts, c.nz * parts, nr, np.kron(c.on, np.ones((parts, parts), bool))
    step, grid = 2 * c.half / nr, (c.nz, c.nz, nr, nr)
    seen, again, order = np.zeros(grid, np.uint8), np.zeros(grid[:2], np.uint8), np.random.default_rng(0)
    a, b, depth = np.zeros((deep + 3, 5)), np.zeros((deep + 3, 5)), np.zeros(deep + 3, np.int64)
    a[0, 3:] = b[0, 3:] = (case.p["u"] - U.table_of(np.zeros((1, 2)), case.terms)[0] @ case.E) @ c.Q      # the real start: one point, z = 0, any input
    a[0, 2], b[0, 2] = -1, 1
    how = (c.low, c.wide, c.half, step, deep, cap, *c.fixed)
    bad, rounds, done = spread(a, b, depth, seen, c.on, again, *how), 0, 0
    while not bad and again.any():
        place, again = order.permutation(np.argwhere(again)), np.zeros(grid[:2], np.uint8)
        rounds += 1
        for i in range(0, len(place), 1024):                                  # by parts, to look at the clock
            wrong = np.zeros(len(place[i:i + 1024]), np.int64)
            done += expand(place[i:i + 1024], seen, c.on, again, wrong, *how)
            bad = int(wrong[wrong > 0].min()) if wrong.any() else 0            # an output that goes out says more than a small grid
            if bad or time.perf_counter() - t0 > seconds:
                bad = bad or 4
                break
        if say:
            print(f"   round {rounds}: {done} cells done, {int(again.sum())} cells of z wait, {time.perf_counter() - t0:.0f} s", flush=True)
    assert bad or not (seen == 1).any()                                       # nothing waits: said again without the marks
    seen = (seen == 0).view(np.uint8)
    c.dead = seen
    why = [None, "an output can go out of the limit", "a rest can go out of the grid", "too many regions", "out of time"][bad]
    return c, dict(parts=parts, rest=nr, rounds=rounds, cells=done, part=done / int(c.on.sum()) / nr ** 2, why=why, seconds=time.perf_counter() - t0)


def undecided():
    """The networks neither proved nor refuted in section 12, without the 6 of section 17."""
    left = {(r["held"], r["task"], r["seed"]) for r in json.loads((S.RESULTS / "refute.json").read_text(encoding="utf8")) if not r["proved"] and not r["refuted"]}
    left -= {(False, "variance 0.6", n[1]["seed"]) for n in B.nets()}
    return [n for n in B.X.all_jobs() if (n[0], n[1]["task"], n[1]["seed"]) in left]


def aims(c, case, law, task):
    """What the question of the project asks of a proved program, beside the proof: is it the rule of the task, how short, and does it say what the memory holds?"""
    live, x, true = np.argwhere(c.dead == 0), B.X.starts(4000, 60, np.random.default_rng(8)), V.true_law(task)
    z = np.unique(live[:, 0] * c.nz + live[:, 1])
    m = c.nr // 2                                                             # a rest of zero is the corner of four cells
    zero = (c.dead[:, :, m - 1:m + 1, m - 1:m + 1] == 0).any((2, 3)).ravel()[z]
    rest = (abs(-c.half + (live[:, 2:] + .5) * 2 * c.half / c.nr) + c.half / c.nr) @ abs(np.linalg.inv(c.Q))
    return dict(program=A.C.S.H.words(law), terms=int((law != 0).sum()), true_terms=int((true != 0).sum()), from_true_rule=float(abs(S.H.run_alone(law, x)[1] - S.H.run_alone(true, x)[1]).max()) / U.EPS,
                states=len(z), memory_can_be_replaced=float(zero.mean()), rest_of_memory=float((rest.max(0) / np.ptp(case.h, 0)).max()))


def job(net, level, wrong=False, seconds=np.inf, say=False):
    """As `carve.job`, with the same wrong programs."""
    (held, row, start, r), p, rng, law = net, V.net(net[1]), V.key(net[1], 977), Z.program(net)
    out = dict(task=row["task"], seed=row["seed"], held=held, level=level, wrong=wrong)
    if wrong:
        law, out["distance"] = A.other(p, law, rng, 1)
        if law is None:
            return out | dict(proved=False, why="no wrong program with a region")
    case = Z.Case(p, law, rng)
    parts, nr = LEVELS[level]
    if ((int(case.place.max()) + 1) * parts * nr) ** 2 > 14e9:                # bytes, and it needs them twice
        return out | dict(proved=False, why="too many cells")
    base = A.Carve(case, case.cells, 64, 1.)
    edge = (abs(np.linalg.inv(base.Q) @ np.ravel(p["r"])) * base.half).max() / U.EPS
    for times in max(1., 1 / edge) * 2. ** np.arange(6):                      # the grid goes at least until the output is at the limit; if a rest goes out of it, a larger one
        c, new = reach(case, base, parts, nr, seconds, say=say, times=times)
        if say:
            print(f"   grid x{times:g}: {new['why']}, {new['cells']} cells, {new['seconds']:.0f} s", flush=True)
        if new["why"] != "a rest can go out of the grid":
            break
    out["grid"] = float(times)
    out |= new | dict(proved=new["why"] is None)
    if out["proved"]:                                                         # every real state has to be in it, and no point may leave it
        out["real_states_in"] = float(c.has(case.z, case.h).mean())
        out["left_in_a_step"], out["future"] = c.attack(rng)
        out |= {} if wrong else aims(c, case, law, row["task"])
    print(f"{out['task'][:8]} {out['seed']:5d} level {level} {'wrong, distance %.1f' % out['distance'] if wrong else 'right'} | proved {out['proved']} ({out['why']}) | {out['cells']} cells, {out['part']:.4f} of all, {out['rounds']} rounds | "
          f"real states in it {out.get('real_states_in', 0):.4f}, {out.get('left_in_a_step')} leave, future {out.get('future', 0):.4f} | {out['seconds']:.0f} s", flush=True)
    return out


def main(name="reach", nets=B.nets, seconds=2400., each=600.):
    """Each network from the coarse cells to the fine ones until it is proved, and its wrong program with the cells of the proof, or the finest tried."""
    t0, out, path = time.perf_counter(), [], S.RESULTS / f"{name}.json"
    nets = {(n[0], n[1]["task"], n[1]["seed"]): n for n in nets()}
    tried = {}
    for level in range(len(LEVELS)):
        for seed, net in nets.items():                                        # seed: held, task and number
            if tried.get(seed, (0, False))[1] or time.perf_counter() - t0 > seconds:
                continue
            out.append(job(net, level, seconds=min(each, seconds - time.perf_counter() + t0), say=True))
            tried[seed] = level, out[-1]["proved"]
            path.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
    for seed, (level, _) in tried.items():
        out.append(job(nets[seed], level, True, seconds=each))
        path.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
