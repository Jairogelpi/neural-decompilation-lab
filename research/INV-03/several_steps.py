"""INV-03, step 0 again: the box has to come back after k steps, and not after one (claim 4 of README.md).
Usage: modal run research/INV-02/modal_exploratory.py --what several_steps_dev | several_steps

Two boxes. B, around the data: k steps from B end in B. C, larger: it holds every state visited between. The relation of one step is proved in C."""
import time

import numpy as np

import one_step as O

STEPS, LIMIT = (1, 2, 4, 8), 1500.                                    # numbers of steps to try; seconds for a program, all included
CASES = ("true", "near", "rare", "wrong reading", "trap")
grid = lambda sizes, seeds: [(t, n, s, c) for t in O.TASKS[:2] for n in sizes for s in seeds for c in CASES if n > 1 or c in CASES[:3]]
DEV = [(t, n, s, c) for t, n, s, c in grid((4, 16), (0, 1, 2)) if c == "true" or s == 0]          # the networks of one_step_why.py
NEW = grid((1, 4, 16), (101, 102))
WHY = [j for j in DEV + NEW if j[3] == "true" and j[1] > 1]           # after the test: the same true programs without the coordinates "alone"


def then(p, q):
    """q(p(x))"""
    W, b = p[-1]
    return p[:-1] + O.before(W, b, q)


def unroll(net, n, m, k):
    """The state after k steps. Inputs: the state and the k inputs, in order."""
    whole = None
    for j in range(k):
        left = (k - j) * m                                            # inputs still to be read
        pick = np.zeros((n + left, n + m)); pick[:n + m] = np.eye(n + m)
        one = O.before(pick, np.zeros(n + m), net)
        if left > m:                                                  # those of later steps go through
            keep = np.zeros((n + left, left - m)); keep[n + m:] = np.eye(left - m)
            one = O.beside(one, [(keep, np.zeros(left - m))])
        whole = one if whole is None else then(whole, one)
    return whole


def read_state(net, start, p, task, rng):
    """An affine reading of the state. The sequences of a task that fades visit few states, so it also has to agree with the program after a step from others."""
    H, s = O.play(net, start, p, task, rng)
    one = lambda A: np.column_stack([A, np.ones(len(A))])
    first = fit = np.linalg.lstsq(one(H), s, rcond=None)[0]
    M = next(frames(H, fit[:-1], net, task, rng))[1]                  # states all over the box where the proof will be: in the sequences the coordinates move together
    Z = H @ M
    far = ((Z.max(0) + Z.min(0)) / 2 + rng.uniform(-1.25, 1.25, (6000, len(M))) * np.ptp(Z, 0) / 2) @ np.linalg.inv(M)
    far = far[abs(one(far) @ fit) <= 1.25 * abs(s).max()]             # outside the values seen the network may do something else
    x = O.draw(task, len(far), rng)
    after = O.out(net, np.hstack([far, x]))
    for _ in range(5):                                                # Gauss-Newton: the program is made straight around the present reading
        q = one(far) @ fit
        value = O.step(p, np.column_stack([q, x]))
        slope = O.step(p, np.column_stack([q + 1e-3, x])) / 1e-3 - value / 1e-3
        fit = np.linalg.lstsq(np.vstack([one(H), one(after) - slope[:, None] * one(far)]), np.concatenate([s, value - slope * q]), rcond=None)[0]
    return H, fit[:-1], fit[-1]


def frames(H, w, net, task, rng):
    """First the coordinates that the weights give: directions of the state that depend on one hidden unit only. Then those of one_step.py."""
    V, n = net[-1][0], len(w)
    K = np.linalg.pinv(V)
    alone = [i for i in range(len(V)) if abs(V @ K[:, i] - np.eye(len(V))[i]).max() < 1e-6]
    pick = [w / np.linalg.norm(w)]
    for i in alone:
        c = K[:, i] / np.linalg.norm(K[:, i])
        if len(pick) < n and np.linalg.svd(np.array(pick + [c]))[1][-1] > 1e-3:
            pick.append(c)
    if len(pick) == n:
        yield "alone", np.column_stack([w] + pick[1:])
    yield from O.frames(H, w, net, task, rng)


def reach(net, lo, hi, rng, tries=20):
    """How far each output can go in the box, from below: from random points, jump to the corner that the slope points to. The proof comes after."""
    m = net[-1][0].shape[1]
    sign = np.tile(np.repeat([1., -1.], m), tries)
    which = np.tile(np.arange(m), 2 * tries)
    x, best = rng.uniform(lo, hi, (len(sign), len(lo))), np.zeros(m)
    for _ in range(8):
        on, y = [], x
        for W, b in net[:-1]:
            y = y @ W + b
            on.append(y > 0)
            y = np.maximum(y, 0)
        y = y @ net[-1][0] + net[-1][1]
        np.maximum.at(best, which, abs(y[np.arange(len(y)), which]))
        g = net[-1][0].T[which] * sign[:, None]
        for (W, _), a in zip(net[-2::-1], on[::-1]):
            g = (g * a) @ W.T
        x = np.where(g > 0, hi, lo)
    return best


def check(net, start, read, p, task, rng, tilt=None, reading=None, d=0., eta=O.ETA):
    """The output of the network is h @ read + d, and that of the program is s. `reading` skips the search of the reading, for the tests."""
    t0 = time.perf_counter()
    H, w, v = read_state(net, start, p, task, rng)
    if reading is not None:
        w, v = reading
    if tilt is not None:
        w = w + tilt
    n, m = len(w), len(O.INPUTS[task][0][0])
    (low, high), = O.INPUTS[task]
    tried = []
    for k in STEPS:
        path = [unroll(net, n, m, j) for j in range(1, k + 1)]
        for name, M in frames(H, w, net, task, rng):
            off = np.concatenate([[v], np.zeros(n - 1)])
            Z = H @ M + off
            mid, r, back = (Z.max(0) + Z.min(0)) / 2, np.maximum(np.ptp(Z, 0) / 2, 1e-3) * 1.25, np.linalg.inv(M)

            def seen(j):                                              # the state after j steps, in units of B
                W = np.zeros((n + j * m,) * 2); W[:n, :n] = r[:, None] * back; W[n:, n:] = np.eye(j * m)
                return O.after(O.before(W, np.concatenate([(mid - off) @ back, np.zeros(j * m)]), path[j - 1]), M / r, (off - mid) / r)

            sides = lambda j: (np.concatenate([-np.ones(n)] + [low] * j), np.concatenate([np.ones(n)] + [high] * j))
            small = r.copy()
            for _ in range(40):                                       # grow B until k steps bring it back, as far as can be seen
                last = reach(seen(k), *sides(k), rng)
                if (last <= .97).all() or (r > 30 * small).any():
                    break
                r = np.where(last > .97, r * np.maximum(last, 1) * 1.04, r)
            far = [reach(seen(j), *sides(j), rng) for j in range(1, k)] + [last]
            if (last > .97).any() or not (abs((np.outer([-1., 1.], start) @ M + off - mid) / r) <= 1).all():
                continue
            # start: s from -1 to 1, the reading of s·start; output: straight in the state, so its largest value in a box is exact
            begin = float(abs(w @ start - 1) + abs(v))
            gap = lambda size: float(abs((mid - off) @ back @ (read - w) + d - v) + abs((size * r) @ back @ (read - w)))
            row = dict(steps=k, frame=name, start=begin)
            tried.append(row)
            C = np.maximum(1, 1.5 * np.max(far[:-1] + [np.zeros(n)], 0))    # guess of C; the verifier has to accept it
            C[0] = max(1, 1.1 * max([q[0] for q in far[:-1]] + [0]))

            # the relation first, because it is one question and refutes false programs
            W = np.zeros((n + m,) * 2); W[:n, :n] = (C * r)[:, None] * back; W[n:, n:] = np.eye(m)
            reading = O.after(O.before(W, np.concatenate([(mid - off) @ back, np.zeros(m)]), net), w[:, None], np.array([v]))
            state = ("+", float(mid[0]), ("*", float(C[0] * r[0]), O.S))
            row["relation"] = O.ask(reading, O.put(O.shift(p[0], n - 1), state), [(np.concatenate([-np.ones(n), low]), np.concatenate([np.ones(n), high]))], eta)["status"]
            row["largest_side"], row["output"] = float(C.max()), gap(C)
            if row["relation"] != "certified" or max(row["start"], row["output"]) > eta:
                continue
            row["box"] = "certified"
            for j in range(k, 0, -1):
                whole, box = seen(j), [sides(j)]
                for i in range(n):
                    if time.perf_counter() - t0 > LIMIT:
                        row["box"] = "no time"
                    else:
                        row["box"] = O.ask(O.after(whole, np.eye(n)[:, i:i + 1], np.zeros(1)), 0., box, 1. if j == k else float(C[i]))["status"]
                    if row["box"] != "certified":
                        row["stopped_at"] = [j, i]
                        break
                if row["box"] != "certified":
                    break
            if row["box"] == "certified":
                return dict(every_length=True, tried=tried, proof=dict(M=M.tolist(), mid=mid.tolist(), r=r.tolist(), C=C.tolist(), v=float(v)))
            if time.perf_counter() - t0 > LIMIT:
                return dict(every_length=False, tried=tried)
    return dict(every_length=False, tried=tried)


def run(job):
    task, n, seed, case = job
    t0 = time.perf_counter()
    trap = case == "trap"
    kind = O.TASKS.index(task)
    net, start, read = O.network(task, n, trap, np.random.default_rng([kind, n, 0, 803] if seed == 0 and not trap else [kind, n, seed, 804 + trap]))
    p = O.programs(task)[case if case in ("near", "rare") else "true"]
    tilt = .3 * np.linalg.norm(read) * np.linalg.svd(read[:, None])[0][:, 1] if case == "wrong reading" else None
    H, s = O.play(net, start, p, task, np.random.default_rng(1), 300, 31)
    w = read_state(net, start, p, task, np.random.default_rng(3))[1]
    return dict(task=task, units=n, seed=seed, case=case, error_30=float(abs(H @ read - s).max()), reading_off=float(np.linalg.norm(w - read) / np.linalg.norm(read))) | check(net, start, read, p, task, np.random.default_rng(2), tilt) | dict(seconds=time.perf_counter() - t0)


def without_alone(job):
    global frames
    frames = O.frames
    return run(job)


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['units']:2d} seed {r['seed']:3d} {r['case']:13s} | every length {str(r['every_length']):5s} | {r['seconds']:5.0f} s | reading off {r['reading_off']:.1e} | " + "; ".join(f"{q['steps']} {q['frame']} rel {q['relation'][:7]} start {q['start']:.0e} out {q['output']:.0e} box {q.get('box', '-')[:7]} {q.get('stopped_at', '')} C {q['largest_side']:.1f}" for q in r["tried"][:1] + r["tried"][1:][-2:]))
    for n in sorted({r["units"] for r in rows}):
        good, bad = ([r["every_length"] for r in rows if r["units"] == n and (r["case"] == "true") == w] for w in (True, False))
        print(f"{n} units: true certified {sum(good)} of {len(good)}; false certified {sum(bad)} of {len(bad)}")
