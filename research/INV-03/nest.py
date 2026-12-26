"""INV-03 (theory/UNIVERSAL.md): a table that holds after every past, for any of the four kinds of network.
The nest is a thin set around the memories that the network really has: a function of the last K inputs (straight, and the products of the last four), and a small box for what that leaves. Moving on by one input only shifts the function, so only the box has to shrink.
Proved: n inputs, whatever they are, take the nest into itself, and the network is in it from its first memory on. So it is in the nest for ever.
Then, in each piece of the last k + K inputs, the output is a function of degree 2 of them, within `eps`, from everywhere in the box. That list of pieces is a program that runs without the network, from input k on; before the first input, the inputs count as `blank`.
Usage: python nest.py '{"nets": "series_eval", "seconds": 120}'"""
import json
import sys
import time

import numba as nb
import numpy as np
from scipy.optimize import least_squares, lsq_linear

import decompile as D
from curved import FAR, cause, follow, known_part, rests
from gates import full, limits, play1
from tube import EPS, pasts

K = 16                                                                  # the old inputs that a nest knows
LOOSE = 1.5, 3, np.inf
LARGEST = 500000                                                        # pieces of a program


@nb.njit(cache=True)
def look(net, nests, blank, mid, half, n, eps, tell):
    """One piece. mid, half: n new inputs, K old ones, m places in the box. nests: where the memories are before the inputs; where the network is known to be at every moment; and where they have to be after the inputs.
    tell: is the output a function of the inputs, of degree 2? If not: are the memories in the last nest? Gives the doubt (done at 1), who makes it, and the function."""
    C, As, Ps, Bs, R, loose = nests
    c, B, r = C[0], Bs[0], R[0]
    known, goal = (C[1], As[1], Ps[1], Bs[1], R[1]), (C[2], As[2], Ps[2], Bs[2], R[2])
    m = len(c)
    if len(mid) == n:   # from the first memory of the network
        a, b, act, S = np.append(mid, blank), np.append(half, 0 * blank), n, n
        h, G, rho, y, Y, slack, who = follow(net, net[7], np.zeros((m, 0)), S, a, b, act, n, known, loose)
    else:
        a, b, act, S = mid, half, n + FAR, n + K + m
        h0, G0 = np.zeros(m), np.zeros((m, S + act * (act + 1) // 2))
        known_part(h0, G0, 1., (c, As[0], Ps[0], B, r), mid, half, n, -1, act, S)
        for q in range(m):
            G0[q, n + K:S] = B[q] * r * half[n + K:]
        h, G, rho, y, Y, slack, who = follow(net, h0 + B @ (r * mid[n + K:]), G0, S, mid, half, act, n, known, loose)
    if tell:
        return (np.abs(Y[n + K:S]).sum() + np.abs(Y[S + act * (act + 1) // 2:]).sum() + slack + 1e-9) / eps, cause(Y, who, act, S, n + K, False), y, Y
    v, V, e = rests(h, G, rho, G.shape[1], goal, a, b, n, n - 1, act, S)
    worst, at = 0., 0
    for i in range(m):
        far = (abs(v[i]) + np.abs(V[i]).sum() * (1 + 1e-10) + e[i] + 1e-9 * goal[4][i]) / goal[4][i]
        if far > worst:
            worst, at = far, i
    return worst, cause(V[at], who, act, S, S, True), y, Y


@nb.njit(cache=True)
def cut(net, nests, blank, mid, half, n, eps, tell, score, tries):
    """The direction to cut: of the ones that make most doubt, the one whose two halves are left with least."""
    order = np.argsort(-(score + 1e-9 * half[:len(score)]))
    best, least = order[0], np.inf
    if tries > 1:
        for g in order[:tries]:
            keep, worst = mid[g], 0.
            half[g] /= 2
            for side in (-1., 1.):
                mid[g] = keep + side * half[g]
                worst += look(net, nests, blank, mid, half, n, eps, tell)[0]
            mid[g] = keep
            half[g] *= 2
            if worst < least:
                best, least = g, worst
    return best


@nb.njit(cache=True, parallel=True)
def guess(net, nests, blank, n, eps, tell, start, tries, runs, deep):
    """How many pieces `cover` will need, without doing it: a random point goes down to its piece, and a piece at depth d counts 2^d (Knuth 1975). Gives it, and the part of the points that reach no piece."""
    dims = n if start else n + K + len(nests[0][0])
    size, lost = np.zeros(runs), np.zeros(runs)
    for run in nb.prange(runs):
        np.random.seed(run)
        mid, half = np.zeros(dims), np.ones(dims)
        for d in range(deep + 1):
            doubt, score, _, _ = look(net, nests, blank, mid, half, n, eps, tell)
            if doubt <= 1:
                break
            if d == deep:
                lost[run] = 1
                break
            g = cut(net, nests, blank, mid, half, n, eps, tell, score, tries)
            half[g] /= 2
            mid[g] += half[g] * (1 if np.random.random() < .5 else -1)
        size[run] = 2. ** d
    return size.mean(), lost.mean()


@nb.njit(cache=True, parallel=True)
def level(net, nests, blank, n, eps, tell, tries, mids, halfs):
    """For each piece: -1 if it is done, or what to cut."""
    gs = np.zeros(len(mids), np.int64)
    for i in nb.prange(len(mids)):
        a, b = mids[i].copy(), halfs[i].copy()
        doubt, score, _, _ = look(net, nests, blank, a, b, n, eps, tell)
        gs[i] = -1 if doubt <= 1 else cut(net, nests, blank, a, b, n, eps, tell, score, tries)
    return gs


@nb.njit(cache=True, parallel=True)
def deeper(net, nests, blank, n, eps, tell, tries, most, mids, halfs):
    """Each piece until its end. Gives the pieces, and whether it ended."""
    jobs, dims = mids.shape
    stop, done = np.zeros(1, np.int64), np.zeros(jobs, np.int64)
    for job in nb.prange(jobs):
        mid, half = np.zeros((200, dims)), np.ones((200, dims))
        mid[0], half[0], top = mids[job], halfs[job], 1
        while top and not stop[0]:
            top -= 1
            a, b = mid[top].copy(), half[top].copy()
            doubt, score, _, _ = look(net, nests, blank, a, b, n, eps, tell)
            if doubt <= 1:
                done[job] += 1
                continue
            g = cut(net, nests, blank, a, b, n, eps, tell, score, tries)
            if top > 197 or b[g] < 1 / 1024 or done.sum() > most:
                stop[0] = 1
                break
            for side in (-1., 1.):
                mid[top], half[top] = a, b
                mid[top, g] += side * b[g] / 2
                half[top, g] /= 2
                top += 1
    return done, stop[0] == 0


def cover(net, nests, blank, n, eps, tell, start, tries, most):
    """Cuts until every piece is done, first together and then each thread its part. Gives the pieces, and whether it ended."""
    mids = np.zeros((1, n if start else n + K + len(nests[0][0])))
    halfs, count = np.ones(mids.shape), 0
    while len(mids) < 4096:
        gs = level(net, nests, blank, n, eps, tell, tries, mids, halfs)
        left = np.flatnonzero(gs >= 0)
        count += len(mids) - len(left)
        if not len(left):
            return count, True
        mids, halfs, at = np.repeat(mids[left], 2, 0), np.repeat(halfs[left], 2, 0), (np.arange(2 * len(left)), np.repeat(gs[left], 2))
        halfs[at] /= 2
        mids[at] += np.tile([-1, 1], len(left)) * halfs[at]
        if halfs.min() < 1 / 1024:
            return count, False
    mix = np.random.default_rng(0).permutation(len(mids))                # so that every thread has the same work
    done, ends = deeper(net, nests, blank, n, eps, tell, tries, most, mids[mix], halfs[mix])
    return count + int(done.sum()), bool(ends)


def stack(*nests, loose):
    return tuple(np.array(q) for q in zip(*nests)) + (float(loose),)


def lags(x, t, blank):
    """The last K inputs before moment t, the last first, with the blank before the beginning; and the products of the last four."""
    L = np.hstack([x[:, max(t - K, 0):t][:, ::-1], np.tile(blank, (len(x), 1))])[:, :K]
    i, j = np.triu_indices(FAR)
    return np.hstack([L, L[:, i] * L[:, j]])


def make(net, runs=60000, long=36):
    """The known part of a nest: least squares on real memories. What is left, in its own directions, gives a box that just fits."""
    rng = np.random.default_rng(0)
    x, H = pasts((runs, long), rng), [np.tile(net[7], (runs, 1))]
    for t in range(long):
        H.append(play1(net, H[-1], x[:, t]))
    late = (20, 28, 36)
    X, Y = np.vstack([lags(x, t, np.zeros(K)) for t in late]), np.vstack([H[t] for t in late])
    W = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
    W, c = W[:-1], W[-1]
    none = np.zeros((1, 0))
    blank = least_squares(lambda q: (lags(none, 0, q) @ W + c - net[7])[0], lsq_linear(W[:K].T, net[7] - c, (-.99, .99)).x, bounds=(-1, 1)).x
    left = np.vstack([(H[t] - c - lags(x, t, blank) @ W)[: runs if t > 8 else runs // 6] for t in list(range(9)) + [12, 16, 20, 28, 36]])
    B = np.linalg.eigh(np.atleast_2d(np.cov(left.T)))[1].copy()
    q = left @ B
    lo, hi = q.min(0), q.max(0)
    return (c + B @ ((lo + hi) / 2), W[:K].T.copy(), W[K:].T.copy(), B, (hi - lo) / 2 + 1e-3 * H[-1].std(0).max()), blank


def outside(h, L, box):
    """How far memories are in the box of a nest: over 1 they are out."""
    c, A, P, B, r = box
    return float((abs((h - c - L @ np.hstack([A, P]).T) @ B) / r).max())


def grow(net, box, n, extra, runs=20000, turns=12):
    """A box that n inputs seem to take into itself, with room to spare: each side grows to where the memories go from the corners. None if it does not stop. Only a proposal: the proof does not use how it was found."""
    c, A, P, B, tight = box
    W, r, m = np.hstack([A, P]), extra * tight, len(c)
    for turn in range(turns):
        rng = np.random.default_rng(turn)
        x, e = rng.uniform(-1.5, 1.5, (runs, K + n)).clip(-1, 1), rng.uniform(-1.6, 1.6, (runs, m)).clip(-1, 1)
        x[::3, K:] = x[::3, K:K + 1]
        h = c + lags(x, K, np.zeros(K)) @ W.T + e * r @ B.T
        for t in range(K, K + n):
            h = play1(net, h, x[:, t])
        need = extra * np.maximum(abs((h - c - lags(x, K + n, np.zeros(K)) @ W.T) @ B).max(0), tight)
        if (need <= r * 1.02).all():
            return c, A, P, B, r
        if (need > 1e3 * tight).any():
            return None
        r = np.maximum(need, r * .8)
    return None


@nb.njit(cache=True, parallel=True)
def functions(net, nests, blank, n, eps, mids, halfs):
    """The function of each piece: its doubt, its centre, and the numbers of its inputs and products."""
    act = n + FAR
    S = mids.shape[1]
    out = np.zeros((len(mids), 2 + n + K + act * (act + 1) // 2))
    for i in nb.prange(len(mids)):
        doubt, _, y, Y = look(net, nests, blank, mids[i].copy(), halfs[i].copy(), n, eps, True)
        out[i, 0], out[i, 1] = doubt, y
        out[i, 2:2 + n + K] = Y[:n + K]
        out[i, 2 + n + K:] = Y[S:S + act * (act + 1) // 2]
    return out


def write(net, nests, blank, n, eps, tries):
    """The program: a tree of questions about the inputs, and a function at each end. Nothing in it needs the network. Terms are left out of each function while the proved distance stays under eps."""
    mids = np.zeros((1, n + K + len(net[7])))
    halfs, ids, tree, ends = np.ones(mids.shape), np.zeros(1, int), [], []
    while len(mids):                                                     # tree: for each question the input, where it is cut, and the two next places; an end has input -1 and its function
        gs = level(net, nests, blank, n, eps, True, tries, mids, halfs)
        rows, new = np.zeros((len(mids), 4)), len(tree) + len(mids)
        done, left = np.flatnonzero(gs < 0), np.flatnonzero(gs >= 0)
        if len(done):
            f = functions(net, nests, blank, n, eps, mids[done], halfs[done])
            free, size = eps * (1 - f[:, 0]) * .999, np.abs(f[:, 2:])
            order = np.argsort(size, 1)
            gone = np.cumsum(np.take_along_axis(size, order, 1), 1) <= free[:, None]
            np.put_along_axis(f[:, 2:], order, np.where(gone, 0, np.take_along_axis(f[:, 2:], order, 1)), 1)
            rows[done, 0], rows[done, 1] = -1, len(ends) + np.arange(len(done))
            ends.extend(np.hstack([f[:, 1:], mids[done][:, :n + K], halfs[done][:, :n + K]]))
        first = new + 2 * np.arange(len(left))
        rows[left] = np.column_stack([gs[left], mids[left, gs[left]], first, first + 1])
        tree.extend(rows)
        mids, halfs, at = np.repeat(mids[left], 2, 0), np.repeat(halfs[left], 2, 0), (np.arange(2 * len(left)), np.repeat(gs[left], 2))
        halfs[at] /= 2
        mids[at] += np.tile([-1, 1], len(left)) * halfs[at]
    return dict(n=n, blank=blank, tree=np.array(tree), ends=np.array(ends))


def check(net, nests, program, eps):
    """Is a written program within eps of the network, in all its pieces? The pieces come from its questions only: they cover all the inputs. It does not use how the program was found. Gives the largest proved distance."""
    n, N, tree, ends = program["n"], program["n"] + K, program["tree"], program["ends"]
    mids, halfs, at, far = np.zeros((1, N + len(net[7]))), np.ones((1, N + len(net[7]))), np.zeros(1, int), 0.
    while len(at):
        node = tree[at]
        end = node[:, 0] < 0
        if end.any():
            f, own = ends[node[end, 1].astype(int)], functions(net, nests, program["blank"], n, eps, mids[end], halfs[end])
            if not (np.array_equal(f[:, -2 * N:-N], mids[end][:, :N]) and np.array_equal(f[:, -N:], halfs[end][:, :N])):
                return np.inf
            far = max(far, float((own[:, 0] * eps + np.abs(own[:, 1:] - f[:, :-2 * N]).sum(1)).max()) + 1e-9)
        node, mids, halfs = node[~end], np.repeat(mids[~end], 2, 0), np.repeat(halfs[~end], 2, 0)
        g, side = np.repeat(node[:, 0], 2).astype(int), np.tile([0, 1], len(node))
        row = np.arange(len(g))
        if (np.repeat(node[:, 1], 2) != mids[row, g]).any():
            return np.inf
        halfs[row, g] /= 2
        mids[row, g] += (2 * side - 1) * halfs[row, g]
        at = node[:, 2:].astype(int).ravel()
    return far


def run(program, x):
    """The program alone, on sequences x: its answer after the last input."""
    n, t, N = program["n"], x.shape[1], program["n"] + K
    L = lags(x[:, :t - n], t - n, program["blank"])[:, :K]
    q, at = np.hstack([x[:, t - n:], L]), np.zeros(len(x), int)
    while True:
        node = program["tree"][at]
        g = node[:, 0].astype(int)
        if (g < 0).all():
            break
        at = np.where(g < 0, at, np.where(q[np.arange(len(q)), g] < node[:, 1], node[:, 2], node[:, 3])).astype(int)
    f = program["ends"][node[:, 1].astype(int)]
    e = (q - f[:, -2 * N:-N]) / f[:, -N:]
    i, j = np.triu_indices(n + FAR)
    return f[:, 0] + (f[:, 1:1 + N] * e).sum(1) + (f[:, 1 + N:-2 * N] * np.where(i == j, 2 * e[:, i] ** 2 - 1, e[:, i] * e[:, j])).sum(1)


def text(program):
    """A program of one piece, as a formula. x0 is the last input, x1 the one before."""
    n, f = program["n"], program["ends"][0]
    name = lambda i: f"x{n - 1 - i}" if i < n else f"x{i}"
    i, j = np.triu_indices(n + FAR)
    first, both = f[1:1 + n + K], f[1 + n + K:-2 * (n + K)]
    terms = [f"{f[0] - both[i == j].sum():.3g}"] + [f"{v:+.3g} {name(q)}" for q, v in enumerate(first) if v]
    return " ".join(terms + [f"{2 * v if a == b else v:+.3g} {name(a)}*{name(b)}" for a, b, v in zip(i, j, both) if v])


def replay(net, box, program, runs=3000, long=40):
    """The program alone against the network, on real sequences, from input n on; and whether the real memories stay in the nest."""
    n, x = program["n"], pasts((runs, long), np.random.default_rng(1))
    h, far, out = np.tile(net[7], (runs, 1)), 0., 0.
    for t in range(long + 1):
        out = max(out, outside(h, lags(x, t, program["blank"]), box))
        if t >= n:
            far = max(far, float(abs(run(program, x[:, :t]) - h @ net[5] - net[6]).max()))
        if t < long:
            h = play1(net, h, x[:, t])
    return far, out


def prove(net, seconds=120, eps=EPS, most=20000000, tries=1):
    """A first nest that n inputs take into itself; then smaller ones, each from the one before; then the output. The cost of each way is guessed before, and the cheapest is taken."""
    net, t0, said = full(net), time.perf_counter(), []
    tight, blank = make(net)
    m, top = len(tight[0]), limits(net)
    at = lambda room: tight[:4] + (tight[4] * room,)
    bound = np.zeros(m), np.zeros((m, K)), np.zeros((m, FAR * (FAR + 1) // 2)), np.eye(m), top

    def cheap(ways, runs=300, deep=36):
        """ways: (name, nests, n, tell). The cheapest first."""
        out = []
        for name, nests, n, tell in ways:
            cost, lost = guess(net, nests, blank, n, eps, tell, False, tries, runs, deep)
            out.append((lost > 0, cost, name, nests, n, tell))
        return sorted(out, key=lambda q: q[:2])

    def done(way):
        """The proof of one way, with the first moments of the network."""
        lost, cost, name, nests, n, tell = way
        pieces, ends = 0, False
        if not lost and cost < (LARGEST if tell else most):
            pieces, ends = cover(net, nests, blank, n, eps, tell, False, tries, LARGEST if tell else int(most / 4 + 4 * cost))
            if ends and not tell:
                ends = outside(net[7], lags(np.zeros((1, 0)), 0, blank), [q[2] for q in nests[:5]]) <= 1 and all(cover(net, nests, blank, s, eps, False, True, tries, most)[1] for s in range(1, n))
        said.append((name, n, float(f"{cost:.1e}"), int(pieces), bool(ends), round(time.perf_counter() - t0, 1)))
        print(said[-1], file=sys.stderr, flush=True)
        return ends

    answer = lambda **more: dict(more, said=said, seconds=round(time.perf_counter() - t0, 1))
    ways = [(room, at(room), n) for room in (4., 2.5, 1.8, 1.3) for n in (3, 4, 6)]
    for n in (2, 3, 4, 6, 8):
        for extra in (1.15, 1.4, 2.):
            box = grow(net, tight, n, extra)
            if box:
                ways.append((round(float((box[4] / tight[4]).max()), 2), box, n))
    for way in cheap([(room, stack(box, bound, box, loose=loose), n, False) for loose in ((np.inf, 1) if net[8] else (np.inf,)) for room, box, n in ways])[:3]:
        if done(way):
            room, now = way[2], tuple(q[0] for q in way[3][:5])
            break
    else:
        return answer(proved=False, stay=None)
    for smaller in (2.5, 1.8, 1.3, 1.1):                                      # the network is in the smaller one from input n on, and before by the runs from its first memory
        if smaller < room and time.perf_counter() - t0 < seconds and any(done(way) for way in cheap([(smaller, stack(source, now, at(smaller), loose=loose), n, False) for source in (now, at(smaller)) for loose in LOOSE for n in (2, 3, 4, 6)])[:2]):
            room, now = smaller, now[:4] + (np.minimum(now[4], at(smaller)[4]),)   # it is in both
    for way in cheap([("output", stack(now, now, now, loose=loose), n, True) for loose in LOOSE for n in range(2, 9)])[:2]:
        if done(way):
            program = write(net, way[3], blank, way[4], eps, tries)
            far, out = replay(net, now, program)
            ends, proved = program["ends"], check(net, way[3], program, eps)
            wrong = dict(program, ends=ends.copy())
            wrong["ends"][len(ends) // 2, 0] += 2 * eps                  # false for sure in one piece
            other = dict(program, ends=ends * np.where(np.arange(ends.shape[1]) < ends.shape[1] - 2 * (way[4] + K), -1, 1))
            return answer(proved=proved <= eps, distance=proved, wrong_accepted=[check(net, way[3], q, eps) <= eps for q in (wrong, other)], stay=room, length=way[4], pieces=len(ends), terms=float((ends[:, 1:-2 * (way[4] + K)] != 0).sum(1).mean()), formula=text(program) if len(ends) == 1 else None, seen=far, nest_seen=out)
    return answer(proved=False, stay=room)


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    for r in json.loads((D.RESULTS / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        net = tuple(np.array(q) if isinstance(q, list) else q for q in r["net"])
        print(json.dumps(dict(nets=job["nets"], kind=r["kind"], seed=r["seed"], text=r["text"]) | prove(net, job.get("seconds", 120))), flush=True)
