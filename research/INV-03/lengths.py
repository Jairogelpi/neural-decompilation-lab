"""INV-03 (theory/UNIVERSAL.md): any network, forgetful or not, as a table of straight functions of all its inputs, for one fixed length. Proved within `eps`.
The box of the inputs is cut in two, by the input that makes most doubt, until the output of the network in each piece is straight enough.
Usage: python lengths.py '{"nets": "series_eval", "longest": 6, "most": 3000000}'"""
import json
import sys
import time

import numba as nb
import numpy as np

import decompile as D
from gates import full, play1, symbols
from tube import EPS, step


@nb.njit(cache=True)
def piece(net, mid, half, weight):
    """The output after all the inputs mid + half e: centre, slopes, the distance to that straight function, and the input to cut."""
    n, m = len(mid), len(net[7])
    cap = n + n * symbols(net)
    h, G, rho, used, score, row = net[7].copy(), np.zeros((m, cap)), np.zeros(m), n, np.zeros(n), np.zeros(cap)
    y, Y, slack = 0., np.zeros(cap), 0.
    for t in range(n):
        used, y, Y, slack = step(net, h, G, rho, used, mid[t], half[t], t, score, weight, row, n, np.zeros(m), np.zeros(0))
    return y, Y[:n].copy(), np.abs(Y[n:]).sum() + slack, int(score.argmax())


@nb.njit(cache=True, parallel=True)
def table(net, n, eps, most, weight):
    """How many pieces the table has, and its largest distance. At most `most` pieces; the last value says if it was enough."""
    first = min(n, 8)                                                    # the newest inputs are cut once at the start: work for the threads
    jobs = 2 ** first
    count, far, ends = np.zeros(jobs, nb.int64), np.zeros(jobs), np.ones(jobs, nb.boolean)
    for job in nb.prange(jobs):
        mid, half = np.zeros((200, n)), np.ones((200, n))
        for i in range(first):
            mid[0, n - 1 - i], half[0, n - 1 - i] = ((job >> i) & 1) - .5, .5
        top = 1
        while top:
            top -= 1
            a, b = mid[top].copy(), half[top].copy()
            _, _, e, g = piece(net, a, b, weight)
            if e <= eps:
                count[job] += 1
                far[job] = max(far[job], e)
                continue
            if count[job] + top > most // jobs or top > 197 or b[g] < 1e-9:
                ends[job] = False
                break
            for side in (-1., 1.):
                mid[top], half[top] = a, b
                mid[top, g] += side * b[g] / 2
                half[top, g] /= 2
                top += 1
    return count.sum(), far.max(), ends.all()


def look_up(net, x, eps, weight):
    """What the table says for one sequence: the same cuts, followed to its piece."""
    n = len(x)
    mid, half = np.where(np.arange(n) >= n - min(n, 8), np.where(x >= 0, .5, -.5), 0.), np.where(np.arange(n) >= n - min(n, 8), .5, 1.)
    while True:
        y, Y, e, g = piece(net, mid, half, weight)
        if e <= eps:
            return y + Y @ ((x - mid) / half)
        half[g] /= 2
        mid[g] += half[g] if x[g] >= mid[g] else -half[g]


def prove(net, n, eps=EPS, most=3000000, tries=2000):
    net = full(net)
    weight, t0 = np.sqrt((net[3] ** 2).sum(0)), time.perf_counter()
    pieces, far, ends = table(net, n, eps, most, weight)
    out = dict(length=n, pieces=int(pieces), proved=bool(ends), distance=float(far), seconds=round(time.perf_counter() - t0, 1))
    if ends:                                                             # the table alone against the network
        x = np.random.default_rng(0).uniform(-1.3, 1.3, (tries, n)).clip(-1, 1)
        h = np.tile(net[7], (tries, 1))
        for t in range(n):
            h = play1(net, h, x[:, t])
        out["seen"] = float(abs(np.array([look_up(net, q, eps, weight) for q in x]) - h @ net[5] - net[6]).max())
    return out


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    for r in json.loads((D.RESULTS / f"{job['nets']}.json").read_text(encoding="utf8")):
        net = tuple(np.array(q) if isinstance(q, list) else q for q in r["net"])
        for n in range(1, job["longest"] + 1):
            out = prove(net, n, most=job["most"])
            print(json.dumps(dict(kind=r["kind"], seed=r["seed"], text=r["text"]) | out), flush=True)
            if not out["proved"]:
                break
