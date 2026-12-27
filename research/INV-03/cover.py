"""INV-03 (theory/COMMON.md, section 16): every stream, from balls around states that the network really reaches.
The network and the printed program are one machine (recent.Both). Lists of inputs grow without end, but most lists end near a state already seen: so what is counted is states and not lists.
A ball has its centre at a state reached by exact steps, and one radius t, in one fixed norm. Proved for each ball and each piece of the input: the ball goes inside a ball that is already there (or a new one, with its centre where this one goes), and the two answers are within the limit. When no ball is left to look at, all streams of all lengths are proved (Lean, Cover.lean).
Each step begins again from an exact centre, so doubts do not add up. Directions in which the states move less than t cost nothing, whatever the size of the memory.
The norm is the one that needs fewest balls: it makes the volume of the real states, counted in balls, as small as it can be.
Usage: python cover.py '{"nets": "ask_eval", "first": 0, "last": 1}'    (cloud only)"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import recent
import two


class Jet(two.Range):
    """Quantities near many centres at once: value, first and second derivative in the directions of the ball (scaled, so |d| <= 1) and of the input (the last one, |x| <= 1), and `e`, how far the rest can be. The rest falls with the cube of the radius, and what cancels in the first two orders does cancel here.
    At a corner (relu, and the limits of the program) what moves is a part, between 0 and 1, of what comes in: `sides` says 0 or 1 for each, and what is in between is an average of these."""
    sides, crossed, box, lists = None, [], 1, False

    def __init__(self, v, g, H, e):
        self.v, self.g, self.H, self.e = v, g, H, e

    def __getitem__(self, k):
        return Jet(self.v[k], self.g[k], self.H[k], self.e[k])

    def join(q):
        N, d = max(r.v.shape[-1] for r in q), q[0].g.shape[1]
        return Jet(*[np.concatenate(p) for p in zip(*[(r.v, r.g, r.H, r.e) for r in q])])

    def sizes(self):
        """The most that the first order moves it, and the second."""
        g, H, n = self.g, self.H, self.g.shape[1] - Jet.box
        square = lambda v, axis: np.sqrt((v * v).sum(axis))
        return square(g[:, :n], 1) + abs(g[:, n:]).sum(1), square(H[:, :n, :n], (1, 2)) / 2 + square(H[:, :n, n:], 1).sum(1) + abs(H[:, n:, n:]).sum((1, 2)) / 2

    def __rmatmul__(self, W):
        t = lambda M, v: np.tensordot(M, v, (1, 0))
        return Jet(t(W, self.v), t(W, self.g), t(W, self.H), t(abs(W), self.e))

    def __neg__(self):
        return Jet(-self.v, -self.g, -self.H, self.e)

    def __add__(self, o):
        if isinstance(o, Jet):
            return Jet(self.v + o.v, self.g + o.g, self.H + o.H, self.e + o.e)
        v = self.v + o
        return Jet(v, *(np.broadcast_to(q, (len(v), *q.shape[1:])) for q in (self.g, self.H, self.e)))
    __radd__ = __add__

    def __mul__(self, o):
        if not isinstance(o, Jet):
            o = np.asarray(o, float)
            up = lambda k: o.reshape(o.shape[0], *[1] * k, *o.shape[1:]) if o.ndim > 1 else o
            return Jet(self.v * o, self.g * up(1), self.H * up(2), self.e * abs(o))
        a, b, (L, K), (M, Q) = self, o, self.sizes(), o.sizes()
        one, both = lambda q: q[:, None], lambda q: q[:, None, None]
        cross = a.g[:, :, None] * b.g[:, None]
        return Jet(a.v * b.v, one(a.v) * b.g + one(b.v) * a.g, both(a.v) * b.H + both(b.v) * a.H + cross + cross.swapaxes(1, 2),
                   abs(a.v) * b.e + abs(b.v) * a.e + L * Q + K * M + K * Q + a.e * (M + Q + b.e) + b.e * (L + K))
    __rmul__ = __mul__

    def bent(self, f, f1, f2, f3):
        """A smooth curve, from its value and derivatives in the middle and the most that the third can be."""
        L, K = self.sizes()
        M = L + K + self.e
        return Jet(f, f1[:, None] * self.g, f1[:, None, None] * self.H + f2[:, None, None] * self.g[:, :, None] * self.g[:, None], abs(f1) * self.e + abs(f2) / 2 * (M * M - L * L) + f3 * M ** 3 / 6)

    def inside(self, low, high):
        """The two ends of a curve that grows, where they say more than the slopes."""
        if not Jet.lists:
            return self
        ends = ~(self.e < (high - low) / 2)
        zero = lambda q, k: np.where(ends.reshape(len(ends), *[1] * k, -1), 0., q)
        return Jet(np.where(ends, (low + high) / 2, self.v), zero(self.g, 1), zero(self.H, 2), np.where(ends, (high - low) / 2, self.e))

    def corner(self, value, inside, outside):
        """`inside`: all of it where the slope is 1; `outside`: all where it is 0."""
        f, cross = value(self.v), ~(inside | outside)
        if Jet.lists:                                                 # the value itself is needed: a line, and how far the corner is from it
            L = self.far()
            low, high = self.v - L, self.v + L
            mid, half = (value(low) + value(high)) / 2, (value(high) - value(low)) / 2
            flat = np.where(cross, 0., 1. * inside)                   # between the two ends, or the line of the middle, if that is nearer
            line = np.where(cross, 1., 0.) * (value(self.v) == self.v)
            miss = np.maximum(abs(value(low) - low), abs(value(high) - high)) / 2
            keep = (line > 0) & (miss + self.e < half)
            sign = np.where(abs(value(low) - low) > abs(value(high) - high), 1, -1)
            slope = np.where(keep, 1., flat)
            both = (value(low) != low) & (value(high) != high)
            miss = np.where(both, 2 * miss, miss)
            return Jet(np.where(cross, np.where(keep, np.where(both, self.v, self.v + sign * miss), mid), f), slope[:, None] * self.g, slope[:, None, None] * self.H, np.where(cross, np.where(keep, miss + self.e, half), slope * self.e))
        L = np.where(cross, self.far(), 0)
        small = cross & ((-L).argsort(0, kind="stable").argsort(0) >= 6)       # with many corners at once, the ones that matter least are half of what comes in, more or less the other half
        cross = cross & ~small
        Jet.crossed.append(cross)
        side = 1. * inside + .5 * (cross | small)
        if Jet.sides is not None:
            side, Jet.sides = np.where(cross, Jet.sides[:len(f)], side), Jet.sides[len(f):]
        return Jet(f, side[:, None] * self.g, side[:, None, None] * self.H, side * self.e + small * L / 2)

    def far(self):
        L, K = self.sizes()
        return L + K + self.e

    def curve(self, name):
        v = self.v
        if name == "softmax":
            q = self + (-v.max(0))
            p = np.exp(q.v)
            p = q.bent(p, p, p, p * np.exp(q.far()))
            total = np.ones((1, len(v))) @ p
            s, low = total.v, total.v - total.far()
            low = np.where(low > 0, low, np.nan)
            return p * total.bent(1 / s, -1 / s ** 2, 2 / s ** 3, 6 / low ** 4)
        if name == "relu":
            far = self.far()
            return self.corner(lambda q: np.maximum(q, 0), v - far >= 0, v + far <= 0)
        if name == "tanh":
            f = np.tanh(v)
            d = 1 - f * f
            return self.bent(f, d, -2 * f * d, 2.).inside(np.tanh(v - self.far()), np.tanh(v + self.far()))
        f = 1 / (1 + np.exp(-v))
        d = f * (1 - f)
        far = self.far()
        return self.bent(f, d, d * (1 - 2 * f), .125).inside(1 / (1 + np.exp(far - v)), 1 / (1 + np.exp(-v - far)))


def clip(v, top=1.5, old=recent.clip):
    if not isinstance(v, Jet):
        return old(v, top)
    far = v.far()
    return v.corner(lambda q: np.clip(q, -top, top), abs(v.v) + far <= top, abs(v.v) - far >= top)


two.Range, recent.clip = Jet, clip        # the steps of two.py ask for this name


def reach(U):
    """The most that U can move, in length: first order, second and rest; without and with the input."""
    G, H, n = U.g.transpose(2, 0, 1), U.H.transpose(3, 0, 1, 2), U.g.shape[1] - 1
    N, r = G.shape[:2]
    top = lambda M: np.sqrt(np.maximum(np.linalg.eigvalsh(M @ M.swapaxes(1, 2))[:, -1], 0))
    still = top(G[:, :, :n]) + top(H[:, :, :n, :n].reshape(N, r, -1)) / 2 + np.linalg.norm(U.e, axis=0)
    return still, np.linalg.norm(G[:, :, n], axis=1) + top(H[:, :, :n, n]) + np.linalg.norm(H[:, :, n, n], axis=1) / 2


def real(both, many=1500, long=60, seed=0):
    rng = np.random.default_rng(seed)
    x = np.where(rng.random((long, many)) < .3, rng.choice([-1., 1.], (long, many)), rng.uniform(-1, 1, (long, many)))
    S, keep, out = np.repeat(both.start[:, None], many, 1), rng.integers(0, long, many), np.zeros((len(both.start), many))
    for t in range(long):
        out[:, keep == t] = S[:, keep == t]
        S = both.step(S, x[t:t + 1])
    return out, x[0]


class Norm:
    """Coordinates U = P S that need fewest balls, and the radius. It learns from real states, from points inside balls around them, and from the places where a cover failed. Torch, only to propose."""

    def __init__(self, both, margin):
        self.b, self.margin, self.power, (self.S, self.x) = both, margin, 40, real(both)
        self.C, self.P = np.cov(self.S), np.diag(1 / (self.S.std(1) + 1e-2 * self.S.std(1).max()))
        self.more = self.S[:, :0], self.x[:0]
        self.rng = np.random.default_rng(5)

    def around(self, S, x, t, wide=1.):
        d = self.rng.normal(size=S.shape)
        d *= t * self.rng.random(S.shape[1]) ** .3 / np.linalg.norm(d, axis=0)
        return S + np.linalg.inv(self.P) @ d, np.clip(x + wide * self.rng.uniform(-1, 1, len(x)), -1, 1)

    def learn(self, part, rounds):
        import torch
        torch.set_num_threads(1)
        n, e, T = len(self.S), 1e-6, lambda v: torch.tensor(np.asarray(v))
        C = T(self.C + 1e-12 * np.eye(n))
        P, best = T(self.P).requires_grad_(), (np.inf, None)
        o = torch.optim.Adam([P], 2e-2)
        for i in range(rounds):
            if i % 75 == 0:
                best = np.inf, None
                with torch.no_grad():
                    self.P = P.detach().numpy().copy()
                g = getattr(self, "g", None) or 1.
                S, x = self.around(self.S, self.x, part * self.margin / g if i or hasattr(self, "g") else 0., 2.)
                S, x = np.hstack([self.S, S, self.more[0]]), np.concatenate([self.x, x, self.more[1]])[None]
                slope = lambda f: np.stack([(f(S + e * np.eye(n)[:, [j]]) - f(S - e * np.eye(n)[:, [j]])) / 2 / e for j in range(n)], 1)
                J, G = T(slope(lambda s: self.b.step(s, x)).transpose(2, 0, 1)), T(slope(lambda s: self.b.apart(s, x))[0].T)
            Q = torch.linalg.inv(P)
            s, g = torch.linalg.matrix_norm(P @ J @ Q, 2), (G @ Q).norm(dim=1).max()
            A, top = (s ** self.power).mean().pow(1 / self.power), float(s.max().detach())
            size = lambda a: torch.logdet(torch.eye(n, dtype=torch.double) + P @ C @ P.T / ((1 - a) / 2 * part * self.margin / g) ** 2) / 2
            self.g = float(g.detach())
            if float(A.detach()) < .98:
                now = float(size(A).detach())
                if now < best[0]:
                    best = now, P.detach().numpy().copy(), top, self.g
            loss = size(A) if float(A) < .95 else 100 * A.log()
            o.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([P], 1.)
            o.step()
        if best[1] is None:
            return None
        self.P, self.g = best[1], best[3]
        return dict(shrinks=round(best[2], 3), expected=round(best[0] / np.log(10), 1), t=float(part * self.margin / best[3]))

    def failed(self, S, x, t):
        S, x = self.around(np.repeat(S[:, None], 60, 1), np.full(60, x), t, .02)
        self.more = np.hstack([self.more[0], S]), np.concatenate([self.more[1], x])


def look(both, P, Q, c, r, a, h):
    """The balls with centres c and radii r, and a piece of the input: the answers' distance at the centre and in all of it, where the centre goes, and how far the rest can be from there, without and with the input."""
    n, N = len(P), len(a)
    g, gx = np.zeros((n, n + 1, N)), np.zeros((1, n + 1, N))
    g[:, :n], gx[:, n] = Q[:, :, None] * r, h
    S, X = [Jet(v, q, np.zeros((len(v), n + 1, n + 1, N)), np.zeros((len(v), N))) for v, q in ((Q @ c, g), (a[None], gx))]
    d, Jet.crossed = both.apart(S, X), []
    U = P @ both.step(S, X)
    still, moved = reach(U)
    cross = np.concatenate(Jet.crossed) if Jet.crossed else np.zeros((0, N), bool)
    order, many = cross.cumsum(0) - 1, cross.sum(0)
    for few in range(1, many.max(initial=0) + 1):
        k = np.where(many == few)[0]
        if len(k):
            part, still[k], moved[k] = lambda R: Jet(R.v[:, k], R.g[:, :, k], R.H[:, :, :, k], R.e[:, k]), 0., 0.
            for bits in itertools.product((0., 1.), repeat=few):                        # each side of the corners that this ball crosses
                Jet.sides = np.array(bits)[np.maximum(order[:, k], 0)]
                q, w = reach(P @ both.step(part(S), part(X)))
                still[k], moved[k] = np.maximum(still[k], q), np.maximum(moved[k], w)
            Jet.sides = None
    safe = lambda q: np.where(np.isfinite(q), q, np.inf) * (1 + 1e-9) + 1e-12
    return abs(d.v[0]), safe(abs(d.v[0]) + d.far()[0]), U.v.T, safe(still), safe(moved)


def cover(both, P, t, limit=.15, seconds=300., batch=1024, most=8_000_000, pieces=8):
    """Balls of at most radius t. One that fails is made smaller, and what went into it looks for another place: so the machine may stretch distances in some places, if it has shrunk them before."""
    t0, Q, n = time.time(), np.linalg.inv(P), len(P)
    centres, radius, count, waiting, looks, worst = np.zeros((4096, n)), np.full(4096, float(t)), 1, 0, 0, 0.
    centres[0], broken = P @ both.start, np.full(4096, np.inf)               # broken: the radius with which it failed
    trees, a0 = [(cKDTree(centres[:1]), 0)], (np.arange(pieces) + .5) * 2 / pieces - 1
    todo, went, fallen, lost = [], [], set(), None                           # went: (ball, piece of the input) and the ball where it goes
    said = lambda ok, why="", **k: dict(proved=ok, why=why, balls=count, left=count - waiting + sum(len(q[0]) for q in todo) // pieces, looks=looks, distance=round(worst, 5), smaller=int((radius[:count] < .99 * t).sum()), least=round(float(radius[:count].min()), 5), seconds=round(time.time() - t0, 1)) | k

    def most_there(y):
        """The largest radius with hope: a ball that has a failed one inside fails too."""
        if lost is None:
            return np.full(len(y), float(t))
        far, k = lost[0].query(y, k=min(4, lost[0].n))
        return np.minimum(t, .98 * (far + lost[1][k]).reshape(len(y), -1).min(1))

    while True:
        if not todo and waiting < count:
            new = np.arange(waiting, min(count, waiting + batch // pieces))
            waiting = new[-1] + 1
            todo.append((np.repeat(new, pieces), np.tile(a0, len(new)), np.full(len(new) * pieces, 1 / pieces)))
        if not todo:
            if not fallen:
                return said(True)
            G = [np.concatenate(q) for q in zip(*went)]
            again = np.isin(G[3], np.fromiter(fallen, int))
            went, fallen = [tuple(q[~again] for q in G)], set()
            G = [q[again] for q in G[:3]]
            todo = [tuple(q[j:j + batch] for q in G) for j in range(0, len(G[0]), batch)]
            if not todo:
                return said(True)
        i, a, h = todo.pop()
        looks += len(i)
        at, far, y, still, moved = look(both, P, Q, centres[i].T, radius[i], a, h)
        if at.max() > limit:
            return said(False, "answers", at=round(float(at.max()), 4), where=(Q @ centres[i[at.argmax()]], a[at.argmax()]))
        top, need = most_there(y), still + moved
        cut = (moved > .6 * (top - still)) | (far > limit)
        fails = (still >= .97 * top) | (far > limit) & (h < 1 / 64) | cut & (h < 1e-4)
        cut &= ~fails
        if cut.any():
            todo.append((np.repeat(i[cut], 2), (a[cut][:, None] + h[cut][:, None] * np.array([-.5, .5])).ravel(), np.repeat(h[cut] / 2, 2)))
        if fails.any():                                                      # the ball is too large for this place
            who, first = np.unique(i[fails], return_index=True)
            part = np.where(far > limit, .7, np.clip(.9 * top / still, .3, .9))[fails]
            less = np.ones(count)
            np.minimum.at(less, i[fails], part)
            broken[who] = radius[who]
            radius[who] *= less[who]
            if radius[who].min() < 1e-3 * t:
                j = who[radius[who].argmin()]
                return said(False, "does not shrink", where=(Q @ centres[j], a[i == j][0]))
            fallen |= set(who.tolist())
            todo.append((i[fails], a[fails], h[fails]))
            k = np.where(np.isfinite(broken[:count]))[0]
            lost = cKDTree(centres[k]), broken[k]
        ok = np.where(~cut & ~fails)[0]
        if len(ok):
            worst = max(worst, float(far[ok].max()))
            y, need, top, i, a, h, to = y[ok], need[ok], top[ok], i[ok], a[ok], h[ok], np.full(len(ok), -1)
            for tree, low in trees:
                k = np.where(to < 0)[0]
                if len(k):
                    d, j = tree.query(y[k], k=min(3, tree.n), distance_upper_bound=float((t - need[k]).max()))
                    d, j = d.reshape(len(k), -1), j.reshape(len(k), -1)
                    fits = np.isfinite(d)
                    fits[fits] = (d <= radius[np.minimum(low + j, count - 1)] - need[k][:, None])[fits]
                    some = fits.any(1)
                    to[k[some]] = low + j[some, fits[some].argmax(1)]
            old, k = count, np.where(to < 0)[0]
            while len(k):
                if count == len(centres):
                    centres, radius, broken = np.vstack([centres, np.zeros_like(centres)]), np.append(radius, np.full(count, float(t))), np.append(broken, np.full(count, np.inf))
                centres[count], radius[count] = y[k[0]], top[k[0]]
                near = ((y[k] - y[k[0]]) ** 2).sum(1) <= np.maximum(radius[count] - need[k], 0) ** 2
                near[0] = True
                to[k[near]] = count
                count, k = count + 1, k[~near]
            went.append((i, a, h, to))
            if count > old:                                                   # trees of growing size: each centre is moved to a new one only a few times
                low = old
                while trees and trees[-1][0].n < 2 * (count - low):
                    low = trees.pop()[1]
                trees.append((cKDTree(centres[low:count]), low))
        if time.time() - t0 > seconds or count > most:
            return said(False, "time")


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    found = {(r["kind"], tuple(r["seed"]), r["modes"]): r for r in json.loads((where / f"{job.get('found', 'ask_eval_found')}.json").read_text(encoding="utf8"))}
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        f, t0 = found[r["kind"], tuple(r["seed"]), 1], time.time()
        both, margin = recent.Both(r, f["program"]), .15 - f["worst"]
        said = dict(kind=r["kind"], law=r["seed"][1], state=len(both.start), sampled=f["worst"])
        if margin <= 0:
            print(json.dumps(said | dict(proved=False, why="the program is not near")), flush=True)
            continue
        N, rounds = Norm(both, margin), 900
        N.power = job.get("power", 40)
        for part, tries in itertools.product(job.get("parts", [.6, .3, .1, .03]), range(job.get("tries", 6))):
            shape = N.learn(part, rounds)
            rounds = 300
            if shape is None:
                now = said | dict(part=part, proved=False, why="no norm in which it shrinks", seconds=round(time.time() - t0))
            else:
                now = said | dict(part=part, tries=tries) | shape | cover(both, N.P, shape["t"], seconds=job.get("seconds", 200)) | dict(all_seconds=round(time.time() - t0))
                where = now.pop("where", None)
                if where is not None:
                    N.failed(*where, shape["t"])
            print(json.dumps(now, default=float), flush=True)
            if now["proved"] or time.time() - t0 > job.get("all_seconds", 900):
                break
