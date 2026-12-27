"""INV-03 (theory/COMMON.md, section 16): every stream, from the last inputs only. The network and the printed program run together from their real start with k inputs, T(x1..xk). Three facts about finitely many inputs give all streams of any length:
  A  near T(x), s more steps make a distance of at most t smaller: at most A t, with A < 1.
  w  what came before the last k inputs moves the state by at most (1 - A) t after s more steps (and by t after fewer).
  D  at T(x) and anything t near it, the two answers are within the limit; and also from the start, with fewer than k inputs.
Then the real state is always t near T(last k inputs), so D is about every stream (Lean, Recent.lean). Each fact is proved by cutting the space of those inputs, with intervals of values and slopes (two.py, Range). What it costs follows how many inputs are remembered, not how many numbers the network has.
Usage: python recent.py '{"nets": "ask_eval", "first": 0, "last": 1}'    (cloud only)"""
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import enough as E
import two
from two import Range


def read(lines):
    """The program from its text: start, answer, next numbers; without the numbers that never reach the answer. One mode, one word."""
    z0 = {m: float(v) for m, v in re.findall(r"([abc]) = ([-+.\de]+)", lines[0])}
    body = lines[1].split(": ", 1)[1].rsplit("; mode", 1)[0]
    rows = {k.replace("next ", ""): v for k, v in (q.split(" = ") for q in body.split("; "))}

    def formula(s):
        out = []
        for a, rest in re.findall(r"([-+][\d.]+(?:e[-+]?\d+)?)((?: [abcx](?:\^\d)?)*)", s):
            out.append((float(a), {n: int(e or 1) for n, e in re.findall(r"([abcx])(?:\^(\d))?", rest)}))
        return out
    rows = {k: formula(v) for k, v in rows.items()}
    used = {n for _, e in rows["answer"] for n in e} - {"x"}
    while True:
        more = used | {n for u in used for _, e in rows[u] for n in e} - {"x"}
        if more == used:
            break
        used = more
    names = sorted(used)
    return names, np.array([z0[n] for n in names]), rows["answer"], [rows[n] for n in names]


def clip(v, top=1.5):
    if not isinstance(v, Range):
        return np.clip(v, -top, top)
    lo, hi = v.v - v.e, v.v + v.e
    low, high = 1. * ((lo > -top) & (hi < top)), 1. * ((hi > -top) & (lo < top))
    mid, far = ((low + high) / 2)[:, None], ((high - low) / 2)[:, None]
    m = np.clip(v.v, -top, top)
    return Range(m, np.maximum(np.clip(hi, -top, top) - m, m - np.clip(lo, -top, top)), mid * v.g, abs(mid) * v.ge + far * (abs(v.g) + v.ge))


class Both:
    """The network and the program as one machine. State: the memory and then the numbers of the program."""

    def __init__(self, r, lines):
        self.net, first, self.c, self.off, _ = two.opened(r)
        self.names, z0, self.answer, self.next = read(lines)
        self.m, self.start = len(first), np.concatenate([first, z0])

    def formula(self, F, z, x):
        named, total = dict(zip(self.names, [z[i:i + 1] for i in range(len(self.names))])) | {"x": x}, None
        for a, e in F:
            t = None
            for n, k in e.items():
                for _ in range(k):
                    t = named[n] if t is None else t * named[n]
            t = a if t is None else a * t
            total = t if total is None else total + t
        return total

    def step(self, s, x):
        w = np.zeros(1, int)
        h = self.net(s[:self.m], x if isinstance(x, Range) else x[0], w)
        return E.join(h, *[clip(self.formula(F, s[self.m:], x) + 0. * x) for F in self.next])

    def apart(self, s, x):
        h = self.net(s[:self.m], x if isinstance(x, Range) else x[0], np.zeros(1, int))
        return self.c[None] @ h + self.off - self.formula(self.answer, s[self.m:], x)


def cut(f, inputs, target, seconds, more=0, batch=1024):
    """Proves f <= target for all the inputs in [-1, 1]. f(mid, half) gives a bound for each box, how much each input counts in it, and the value at the middle. Boxes that are not enough are cut in the input that counts most."""
    t0, mids, halves, seen, worst = time.time(), [np.zeros((inputs, 1))], [np.ones((inputs, 1))], 0, 0.
    while mids:
        m, h = np.concatenate(mids[-4:], 1), np.concatenate(halves[-4:], 1)
        del mids[-4:], halves[-4:]
        if m.shape[1] > batch:
            mids.append(m[:, batch:]), halves.append(h[:, batch:])
            m, h = m[:, :batch], h[:, :batch]
        bound, count, at = f(m, h)
        seen += m.shape[1]
        if at.max() > target:
            return dict(ok=False, why="false", at=round(float(at.max()), 5), x=m[:, at.argmax()].round(3).tolist(), boxes=seen)
        bad = ~(bound <= target)
        worst = max(worst, float(bound[~bad].max(initial=0)))
        if bad.any():
            m, h, j = m[:, bad], h[:, bad], np.where(np.isfinite(count[:, bad]), count[:, bad], 1e9).argmax(0)
            i = np.arange(m.shape[1])
            half = h.copy()
            half[j, i] /= 2
            for sign in (-1, 1):
                q = m.copy()
                q[j, i] += sign * half[j, i]
                mids.append(q), halves.append(half)
        if time.time() - t0 > seconds:
            return dict(ok=False, why="time", boxes=seen, left=sum(q.shape[1] for q in mids), smallest=float(min(q.min() for q in halves)) if halves else 0)
    return dict(ok=True, boxes=seen, worst=round(worst, 5), seconds=round(time.time() - t0, 1))


class Proof:
    def __init__(self, both, k, s, limit, seconds):
        self.b, self.k, self.s, self.limit, self.seconds = both, k, s, limit, seconds
        rng = np.random.default_rng(0)
        x = np.where(rng.random((60, 6000)) < .3, rng.choice([-1., 1.], (60, 6000)), rng.uniform(-1, 1, (60, 6000)))
        S = np.repeat(both.start[:, None], 6000, 1)
        for t in range(60):
            S = both.step(S, x[t:t + 1])
        self.P, self.Q = both.norm if hasattr(both, "norm") else self.coordinates(S, x[:1])
        both.norm = self.P, self.Q

    def coordinates(self, S, x):
        """Coordinates of the state in which one step shrinks every small distance, at real states: Adam (torch, only to propose)."""
        import torch
        torch.set_num_threads(1)
        n, e = len(S), 1e-6
        S, x = S[:, :2500], x[:, :2500]
        J = torch.tensor(np.stack([(self.b.step(S + e * np.eye(n)[:, [j]], x) - self.b.step(S - e * np.eye(n)[:, [j]], x)) / 2 / e for j in range(n)], 1).transpose(2, 0, 1))
        size = S.std(1)
        P = torch.diag(torch.tensor(1 / (size + 1e-2 * size.max()))).requires_grad_()
        o, best = torch.optim.Adam([P], 2e-2), (np.inf, None)
        for _ in range(1200):
            s = torch.linalg.matrix_norm(P @ J @ torch.linalg.inv(P), 2)
            if float(s.max()) < best[0]:
                best = float(s.max()), P.detach().numpy().copy()
            o.zero_grad()
            (s ** 24).mean().pow(1 / 24).log().backward()
            o.step()
        P = best[1] / abs(best[1] @ (S - S.mean(1)[:, None])).max()
        self.b.shrinks = round(best[0], 3)
        return P, np.linalg.inv(P)

    def run(self, s, v, a, b, half):
        for t in range(a, b):
            s = self.b.step(s, v[t:t + 1])
            s = Range(s.v, s.reach(half), s.g, s.ge)                      # the slopes say more than the values, after some steps
        return s

    def constant(self, v):
        return Range(np.repeat(self.b.start[:, None], v.v.shape[1], 1), np.zeros((len(self.b.start), v.v.shape[1])), np.zeros((len(self.b.start), v.v.shape[0], v.v.shape[1])), np.zeros((len(self.b.start), v.v.shape[0], v.v.shape[1])))

    def shrink(self, t):
        """Slopes of s steps from T(x) + Q d, |d| <= t: the largest sum of a row."""
        k, s, n = self.k, self.s, len(self.b.start)

        def f(m, h):
            N = m.shape[1]
            H = np.vstack([h, np.full((n, N), t)])
            v = two.variables(np.vstack([m, np.zeros((n, N))]), H)
            S = self.run(self.constant(v), v, 0, k, H)
            S = self.P @ self.run(S + self.Q @ v[k + s:], v, k, k + s, H)
            top = (abs(S.g[:, k + s:]) + S.ge[:, k + s:]).sum(1)
            j, i = top.argmax(0), np.arange(N)
            return top[j, i], self.weight(S, h, k + s, slice(k + s, None)), abs(S.g[:, k + s:]).sum(1).max(0) * 0
        return f, k + s

    def weight(self, S, h, inputs, _):
        """How much each input counts in the doubt of the slopes: what it adds to the doubt of everything, by its size."""
        return (abs(S.g[:, :inputs]) + S.ge[:, :inputs]).max(0) * h

    def before(self, j):
        """How far T of k + j inputs is from T of the last k: the slope when the start goes from the real one to the state after j inputs."""
        k, n = self.k, self.k + j

        def f(m, h):
            N = m.shape[1]
            v = two.variables(m, h)                                      # the last one is the way from one start to the other
            S0 = self.constant(v)
            S = S0 + (.5 * v[n:n + 1] + .5) * (self.run(S0, v, 0, j, h) - S0)
            S = self.P @ self.run(S, v, j, n, h)
            top = 2 * (abs(S.g[:, n]) + S.ge[:, n]).max(0)
            return top, self.weight(S, h, n + 1, None), top * 0
        return f, n + 1

    def apart(self, inputs, t):
        """The distance of the answers at the input after `inputs` others, from any state t near."""
        n = len(self.b.start) if t else 0

        def f(m, h):
            N = m.shape[1]
            full = np.vstack([h, np.full((n, N), t)])
            v = two.variables(np.vstack([m, np.zeros((n, N))]), full)
            S = self.run(self.constant(v), v, 0, inputs, full)
            if t:
                S = S + self.Q @ v[inputs + 1:]
            d = self.b.apart(S, v[inputs:inputs + 1])
            return abs(d.v[0]) + d.reach(full)[0], (abs(d.g[0]) + d.ge[0])[:inputs + 1] * h, abs(d.v[0])
        return f, inputs + 1

    def guess(self):
        """What A and w are at real inputs, to choose the targets."""
        rng = np.random.default_rng(1)
        n = self.k + self.s + 1
        x = np.where(rng.random((n, 4000)) < .5, rng.choice([-1., 1.], (n, 4000)), rng.uniform(-1, 1, (n, 4000)))
        tiny = np.full_like(x, 1e-9)
        a = self.shrink(1e-9)[0](x[:n - 1], tiny[:n - 1])[0].max()
        return a, [self.before(j)[0](x[:self.k + j + 1], tiny[:self.k + j + 1])[0].max() for j in range(1, self.s + 1)]

    def prove(self, say):
        a, w = self.guess()
        A = min(1.5 * a + .1, .5 + a / 2)
        t = max(1.5 * w[-1] / (1 - A), 1.3 * max(w))
        said = dict(shrinks=getattr(self.b, "shrinks", None), k=self.k, s=self.s, guess=[round(float(a), 3), round(float(max(w)), 5)], A=round(float(A), 3), t=round(float(t), 5))
        if a > .9:
            return said | dict(proved=False, why="does not shrink")
        for name, (f, n), target in [("A", self.shrink(t), A)] + [(f"w{j}", self.before(j), t if j < self.s else (1 - A) * t) for j in range(self.s, 0, -1)] + [("D", self.apart(self.k, t), self.limit)] + [(f"D{j}", self.apart(j, 0.), self.limit) for j in range(self.k - 1, -1, -1)]:
            got = cut(f, n, target, self.seconds)
            said[name] = got
            if not got["ok"]:
                return said | dict(proved=False, why=name + " " + got["why"])
        return said | dict(proved=True, distance=max(v["worst"] for q, v in said.items() if q[0] == "D"), boxes=sum(v["boxes"] for v in said.values() if isinstance(v, dict)))


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    found = {(r["kind"], tuple(r["seed"]), r["modes"]): r for r in json.loads((where / "ask_eval_found.json").read_text(encoding="utf8"))}
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        f, t0 = found[r["kind"], tuple(r["seed"]), 1], time.time()
        both = Both(r, f["program"])
        for k, s in job.get("tries", [[4, 2], [6, 3], [8, 3], [10, 4], [13, 5]]):
            said = Proof(both, k, s, job.get("limit", .15), job.get("seconds", 200)).prove(None)
            print(json.dumps(dict(kind=r["kind"], law=r["seed"][1], sampled=f["worst"], terms=f["terms"], seconds=round(time.time() - t0)) | said, default=float), flush=True)
            if said["proved"] or "false" in said["why"]:
                break
