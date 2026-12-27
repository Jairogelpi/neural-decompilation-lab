"""INV-03 (theory/COMMON.md, section 16): every stream, from the last k inputs. The other half of cover.py, for programs with little room: there the balls are so small that they are too many, and here half the room is one more input.
T(x1..xk): the state of network and program after k inputs from the real start. Proved for all the inputs, in the norm of cover.py:
  A  one more step makes any distance of at most t from T(x) at most A t.
  w  one input before the last k moves the state by at most (1 - A) t.
  D  in every state at most t from T(x) the two answers are within the limit; and from the start, with fewer than k inputs.
Then the state is always at most t from T(last k inputs), and D is about every stream (Lean, Recent.lean, with s = 1).
Usage: python lists.py '{"nets": "ask_eval", "first": 0, "last": 1}'    (cloud only)"""
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

import cover
import recent
from cover import Jet

top = lambda M: np.sqrt(np.maximum(np.linalg.eigvalsh(M @ M.swapaxes(1, 2))[:, -1], 0))


class Lists:
    def __init__(self, both, P, t, k):
        self.b, self.P, self.Q, self.t, self.k, self.n = both, P, np.linalg.inv(P), t, k, len(P)

    def begin(self, m, h, ball):
        """The inputs, and the real start, as jets. Directions: the ball (if any) and then each input."""
        q, N = len(m), m.shape[1]
        Jet.box, Jet.lists, d = q, True, ball * self.n + q
        g = np.zeros((q, d, N))
        g[np.arange(q), d - q + np.arange(q)] = h
        zero = lambda r: (np.zeros((r, d, N)), np.zeros((r, d, d, N)), np.zeros((r, N)))
        return Jet(m, g, zero(q)[1], zero(q)[2]), Jet(np.repeat(self.b.start[:, None], N, 1), *zero(self.n))

    def near(self, S):
        """S and everything at most t from it: the first directions are the ball."""
        g = S.g.copy()
        g[:, :self.n] += self.Q[:, :, None] * self.t
        return Jet(S.v, g, S.H, S.e)

    def shrink(self, m, h):
        X, S = self.begin(m, h, 1)
        for i in range(self.k):
            S = self.b.step(S, X[i:i + 1])
        U, n = self.P @ self.b.step(self.near(S), X[self.k:]), self.n
        G, H = U.g.transpose(2, 0, 1), U.H.transpose(3, 0, 1, 2)
        N, r = G.shape[:2]
        each = np.stack([top(H[:, :, :n, n + j]) for j in range(self.k + 1)])
        rest = 2 * np.linalg.norm(U.e, axis=0)
        first = top(G[:, :, :n])
        return (first + top(H[:, :, :n, :n].reshape(N, r, -1)) / 2 + each.sum(0) + rest) / self.t, self.blame(S, each / self.t, rest / self.t), 0 * first

    def blame(self, S, each, rest):
        """How much each input counts: its own part, and its part of the rest."""
        g = np.linalg.norm(S.g[:, -Jet.box:], axis=0) if S is not None else each
        return each + rest * (g / (g.sum(0) + 1e-300)) ** 2

    def before(self, m, h):
        """The oldest input is the last of m."""
        X, S = self.begin(m, h, 0)
        R = self.b.step(S, X[self.k:])
        for i in range(self.k):
            S, R = self.b.step(S, X[i:i + 1]), self.b.step(R, X[i:i + 1])
        U = self.P @ Jet(R.v - S.v, R.g - S.g, R.H - S.H, R.e + S.e)
        square = np.linalg.norm(U.H, axis=0)
        each, rest = np.linalg.norm(U.g, axis=0) + square.sum(0) / 2, np.linalg.norm(U.e, axis=0)
        s = np.repeat(self.b.start[:, None], m.shape[1], 1)
        r = self.b.step(s, m[self.k:])
        for i in range(self.k):
            s, r = self.b.step(s, m[i:i + 1]), self.b.step(r, m[i:i + 1])
        return np.linalg.norm(U.v, axis=0) + each.sum(0) + rest, self.blame(R, each, rest), np.linalg.norm(self.P @ (r - s), axis=0)

    def answers(self, m, h):
        j = len(m) - 1                                                   # inputs before the one of the answer
        X, S = self.begin(m, h, 1)
        for i in range(j):
            S = self.b.step(S, X[i:i + 1])
        if j == self.k:
            S = self.near(S)
        d = self.b.apart(S, X[j:])
        n = self.n
        each = abs(d.g[0, n:]) + np.linalg.norm(d.H[0, :n, n:], axis=0) + abs(d.H[0, n:, n:]).sum(0) / 2
        s = np.repeat(self.b.start[:, None], m.shape[1], 1)
        for i in range(j):
            s = self.b.step(s, m[i:i + 1])
        return abs(d.v[0]) + d.far()[0], self.blame(S, each, d.e[0]), abs(self.b.apart(s, m[j:])[0])

    def prove(self, limit, A, seconds):
        said = {}
        for name, f, inputs, target in [("w", self.before, self.k + 1, (1 - A) * self.t), ("A", self.shrink, self.k + 1, A)] + [(f"D{j}", self.answers, j + 1, limit) for j in range(self.k, -1, -1)]:
            with np.errstate(all="ignore"):
                def safe(m, h):
                    bound, count, at = f(m, h)
                    lost = ~np.isfinite(bound) | ~np.isfinite(count).all(0)          # nothing known yet: the last inputs count most
                    age = np.r_[np.arange(self.k)[::-1], self.k] if name == "w" else np.arange(inputs)[::-1]
                    return np.where(np.isfinite(bound), bound, np.inf), np.where(lost, h * .7 ** age[:, None], count), at
                got = recent.cut(safe, inputs, target, seconds, batch=256)
            said[name] = got
            if not got["ok"]:
                return said | dict(proved=False, why=name + " " + got["why"])
        return said | dict(proved=True, distance=max(v["worst"] for q, v in said.items() if q[0] == "D"), boxes=sum(v["boxes"] for v in said.values()))


def guess(L, many=3000):
    """A and w at real inputs, to choose k."""
    rng, n = np.random.default_rng(1), L.k + 1
    x = np.where(rng.random((n, many)) < .5, rng.choice([-1., 1.], (n, many)), rng.uniform(-1, 1, (n, many)))
    return float(np.quantile(L.shrink(x, 0 * x)[0], .9995)), float(L.before(x, 0 * x)[2].max())


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    found = {(r["kind"], tuple(r["seed"]), r["modes"]): r for r in json.loads((where / "ask_eval_found.json").read_text(encoding="utf8"))}
    for r in json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8"))[job.get("first", 0):job.get("last")]:
        f, t0 = found[r["kind"], tuple(r["seed"]), 1], time.time()
        both, margin = recent.Both(r, f["program"]), .15 - f["worst"]
        N = cover.Norm(both, margin)
        for part in job.get("parts", [.5, .25]):
            shape = N.learn(part, 900)
            for k in range(1, 16):
                L = Lists(both, N.P, shape["t"], k)
                a, w = guess(L)
                if w / L.t < job.get("slack", .2) * (1 - a):
                    break
            A = 1 - (w / L.t + (1 - a - w / L.t) * .6)                  # what is left over, half for each
            said = L.prove(.15, A, job.get("seconds", 300))
            print(json.dumps(dict(kind=r["kind"], law=r["seed"][1], sampled=f["worst"], part=part, k=k, a=round(a, 3), w=round(w / L.t, 3), A=round(A, 3)) | shape | dict(all_seconds=round(time.time() - t0)) | said, default=float), flush=True)
            if said["proved"]:
                break
