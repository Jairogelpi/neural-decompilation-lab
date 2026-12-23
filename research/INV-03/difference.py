"""INV-03, development: the proof of claim 6 of README.md, bounding directly the DIFFERENCE between the network and its program.
Usage: modal run research/INV-02/modal_exploratory.py --what difference_dev

The state is split in two: what the network does if it starts exactly where the program says, and the effect of the rest on that.
In a unit with input a (first part) and a + b (with the rest), what is bounded is relu(a + b) - relu(a), as a function of b, and not each of the two apart.
One pass bounds all the coordinates of the new rest at once. Regions that are not good enough are halved, by the input that causes most of the error.
Bounds are sums of absolute values in floating point; MARGIN is added for rounding, but it is not a proof of the rounding, as there is in the verifier of INV-02."""
import time

import numpy as np

import geometry as G
import prove as R
import shadow as S
import trained as T
import verifier as V

BATCH, MARGIN, LIMIT = 256, 1e-9, 500.
CONFIGS = [("line", q) for q in ((1,), (2,), (3,), (4,), (6,), (2, 2), (3, 3))] + [("units", q) for q in ((3,), (4,), (6,), (3, 3))]


def jobs():
    nets = G.jobs()
    return [(r, "right", c) for r in nets for c in CONFIGS] + [(r, w, c) for r in nets for w in S.WRONG for c in (("line", (3,)), ("units", (4,)))]


def change(la, ua, l, u):
    """slope, centre and error with |relu(a+b) - relu(a) - slope*b - centre| <= error for a in [la, ua] and b in [l, u]."""
    f = lambda a, b: np.maximum(a + b, 0) - np.maximum(a, 0)
    high, low = lambda b: np.where(b >= 0, f(ua, b), f(la, b)), lambda b: np.where(b >= 0, f(la, b), f(ua, b))     # it grows with a if b > 0, and falls if b < 0
    width = np.where(u - l > 1e-300, u - l, 1)
    one, two = (high(u) - high(l)) / width, (low(u) - low(l)) / width
    at = [l, u] + [np.clip(q, l, u) for q in (np.zeros_like(l), -la, -ua)]          # straight between these points
    best = None
    for slope in (one, two, (one + two) / 2):
        slope = np.where(u - l > 1e-300, slope, 0)
        top, bottom = (g(*[fn(b) - slope * b for b in at]) for g, fn in ((lambda *q: np.max(q, 0), high), (lambda *q: np.min(q, 0), low)))
        new = [slope, (top + bottom) / 2, (top - bottom) / 2]
        best = new if best is None else [np.where(new[2] < best[2], x, y) for x, y in zip(new, best)]
    return best


class Question:
    """From the box `size` (directions M) around the anchor, k steps, and the box `size2` (directions M2) after them. The last coordinate is the output minus the program.
    With start = True: k steps from the real start, without rest."""

    def __init__(self, p, prog, kind, a, k, M, size, M2, size2, start=False, output=True):
        self.p, self.kind, self.a, self.k, self.start, self.output, n = p, kind, a, k, start, output, len(p["u"])
        d = len(size2)
        self.q = 1 + k if start else 2 + k                            # inputs that are not rest: s, (last input), k inputs
        self.d = 0 if start else d
        if start:
            self.c0, self.base = np.zeros(n), np.vstack([p["u"], np.zeros((k, n))])
            self.expr = prog.after(0, range(1, k + 1))
        else:
            b, shift = (a @ p["V"], p["c"]) if kind == "units" else (a, 0.)
            self.c0, self.base = b[0] + shift, np.vstack([b[1:], np.zeros((k, n))])
            self.move = size[:, None] * (p["V"] if kind == "units" else np.linalg.inv(M))
            self.expr = prog.after(0, range(2, k + 2))
        self.first = self.q - k                                       # number of the first new input
        self.read = np.diag(1 / size2) if kind == "units" else M2 / size2
        self.size2 = size2

    def bound(self, lo, hi):
        """For each region: a bound of each coordinate, in units of the box (EPS for the output); what each input has to do with the error; and the value at the centre."""
        p, B, q, d = self.p, len(lo), self.q, self.d
        n, m = p["V"].shape[1], p["V"].shape[0]
        mid, rad = (lo + hi) / 2, (hi - lo) / 2
        c, D = self.c0 + mid[:, :q] @ self.base, rad[:, :q, None] * self.base                 # centre and one row for each input
        E = np.zeros((B, 0, n))                                                               # one row for each error made on the way
        e, F, H = np.zeros((B, n)), np.zeros((B, d, n)), np.zeros((B, 0, n))                  # the same for the effect of the rest
        if d:
            e, F = mid[:, q:] @ self.move, rad[:, q:, None] * self.move
        Wh, wx, causes_a, causes_b = p["W"][:n], p["W"][n], [], []
        for i in range(self.k):
            y = self.first + i
            a, A, Ea = c @ Wh + mid[:, y:y + 1] * wx + p["b"], D @ Wh, E @ Wh
            A[:, y] += rad[:, y:y + 1] * wx
            ra = abs(A).sum(1) + abs(Ea).sum(1)
            la, ua = a - ra, a + ra
            mixed = (la < 0) & (ua > 0)
            slope = np.where(mixed, ua / np.where(mixed, ua - la, 1), la >= 0)
            half = np.where(mixed, -slope * la / 2, 0)
            z, Z, Ez = slope * a + half, A * slope[:, None], Ea * slope[:, None]
            whole = 1e-300 + ra
            causes_a.append(np.concatenate([abs(A) / whole[:, None], np.zeros((B, d, m))], 1))
            keep = mixed.any(0)
            new = half[:, None] * np.eye(m)[keep]
            if d:
                b, Fb, Hb = e @ Wh, F @ Wh, H @ Wh
                rb = abs(Fb).sum(1) + abs(Hb).sum(1)
                s, g, err = change(la, ua, b - rb, b + rb)
                x, X, Hx = s * b + g, Fb * s[:, None], Hb * s[:, None]
                both = 1e-300 + ra + rb
                causes_b.append(np.concatenate([abs(A) / both[:, None], abs(Fb) / both[:, None]], 1))
                on = (err > 0).any(0)
                newb = err[:, None] * np.eye(m)[on]
            last = i == self.k - 1
            if last and self.kind == "units":
                zc, zD, zE = z, Z, np.concatenate([Ez, new], 1)
                if d:
                    xc, xF, xH = x, X, np.concatenate([Hx, newb], 1)
            c, D, E = z @ p["V"] + p["c"], Z @ p["V"], np.concatenate([Ez, new], 1) @ p["V"]
            causes_a[-1] = causes_a[-1][:, :, keep]
            if d:
                e, F, H = x @ p["V"], X @ p["V"], np.concatenate([Hx, newb], 1) @ p["V"]
                causes_b[-1] = causes_b[-1][:, :, on]
        # the program over the same regions: s_k = sc + sA.(inputs) + error
        sc, sA, se, sw = V.affine(self.expr, mid[:, :q], rad[:, :q])
        sA = sA * rad[:, :q]
        y = q - 1
        if self.kind == "units":
            end = [zc, zD, zE] + ([xc, xF, xH] if d else [])
        else:
            end = [c, D, E] + ([e, F, H] if d else [])
        out = [w @ self.read for w in end]
        A1, A2 = self.a[1] @ self.read, self.a[2] @ self.read
        out[0] = out[0] - self.a[0] @ self.read - sc[:, None] * A1 - mid[:, y:y + 1] * A2
        out[1] = out[1] - sA[:, :, None] * A1
        out[1][:, y] -= rad[:, y:y + 1] * A2
        r = p["r"][:, None] / S.EPS                                   # the output
        o = [w @ r for w in [c, D, E] + ([e, F, H] if d else [])]
        o[0] = o[0] + (p["d"] - sc[:, None]) / S.EPS
        o[1] = o[1] - sA[:, :, None] / S.EPS
        out = [np.concatenate([u, v], -1) for u, v in zip(out, o)]
        extra = se[:, None] * np.append(abs(A1), 1 / S.EPS)
        centre = out[0] + (out[3] if d else 0)
        straight = abs(out[1]).sum(1) + (abs(out[4]).sum(1) if d else 0)
        wrong = abs(out[2]).sum(1) + (abs(out[5]).sum(1) if d else 0) + extra
        total = abs(centre) + straight + wrong
        if not self.output:                                           # on the way only the box counts
            total[:, -1], centre[:, -1], straight[:, -1] = 0, 0, 0
        # which input to halve: the error of each unit at the worst coordinate, shared among the inputs that make the unit doubtful
        j, row = total.argmax(1), np.arange(B)
        blame = np.einsum("bdu,bu->bd", np.concatenate(causes_a, 2), abs(out[2][row, :, j]))
        if d:
            blame = blame + np.einsum("bdu,bu->bd", np.concatenate(causes_b, 2), abs(out[5][row, :, j]))
        blame[:, :q] += sw * np.append(abs(A1), 1 / S.EPS)[j][:, None]
        return total * (1 + MARGIN) + MARGIN, blame, abs(centre) + straight - wrong

    def solve(self, wide, top, seconds):
        """Bounds of all the coordinates on the whole box. It stops when all are at most 1, when time ends, or when one is surely above 1."""
        t0, hi = time.perf_counter(), np.concatenate([[1. if self.start else wide], np.full(self.q - 1, top), np.ones(self.d)])
        lo, hi = -hi[None], hi[None]
        done, regions = np.zeros(len(self.size2) + 1), 0
        pool = None
        while True:
            b, blame, sure = self.bound(lo, hi)
            regions += len(lo)
            if (sure > 1 + 1e-6).any():
                far = np.maximum(sure.max(0), 0)
                return dict(status="counterexample", bound=np.maximum(far, done), regions=regions)
            ok = b.max(1) <= 1
            if ok.any():
                done = np.maximum(done, b[ok].max(0))
            new = [lo[~ok], hi[~ok], b[~ok], blame[~ok].argmax(1)]
            pool = new if pool is None else [np.concatenate([x, y]) for x, y in zip(pool, new)]
            if not len(pool[0]):
                return dict(status="certified", bound=done, regions=regions)
            if time.perf_counter() - t0 > seconds or len(pool[0]) > 400000:
                return dict(status="undetermined", bound=np.maximum(done, pool[2].max(0)), regions=regions, open=len(pool[0]))
            pick = np.argsort(-pool[2].max(1))[:BATCH]
            lo, hi, _, i = [v[pick] for v in pool]
            pool = [np.delete(v, pick, 0) for v in pool]
            row, half = np.arange(len(lo)), (lo + hi)[np.arange(len(lo)), i] / 2
            lo, hi = np.concatenate([lo, lo]), np.concatenate([hi, hi])
            hi[row, i], lo[row + len(row), i] = half, half


def engine(p, prog, kind, parts, a, M, first, size, cycle, wide, top, t0):
    d, total, regions = len(first), sum(parts), 0
    left = lambda: LIMIT - (time.perf_counter() - t0)
    out = dict(proved=False)
    for tries in range(1, 9):
        way = cycle(size)
        best = way[-1][-1]
        out |= dict(largest=float(best[:-1].max()), output=float(best[-1]), tries=tries, regions=regions)
        if not best[:-1].max() <= 1 or not best[-1] <= S.EPS:
            return out | dict(why="output too far" if best[:-1].max() <= 1 else "the rest does not come back")
        larger = None
        for part in range(len(parts)):
            k, M1, size1, M2, size2, _ = way[part]
            last = part == len(parts) - 1
            q = Question(p, prog, kind, a, k, M1, size1, M2, size2, output=last).solve(wide, top, max(left() / 2, 1) if last else min(120, max(left() / 6, 1)))
            regions += q["regions"]
            over = np.maximum(q["bound"][:-1], 1)
            if not last:                                              # any proved bound is a good box; the output only counts at the end
                if q["status"] == "counterexample":
                    over = over * 1.3
                    q = Question(p, prog, kind, a, k, M1, size1, M2, size2 * over, output=False).solve(wide, top, min(120, max(left() / 6, 1)))
                    regions += q["regions"]
                    if q["status"] == "counterexample":
                        out |= dict(why=f"part {part + 1}: counterexample", regions=regions)
                        break
                    over = over * np.maximum(q["bound"][:-1], 1)
                way = cycle(size, way[:part] + [(k, M1, size1, M2, size2 * over * (1 + 1e-9), None)])
            elif q["status"] != "certified":
                out |= dict(why=f"part {part + 1}: {q['status']}", bound=float(q["bound"].max()), open=q.get("open", 0), regions=regions)
                if q["status"] == "counterexample" and q["bound"][-1] <= 1:
                    larger = over * np.where(over > 1, 1.1, 1)
                break
        else:
            for t in range(1, total + 1):                             # from the real start
                q = Question(p, prog, kind, a, t, None, None, M, size, start=True).solve(wide, top, max(left(), 1))
                regions += q["regions"]
                if q["status"] != "certified":
                    out |= dict(why=f"start, step {t}: {q['status']}", bound=float(q["bound"].max()), regions=regions)
                    larger = np.maximum(q["bound"][:-1], 1) * 1.05 if q["status"] == "counterexample" and q["bound"][-1] <= 1 else None
                    break
            else:
                zero = float(abs(p["u"] @ p["r"] - 1) + abs(p["d"][0]))
                return out | dict(proved=zero <= S.EPS, why="", regions=regions)
        if larger is None or left() <= 0:
            return out
        size = size * larger
    return out


def run(job):
    row, case, (kind, parts) = job
    t0, task = time.perf_counter(), row["task"]
    p, net = R.pieces(row["net"])
    seed = lambda i: np.random.default_rng([list(T.RULE).index(task), list(T.ARMS).index(row["arm"]), row["seed"], 940 + i])
    coef = S.changed(R.find(p, task, seed(0))[0], case, task)
    out = S.certify(p, net, coef, kind, tuple(parts), T.RULE[task][1], seed(1), engine)
    if out["proved"]:
        out["error_1000"] = R.far(p, coef, task, seed(2))
        out["broken"] = out["error_1000"] > S.EPS
    return dict(task=task, arm=row["arm"], seed=row["seed"], case=case, program=coef, kind=kind, parts=parts) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']:8s} {r['arm']:3s} {r['case']:17s} {r['kind']:5s} {'+'.join(map(str, r['parts'])):5s} | proved {str(r['proved']):5s} {r['seconds']:5.0f} s | {r['why']} | tries {r.get('tries', 0)} rest {r.get('largest', 9):.2f} output {r.get('output', 9):.3f} regions {r.get('regions', 0)} open {r.get('open', 0)} bound {r.get('bound', 0):.2f}" + (f" | 1000 steps {r['error_1000']:.4f} broken {r['broken']}" if r["proved"] else ""))
    S.count(rows)
