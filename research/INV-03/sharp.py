"""INV-03, development (SHARP.md): a program as exact as the network allows, short coordinates to read it and others to prove it.
Usage: modal run research/INV-02/modal_exploratory.py --what sharp_look, then sharp_dev"""
import json
import re
import time
from math import comb
from pathlib import Path

import numpy as np

import hidden as H
import whole as U
import whole_eval as V

RESULTS, HOLD = Path(__file__).parent / "results", 208                # seeds (without the 1000 of the wide ones) from HOLD are not looked at in development
LOOSE = 1.15                                                          # a term goes away if the error, with all the others fitted again, does not grow more than this


def nets(held=False):
    rows = json.loads((RESULTS / "extremes_train.json").read_text(encoding="utf8"))
    return [r for r in rows if r["good"] and (r["seed"] % 1000 >= HOLD) == held]


def slopes_of_terms(z, x):
    """How each term changes with each variable."""
    d = z.shape[1]
    q, out = np.column_stack([z, x]), np.zeros((len(z), len(H.powers(d)), d))
    for j, t in enumerate(H.powers(d)):
        for place, i in enumerate(t):
            if i < d:
                rest = t[:place] + t[place + 1:]
                out[:, j, i] += np.prod(q[:, list(rest)], 1) if rest else 1
    return out


def follow(law, x, free):
    """Outputs of the program along sequences, and how each free coefficient changes them."""
    d, (j, i) = law.shape[1] - 1, free
    z, S, y, J = np.zeros((len(x), d)), np.zeros((len(x), d, len(j))), [], []
    for t in range(x.shape[1]):
        q = H.features(z, x[:, t])
        A = np.einsum("njl,ji->nli", slopes_of_terms(z, x[:, t]), law)
        new, S = q @ law, np.einsum("nlp,nli->nip", S, A)
        S[:, i, np.arange(len(j))] += q[:, j]
        y.append(new[:, d]); J.append(S[:, d])
        z, S = new[:, :d], S[:, :d]
    return np.array(y).ravel(), np.concatenate(J)


def fit(law, x, right, on, steps=30):
    """The coefficients `on` that follow the network best in whole sequences (Levenberg-Marquardt). Returns the law and its typical error."""
    law, free, damp = np.where(on, law, 0.), np.nonzero(on), 1e-3
    with np.errstate(all="ignore"):
        y, J = follow(law, x, free)
        e = y - right
        size = float((e ** 2).mean() ** .5)
        for _ in range(steps):
            if not np.isfinite(size):
                return law, 1e9, None
            G, g = J.T @ J, J.T @ e
            for _ in range(8):
                new, w = law.copy(), np.diag(G) + 1e-9 * np.trace(G)
                m = G / np.sqrt(np.outer(w, w)) + damp * np.eye(len(w))   # the same units for all the coefficients
                new[free] -= np.linalg.lstsq(np.nan_to_num(m), g / np.sqrt(w), rcond=1e-13)[0] / np.sqrt(w)
                y, J2 = follow(new, x, free)
                got = float(((y - right) ** 2).mean() ** .5)
                if np.isfinite(got) and got < size:
                    break
                damp *= 5
            else:
                break
            better, law, J, e, size, damp = size - got, new, J2, y - right, got, max(damp / 10, 1e-8)
            if better < 1e-4 * size:
                break
    return law, size, J


def shorten(law, x, right):
    """All the terms first. Then remove one by one those that the others can replace: the change of coordinates is made by the fit itself."""
    d, on = law.shape[1] - 1, np.ones(law.shape, bool)
    law, full, J = fit(law, x, right, on, 60)
    limit, size = LOOSE * full + 1e-4, full
    while on.sum() > 1:
        free = np.nonzero(on)
        G = J.T @ J
        cost = law[free] ** 2 / np.diag(np.linalg.pinv(G + 1e-9 * np.trace(G) * np.eye(len(G))))
        for c in np.argsort(cost)[:6]:
            less = on.copy()
            less[free[0][c], free[1][c]] = False
            got = fit(law, x, right, less)
            if got[1] <= limit:
                on, (law, size, J) = less, got
                break
        else:
            break
    return law, on, full, size


def scaled(law):
    """Each variable in the units in which its largest pure input term is 1; without one, its largest term that is not itself."""
    d, terms = law.shape[1] - 1, H.powers(law.shape[1] - 1)
    s, order = np.ones(d), []
    for i in range(d):
        pure = max((law[terms.index(t), i] for t in ((d,), (d, d))), key=abs)
        if abs(pure) > 1e-6:
            s[i] = 1 / pure
            order.append(i)
    for i in set(range(d)) - set(order):
        others = [law[j, i] / np.prod([s[v] for v in t if v < d]) for j, t in enumerate(terms) if t and i not in t]
        big = max(others, key=abs)
        s[i] = 1 / big if abs(big) > 1e-6 else 1.
    out = law.copy()
    for j, t in enumerate(terms):
        out[j] /= np.prod([s[i] for i in t if i < d]) if t else 1
    out[:, :d] *= s
    return out


def program(row, start):
    """The exact program: from the variables found by hidden.py to coefficients as exact as the network allows."""
    rng, s = V.key(row, 940), H.system(V.net(row))
    x = H.inputs(300, 40, rng)
    right = H.play(s, H.begin(s, 300), x)[1].T.ravel()
    law, on, full, size = shorten(np.array(start), x, right)
    law = scaled(law)
    for digits in range(2, 8):                                        # the fewest decimals that lose almost nothing
        short = law.round(digits)
        if ((H.run_alone(short, x)[1].T.ravel() - right) ** 2).mean() ** .5 <= 1.1 * size + 1e-5:
            break
    return short, dict(terms=int(on.sum()), full=full, size=size, digits=digits)


def look(row_start):
    """Before building the rest: how near the program can be to the network."""
    row, start, old = row_start
    t0 = time.perf_counter()
    law, out = program(row, start)
    p, rng = V.net(row), V.key(row, 941)
    out |= dict(task=row["task"], seed=row["seed"], law=law.tolist(), words=H.words(law), old=V.distance(p, np.array(start), V.key(row, 941)), new=V.distance(p, law, V.key(row, 941)), true=V.distance(p, V.true_law(row["task"]), rng),
                old_terms=int((np.array(start) != 0).sum()), true_terms=int((V.true_law(row["task"]) != 0).sum()), region=[(lambda c: None if c is None else len(c[0]))(U.area(q)) for q in (np.array(start), law)], seconds=time.perf_counter() - t0)
    print(f"{row['task']:15s} {row['seed']} distance to the network: old {out['old']:.3f} new {out['new']:.3f} true law {out['true']:.3f} | terms {out['old_terms']} {out['terms']} true {out['true_terms']} digits {out['digits']} | cells {out['region']} | {out['seconds']:.0f} s | {out['words']}", flush=True)
    return out


def starts(rows):
    programs = {(r["task"], r["seed"]): r for r in json.loads((RESULTS / "extremes_programs.json").read_text(encoding="utf8"))}
    return [(r, programs[r["task"], r["seed"]]["tried"][1]["law"], programs[r["task"], r["seed"]]["found"]) for r in rows]


AREA = U.area


def region(law):
    """The cells of whole.py; if they do not close, a finer grid with more room."""
    cells = AREA(law)
    return cells if cells is not None or law.shape[1] != 3 else AREA(law, 160, .4)


U.area = region


def rewritten(law, Q):
    """The same program with the variables w = z Q."""
    d = law.shape[1] - 1
    v = np.random.default_rng(0).uniform(-1, 1, (400, d + 1))
    new = H.features(v[:, :d], v[:, d]) @ law
    out = np.linalg.lstsq(H.features(v[:, :d] @ Q, v[:, d]), np.column_stack([new[:, :d] @ Q, new[:, d]]), rcond=None)[0]
    return np.where(abs(out) < 1e-13, 0, out)


def for_proof(law, rng):
    """The program in the coordinates in which its own step shrinks most, and its region. Those to read, if the region closes there."""
    cells = region(law)
    if cells is not None:
        return law, cells
    d, x = law.shape[1] - 1, H.inputs(300, 10, rng)
    z = H.run_alone(law, x)[0]
    J = np.einsum("njl,ji->nli", slopes_of_terms(z, H.inputs(300, 1, rng)[:, 0]), law[:, :d])
    Q = U.K.coordinates(J, rng, 600., 1500)[1]
    law = rewritten(law, Q / np.linalg.norm(Q, axis=0))
    return law, region(law)


class Box:
    """The conditions of the proof at points, for any box: z, k inputs, and the four corners of the rest."""

    def __init__(self, p, law, terms, E, k, early=None):
        """early: what the box has to contain beside the conditions, as h - E(z). The start, or what follows it."""
        self.p, self.law, self.terms, self.E, self.k, self.net, self.d = p, law, terms, E, k, H.system(p), law.shape[1] - 1
        self.early = (p["u"] - U.table_of(np.zeros((1, self.d)), terms) @ E) if early is None else early

    def shape(self, a):
        return np.array([np.cos(a[:2]), np.sin(a[:2])]), np.exp(a[2:])

    def values(self, a, v, side):
        M, size = self.shape(a)
        z = v[:, :self.d]
        h = U.table_of(z, self.terms) @ self.E + (side * size) @ np.linalg.inv(M)
        for t in range(self.k):
            new = H.features(z, v[:, self.d + t]) @ self.law
            z, h = new[:, :self.d], self.net[1](h, v[:, self.d + t])
        return np.column_stack([abs((h - U.table_of(z, self.terms) @ self.E) @ M) / size, abs(self.net[2](h) - new[:, self.d]) / U.EPS])

    def worst(self, a, v, side):
        M, size = self.shape(a)
        if abs(np.linalg.det(M)) < .02 or abs(a[2:]).max() > 12:
            return 1e6
        begin = self.early @ M / size
        return max(float(self.values(a, v, side).max()), float(abs(begin).max()) * 1.02)

    def attack(self, a, cells, rng, many=60000):
        """Points of the region where the conditions are largest: at random and climbing."""
        c = rng.integers(0, len(cells[0]), many)
        low = np.column_stack([cells[0][c], -np.ones((many, self.k + 2))])
        high = np.column_stack([cells[1][c], np.ones((many, self.k + 2))])
        v = low + (high - low) * rng.random(low.shape)
        ends = rng.random(low.shape) < .4
        v[ends] = np.where(rng.random(low.shape) < .5, low, high)[ends]
        q = self.d + self.k
        y = self.values(a, v[:, :q], v[:, q:])
        out = []
        for j in range(3):
            i = np.argsort(-y[:, j])[:150]
            best, top, A, B = v[i], y[i, j], low[i], high[i]
            for s in range(50):
                new = np.clip(best + (B - A) * rng.normal(size=best.shape) * .3 * .92 ** s * (rng.random(best.shape) < .5), A, B)
                got = self.values(a, new[:, :q], new[:, q:])[:, j]
                up = got > top
                best[up], top[up] = new[up], got[up]
            keep = np.argsort(-top)[:40]
            out.append(np.column_stack([best[keep], top[keep]]))
        out = np.concatenate(out)
        return out[:, :-1], float(out[:, -1].max())


def decide(p, law, cells, E, M, size, degree, k, limit, inside=True):
    """The verifier: the first steps from the start, and one round from every pair of the box.
    inside: ask also that the box contains the start. The proof does not need it: steps 1 to k are checked here from the start itself, and the round covers the others (SHARP.md, section 11)."""
    d, n, terms, regions, t0 = law.shape[1] - 1, len(p["u"]), U.monomials(law.shape[1] - 1, degree), 0, time.perf_counter()
    begin = (p["u"] - U.table_of(np.zeros((1, d)), terms) @ E)[0] @ M / size
    if inside and abs(begin).max() > 1:
        return dict(proved=False, why="the start is outside the box")
    for t in range(1, k + 1):
        low, high = np.concatenate([np.zeros(d), np.full(t, -1.), begin])[None], np.concatenate([np.zeros(d), np.full(t, 1.), begin])[None]
        s = U.Question(p, law, terms, E, t, M, size).solve(low, high, 60)
        regions += s["regions"]
        if s["status"] != "certified":
            return dict(proved=False, why=f"start, step {t}: {s['status']}", regions=regions)
    wide = np.ones((len(cells[0]), k + n))
    s = U.Question(p, law, terms, E, k, M, size).solve(np.hstack([cells[0], -wide]), np.hstack([cells[1], wide]), limit - (time.perf_counter() - t0))
    return dict(proved=s["status"] == "certified", why="" if s["status"] == "certified" else "induction: " + s["status"], regions=regions + s["regions"], done=s.get("done"), at=s.get("at"))


def certify(p, law, rng, degree=2, k=2, limit=None, inside=True, cells=None):
    """The proof of whole.py with another way of choosing the coordinates and the box. The bounds and the search that decide are the same."""
    from scipy.optimize import minimize
    t0, d, n, limit = time.perf_counter(), law.shape[1] - 1, len(p["u"]), limit or V.LIMIT
    law, own = for_proof(law, rng)
    cells = own if cells is None else cells
    out = dict(law=law.tolist(), degree=degree, k=k, proved=False)
    if cells is None:
        return out | dict(why="the program is not known to stay in a region")
    terms, x = U.monomials(d, degree), H.inputs(2000, 40, rng)
    h, z = U.follow(p, law, x)
    if not inside:                                                    # the start is apart, also for the map
        h, z = h[1:], z[1:]
    h_, z_ = h.reshape(-1, n), z.reshape(-1, d)
    E = np.linalg.lstsq(U.table_of(z_, terms), h_, rcond=None)[0]
    rest, q = h_ - U.table_of(z_, terms) @ E, d + k
    box = Box(p, law, terms, E, k, None if inside else rest[:k * len(x)])
    out |= dict(E=E.tolist(), cells=len(cells[0]), rest=float(np.linalg.norm(rest, axis=1).max()))
    corners = np.array([[i, j] for i in (-1, 1) for j in (-1, 1)], float)
    points = np.column_stack([z_[rng.integers(0, len(z_), 1000)], H.inputs(1000, k, rng)])
    v, side = np.repeat(points, 4, 0), np.tile(corners, (1000, 1))
    first = []
    for a in np.linspace(0, np.pi, 6, endpoint=False):
        for b in np.linspace(0, np.pi, 6, endpoint=False):
            if abs(np.sin(a - b)) > .3 and a < b:
                M = np.array([np.cos([a, b]), np.sin([a, b])])
                unit = np.log(abs(rest @ M).max(0) + 1e-5)
                first += [np.array([a, b, *(unit + s)]) for s in (.3, 1., 1.8)]
    first = sorted(first, key=lambda a: box.worst(a, v, side))[:4]

    def choose(options, tries):
        got = [minimize(box.worst, a, (v, side), method="Nelder-Mead", options=dict(maxiter=tries, xatol=1e-4, fatol=1e-4, initial_simplex=np.vstack([a, a + .25 * np.eye(4)]))) for a in options]
        return min(got, key=lambda r: r.fun).x
    a, rounds, best = choose(first, 150), 0, (np.inf, None)
    while time.perf_counter() - t0 < limit - 5:
        found, top = box.attack(a, cells, rng)
        rounds += 1
        if top < best[0]:
            best = top, a
        if top > .9 and rounds < 15:                                  # keep what breaks it, or nearly, and choose again
            v, side = np.concatenate([v, found[:, :q]]), np.concatenate([side, np.sign(found[:, q:])])
            v, side = np.concatenate([v, found[:, :q]]), np.concatenate([side, found[:, q:]])
            a = choose([a, best[1]], 120)
            continue
        if best[0] > 1:
            return out | dict(why="no box found", at_points=best[0], rounds=rounds)
        a = best[1]
        M, size = box.shape(a)
        out |= dict(M=M.tolist(), box=size.tolist(), at_points=best[0], rounds=rounds)
        return out | decide(p, law, cells, E, M, size, degree, k, limit - (time.perf_counter() - t0), inside)
    return out | dict(why="time over", at_points=best[0], rounds=rounds)


def prove(job):
    """way: both new, only the program new, only the proof new, or a wrong program (one coefficient of the new one changed) with the new proof. "free" and "free wrong": the same with the start out of the box."""
    row, start, found, way = job
    t0, p, rng = time.perf_counter(), V.net(row), V.key(row, 942)
    law, about = program(row, start) if way != "new proof" else (np.array(start), {})
    out = dict(task=row["task"], seed=row["seed"], way=way, about=about, reading=law.tolist(), words=H.words(law))
    if way.endswith("wrong"):
        law = V.changed(law, "random coefficient", rng)
        out["distance"] = V.distance(p, law, rng)
        if out["distance"] <= U.EPS:
            return out | dict(wrong=False, proved=None, law=law.tolist())
        out["wrong"] = True
    try:
        if way == "new program":
            out |= dict(degree=2, k=2, law=law.tolist()) | U.certify(p, law, 2, 2, rng, V.LIMIT)
        else:
            out |= certify(p, law, rng, inside=not way.startswith("free"))
    except Exception as error:                                        # it counts as not proved, and it is shown
        out |= dict(proved=False, why=f"error: {error!r}")
    out["seconds"] = time.perf_counter() - t0
    print(f"{row['task']:15s} {row['seed']} {way:12s} proved {out['proved']} {out['seconds']:.0f} s | {out['why']} | at points {out.get('at_points', 9):.2f} rounds {out.get('rounds')} cells {out.get('cells')} regions {out.get('regions', 0)} done {out.get('done')} | {out['words']}", flush=True)
    return out


def audit(job):
    return V.audit(job)


# ---- the runs on a machine of 8 cores (SHARP.md, section 8)

WAYS = ("both", "wrong", "new proof", "new program")                  # what decides goes first
LOG = re.compile(r"^(.+?)\s+(\d+) (both|new program|new proof|wrong)\s+proved ")


def on_4_cores(job):
    """The same work for each proof as with 16 cores and 360 seconds."""
    V.CORES, V.LIMIT = 4, 1440.
    return prove(job)


def saved(what):
    path = RESULTS / f"{what}.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else []


def jobs(what):
    """What is left to do: nothing that is saved is done again, nor what the log of the first run of the development has."""
    done = {(r["task"], r["seed"], r["way"]) for r in saved(what)}
    if what == "sharp_dev":
        lines = (RESULTS / "sharp_dev_log.txt").read_text(encoding="utf8").splitlines()
        done |= {(m[1].strip(), int(m[2]), m[3]) for m in map(LOG.match, lines) if m}
    return [(*s, w) for w in WAYS for s in starts(nets(what == "sharp_held")) if (s[0]["task"], s[0]["seed"], w) not in done]


def finished(what):
    """The networks proved with both parts new, to attack them."""
    of = {(r["task"], r["seed"]): r for r in nets(what == "sharp_held")}
    return [(of[r["task"], r["seed"]], r) for r in saved(what) if r["proved"] and r["way"] == "both"]


def direct(job):
    """A wrong program straight to the verifier, with the map and the box of the finished proof: no search can stop it before."""
    V.CORES, (row, r) = 4, job
    t0, p, rng = time.perf_counter(), V.net(row), V.key(row, 943)
    law = V.changed(r["law"], "random coefficient", rng)
    out = dict(task=row["task"], seed=row["seed"], law=law.tolist(), distance=V.distance(p, law, rng))
    out["wrong"], cells = out["distance"] > U.EPS, region(law)
    if not out["wrong"] or cells is None:
        out |= dict(proved=False if out["wrong"] else None, why="the program is not known to stay in a region" if out["wrong"] else "it is still near the network")
    else:
        out |= decide(p, law, cells, *(np.array(r[a]) for a in ("E", "M", "box")), r["degree"], r["k"], 480., inside=not r["way"].startswith("free"))
    print(f"{row['task']:15s} {row['seed']} wrong, direct: proved {out['proved']} {time.perf_counter() - t0:.0f} s | {out['why']}", flush=True)
    return out


def far_starts():
    """The development networks whose start is far from the map (section 10)."""
    far = {(r["task"], r["seed"]) for r in json.loads((RESULTS / "map_why.json").read_text(encoding="utf8")) if r["true"]["maps"]["by_step"][0] > 1}
    return [s for s in starts(nets()) if (s[0]["task"], s[0]["seed"]) in far]


def bad_start(job):
    """The same network from another start, that gives a wrong output in its first steps. The box does not see it: only the first steps of the proof can."""
    V.CORES, (row, r) = 4, job
    p, law, rng = V.net(row), np.array(r["law"]), V.key(row, 944)
    x, way = H.inputs(4000, r["k"], rng), rng.normal(size=len(p["u"]))
    for size in .05 * 1.3 ** np.arange(30):
        q = p | dict(u=p["u"] + size * way / np.linalg.norm(way))
        far = float(abs(H.run_alone(law, x)[1] - H.play(H.system(q), H.begin(H.system(q), len(x)), x)[1]).max())
        if far > U.EPS * 1.02:
            break
    out = dict(task=row["task"], seed=row["seed"], moved=float(size), distance=far, wrong=far > U.EPS)
    out |= decide(q, law, region(law), *(np.array(r[a]) for a in ("E", "M", "box")), r["degree"], r["k"], 480., inside=False)
    print(f"{row['task']:15s} {row['seed']} bad start, moved {size:.2f}, distance {far:.3f}: proved {out['proved']} | {out['why']}", flush=True)
    return out


def summary(rows, audits, directs=(), expected=0):
    """Against the old chain, with its two attempts, on the same networks."""
    old = {(r["task"], r["seed"]) for r in json.loads((RESULTS / "extremes_proofs.json").read_text(encoding="utf8")) if r["proved"]}
    names = {(r["task"], r["seed"]) for r in rows if r["way"] == "both"}
    ways = {w: {(r["task"], r["seed"]) for r in rows if r["way"] == w and r["proved"]} for w in ("both", "new program", "new proof")}
    new, before = ways["both"], old & names
    won, lost = len(new - before), len(before - new)
    n = won + lost
    out = dict(networks=len(names), old=len(before), **{w: len(s) for w, s in ways.items()}, gains=won, losses=lost, p=sum(comb(n, i) for i in range(won, n + 1)) / 2 ** n,
               wrong=sum(bool(r.get("wrong")) for r in rows), wrong_accepted=sum(bool(r.get("wrong") and r["proved"]) for r in rows),
               broken=sum(max(a["conditions"]) > 1 + 1e-6 or a["left_the_cells"] > 0 or a["runs_error"] > U.EPS for a in audits), audits=len(audits),
               by_law={t: [sum(k[0] == t for k in s) for s in (names, before, new)] for t in sorted({k[0] for k in names})})
    reached = [r for r in directs if r["wrong"] and r["why"].startswith(("start, step", "induction")) or r["proved"]]
    out |= dict(direct=sum(r["wrong"] for r in directs), direct_reached_the_verifier=len(reached), direct_accepted=sum(bool(r["proved"]) for r in directs), left=expected - len(rows))
    false = out["wrong_accepted"] + out["broken"] + out["direct_accepted"]
    out["verdict"] = ("it does not" if false else "not finished" if out["left"] or len(audits) < len(new) else "it works" if won - lost >= 9 and out["p"] < .05 else "it does not" if won - lost <= 3 else "not decided")
    print(out)
    return out

