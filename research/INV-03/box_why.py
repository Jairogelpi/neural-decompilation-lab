"""Why there is no box in variance 0.6, and three changes, one at a time (SHARP.md, section 13). First only the search of the box; then the verifier, for those that have one."""
import json
import time

import numpy as np

import extreme_runs as X

S, U, V, H = X.S, X.S.U, X.V, X.H
WAYS = {"as it was": {}, "3 steps": dict(k=3), "4 steps": dict(k=4), "degree 3": dict(degree=3), "degree 4": dict(degree=4),
        "cells / 2": dict(grid=2), "cells / 4": dict(grid=4), "only visited": dict(visited=True)}      # the last one is not a proof: it says how much the best region could give


def nets():
    return [j for j in X.all_jobs() if not j[0] and j[1]["task"] == "variance 0.6" and not j[3]["proved"]]


def jobs():
    return [(j, w) for w in WAYS for j in nets()]


def region(law, grid):
    cells = S.AREA(law, U.GRID * grid)
    return cells if cells is not None else S.AREA(law, U.GRID * grid, .4)


def visited(law, cells, rng):
    """Which cells some real run of the program is in."""
    z, low, wide, seen = np.zeros((20000, 2)), cells[0].min(0), (cells[1] - cells[0])[0], []
    place = lambda q: np.floor((q - low) / wide + 1e-9).astype(int)
    x = X.starts(20000, 60, rng)
    for t in range(60):
        z = (H.features(z, x[:, t]) @ law)[:, :2]
        seen.append(np.unique(place(z), axis=0))
    seen = {tuple(q) for q in np.concatenate([*seen, place(np.zeros((1, 2)))])}
    return np.array([tuple(q) in seen for q in place((cells[0] + cells[1]) / 2)]), place, seen


def box(job):
    (held, row, start, r), way = job
    t0, p, rng, how = time.perf_counter(), V.net(row), V.key(row, 942), dict(WAYS[way])
    law = np.array(r["reading"]) if "reading" in r else S.program(row, start)[0]
    law, cells = S.for_proof(law, rng)
    grid, only = how.pop("grid", 1), how.pop("visited", False)
    cells = region(law, grid) if grid > 1 else cells
    on, place, seen = visited(law, cells, V.key(row, 958))
    out = dict(task=row["task"], seed=row["seed"], way=way, grid=grid, visited=float(on.mean()))
    if only:
        cells = cells[0][on], cells[1][on]
    last, attack, decide = {}, S.Box.attack, S.decide

    def look(self, a, c, rng, many=60000):
        found, top = attack(self, a, c, rng, many)
        q = self.d + self.k
        last.update(z=found[:, :self.d], y=self.values(a, found[:, :q], found[:, q:]))
        return found, top
    S.Box.attack, S.decide = look, lambda *a, **k: dict(proved=None, why="box found")
    try:
        out |= S.certify(p, law, rng, limit=1200., cells=cells, **how)
    finally:
        S.Box.attack, S.decide = attack, decide
    if last:                                                                  # which condition breaks, and if there where the program really goes
        out["worst"] = []
        for c in range(3):
            i = np.argsort(-last["y"][:, c])[:40]
            out["worst"].append(dict(value=float(last["y"][i[0], c]), z=last["z"][i[0]].tolist(), visited=float(np.mean([tuple(q) in seen for q in place(last["z"][i])]))))
    out["seconds"] = time.perf_counter() - t0
    print(f"{out['seed']:5d} {way:12s} {out['why']:12s} at points {out.get('at_points', 9):.2f} | rest {out.get('rest', 9):.2f} | cells {out.get('cells', 0)}, visited {out['visited']:.2f} | "
          + ", ".join(f"{a} {w['value']:.2f} ({w['visited']:.1f})" for a, w in zip(("memory 1", "memory 2", "output"), out.get("worst", []))) + f" | {out['seconds']:.0f} s", flush=True)
    return out


def verify(job):
    """The verifier with the box found. wrong: the same with a wrong program, that has to be rejected."""
    row, r, wrong = job
    V.CORES, t0, p, law, rng = 4, time.perf_counter(), V.net(row), np.array(r["law"]), V.key(row, 943)
    out = dict(task=r["task"], seed=r["seed"], way=r["way"], wrong=wrong)
    if wrong:
        law = V.changed(law, "random coefficient", rng)
        out |= dict(distance=V.distance(p, law, rng))
        if out["distance"] <= U.EPS:
            return out | dict(proved=None, why="it is still near the network")
    cells = region(law, r["grid"]) if r["grid"] > 1 else S.region(law)
    out |= dict(proved=False, why="the program is not known to stay in a region") if cells is None else S.decide(p, law, cells, *(np.array(r[a]) for a in ("E", "M", "box")), r["degree"], r["k"], 480. if wrong else 1440.)
    out["seconds"] = time.perf_counter() - t0
    print(f"{out['seed']:5d} {out['way']:12s} {'wrong program' if wrong else ''} proved {out['proved']} | {out['why']} | regions {out.get('regions')} done {out.get('done')} | {out['seconds']:.0f} s", flush=True)
    return out


def audit(job):
    """The separate attack, in the region of that proof."""
    row, r = job
    own = U.area
    U.area = (lambda law: region(law, r["grid"])) if r["grid"] > 1 else own
    try:
        return S.audit((row, r)) | dict(way=r["way"])
    finally:
        U.area = own
