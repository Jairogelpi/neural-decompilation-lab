"""INV-03, HYBRID.md, step 3: does a network lose its mode when no large input reminds it? And do the programs already read still follow their network there?
Usage: modal_exploratory.py --what hybrid_why (after hybrid). The criteria of HYBRID.md do not change: this only looks for the cause."""
import json
import time
from pathlib import Path

import numpy as np

import hidden as H
import hybrid as Y

QUIET, LOST, SKIP = (10, 50, 200, 1000), .5, 45                       # small inputs in a row; an answer this far from the law means another mode; 40 inputs of the past, and 5 for its errors to fade


def jobs():
    done = json.loads((Path(__file__).parent / "results" / "hybrid.json").read_text(encoding="utf8"))
    nets = {(r["task"], r["seed"]): r["net"] for r in Y.jobs()}
    return [r | dict(net=nets[r["task"], r["seed"]]) for r in done if r["margin"] and r["modes"]]


def quiet(runs, length, rng, ends):
    """Only inputs that keep the mode; with `ends`, half of them at the two limits."""
    top = Y.EDGE - .1
    x = rng.uniform(-top, top, (runs, length))
    return np.where(rng.random(x.shape) < .5, rng.choice([-top, top], x.shape), x) if ends else x


def run(row):
    t0, rng, net, runs = time.perf_counter(), np.random.default_rng([row["seed"], 967]), H.system(row["net"]), 1000
    out = dict(task=row["task"], seed=row["seed"], good=row["good"], read=bool(row.get("program")), rows=[])
    for ends in (False, True):
        past = Y.inputs(runs, 40, rng)
        past[:, -1] = np.where(np.arange(runs) % 2, 1, -1) * rng.uniform(.9, 1, runs)       # half of the runs in each mode, just reminded
        x = np.hstack([past, quiet(runs, max(QUIET) + 5, rng, ends)])
        y = H.play(net, H.begin(net, runs), x)[1]
        far = abs(y - Y.truth(x)[1:].T)[:, SKIP:]
        apart = abs(y - Y.run_program(row["program"], x))[:, SKIP:] if out["read"] else None
        for mode in (0, 1):
            mine = np.arange(runs) % 2 == mode
            lost = far[mine] > LOST
            first = np.where(lost.any(1), lost.argmax(1) + 1, 0)
            out["rows"].append(dict(ends=ends, mode=mode, lost={t: float(lost[:, :t].any(1).mean()) for t in QUIET}, first=int(first[first > 0].min()) if lost.any() else None,
                                    law={t: float(far[mine][:, :t].max()) for t in QUIET}, program={t: float(apart[mine][:, :t].max()) for t in QUIET} if out["read"] else None))
    return out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']}, seed {r['seed']}, good {r['good']}, program read {r['read']}")
        for a in r["rows"]:
            print(f"   mode {a['mode']}, limits {a['ends']!s:5} | runs that lose the mode {a['lost']} first at {a['first']} | network - law {json.dumps(a['law'])} | network - program {json.dumps(a['program'])}")
