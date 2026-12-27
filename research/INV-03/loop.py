"""INV-03 (theory/COMMON.md, section 16): from a trained network to a program with a proof for every stream, or to "not known". Nobody helps in the middle.
ask.py finds a program. cover.py tries to prove it: if it finds a list of inputs with which the program really fails, that list goes back to the fit, and again.
Usage: python loop.py '{"nets": ["loop_eval"], "out": "loop_eval_said"}'    and after it: python loop.py '{"nets": ["loop_eval"], "found": "loop_eval_said", "check": true, "out": "loop_eval_check"}'    (cloud only)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import ask
import cover
import every


def back(lines):
    """The numbers of a printed program of one mode."""
    names, z0, answer, laws = cover.read(lines)
    degree = max((sum(e.values()) for F in [answer, *laws] for _, e in F), default=2)
    es = ask.powers(len(names), max(degree, 2))
    row = lambda F: [sum(a for a, e in F if tuple(e.get(n, 0) for n in [*names, "x"]) == q) for q in map(tuple, es)]
    return dict(go=np.zeros((1, 1), int), k0=0, z0=z0, laws=np.array([[row(F) for F in laws]]).reshape(1, len(names), len(es)), outs=np.array([row(answer)]), degree=max(degree, 2), numbers=len(names))


def one(job):
    r, old, o = job
    torch.set_num_threads(1)
    ask.HARD[:] = []
    t0, answers, name = time.time(), ask.asked(r), f"{r['kind']} {r['seed'][1:]}"
    say = lambda *q: print(name, *q, round(time.time() - t0), "s", flush=True)
    p = back(old["program"]) if old else ask.extract(answers, 1, limit=o.get("near", .07), say=say)[0]
    row, tries = dict(kind=r["kind"], seed=r["seed"], modes=1, learned=round(r["error"], 4), extracting=round(time.time() - t0)), []
    while True:
        X, W = ask.streams(np.random.default_rng(78), 8192, ask.LONG, 1)
        p = ask.rounded(p)                                                   # what is printed is what is proved
        d, lines = np.nan_to_num(abs(ask.run(p, X, W) - answers(X, W)), nan=1e9), ask.text(p)
        far, i = float(d.max()), d.max(1).argmax()
        rest = max(o.get("total", 5400) - (time.time() - t0), 60)
        now = dict(proved=False, why="answers", replayed=round(far, 4), inputs=X[i, :(d[i] > .15).argmax() + 1].round(6).tolist()) if far > .15 else cover.decide(cover.Both(r, lines), max(.15 - far, .01), seconds=min(o.get("seconds", 2400), rest), all_seconds=rest / 2)
        tries.append(dict(terms=ask.size(p), sampled=round(far, 4), program=lines) | now)
        say("terms", ask.size(p), "sampled", round(far, 4), {k: now.get(k) for k in ("proved", "why", "balls", "left", "distance", "replayed", "seconds", "wrong_refused", "wrong_at")})
        if now["proved"] or now.get("replayed", 0) <= .15 or time.time() - t0 > o.get("total", 5400):
            break
        ask.HARD.append(now["inputs"])
        p = ask.polish(answers, p, 800, seed=4 + len(tries))
    return row | dict(proved=now["proved"], worst=round(far, 4), terms=ask.size(p), program=lines, tries=tries, seconds=round(time.time() - t0))


def checked(job):
    """Can a proof be caught in a lie? The largest distance in new streams, and in streams changed on purpose to make it larger, against the bound that was proved for every stream."""
    r, row, _ = job
    torch.set_num_threads(1)
    answers, p = ask.asked(r), back(row["program"])
    far = lambda x, w: abs(answers(x, w)[:, -1] - ask.run(p, x, w)[:, -1])
    return dict(kind=r["kind"], seed=r["seed"], proved=row["proved"], bound=row["tries"][-1].get("distance"), sampled=ask.sampled(answers, p, 1, 11)[0]["worst"], attacked=round(every.attack(far, 1)[1], 5))


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    old = {(r["kind"], tuple(r["seed"])): r for r in json.loads((where / f"{job['found']}.json").read_text(encoding="utf8")) if r["modes"] == 1} if "found" in job else {}
    nets, rows = [r for q in job["nets"] for r in json.loads((where / f"{q}.json").read_text(encoding="utf8"))], []
    with Pool(job.get("threads", 16)) as P:
        for r in P.imap_unordered(checked if job.get("check") else one, [(r, old.get((r["kind"], tuple(r["seed"]))), job) for r in nets if not old or (r["kind"], tuple(r["seed"])) in old], chunksize=1):
            rows.append(r)
            if job.get("check"):
                print(r, flush=True)
            (where / f"{job['out']}.json").write_text(json.dumps(sorted(rows, key=lambda r: (r["seed"], r["kind"])), default=float), encoding="utf8")
