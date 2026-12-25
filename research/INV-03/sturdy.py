"""INV-03 (HYBRID.md, section 13): networks trained also with the sequences that break them, and chosen by an attack.
Usage: modal_exploratory.py --what sturdy_train, then sturdy (attack that decides, and reading of the program), then sturdy_proof (cells.py)"""
import json
import time
from pathlib import Path

import numpy as np

import cells as K
import hidden as H
import hybrid as Y
import modes as M
import modes_attack as A
import trained as T

ROUNDS, STEPS, KEPT, LIMIT = 14, 4000, 8000, .05                      # rounds of training and attack, steps of each, hard sequences kept, largest error allowed to a good network
SMALL = [dict(sizes=(a, b, .05), pieces=a, loose=(.3, c), deep=d) for a, b, c, d in ((.1, .05, .004, 8), (.07, .03, .002, 10), (.05, .02, .002, 10))]     # cells for 2 numbers of memory
WIDE, FINE = dict(sizes=(.1, .05, .05), pieces=.05, loose=(.3, .004), deep=6), dict(sizes=(.07, .03, .035), pieces=.035, loose=(.3, .002), deep=8)
TRAIN = [(memory, seed) for memory in (2, 4) for seed in range(10, 18)]


def train(job):
    memory, seed = job
    t0, (_, batch, rate, starts) = time.perf_counter(), H.RECIPE
    rng, hard, curve = np.random.default_rng([memory, seed, 972]), np.zeros((0, A.LENGTH)), []

    def easy(_, runs, length, rng):
        x = Y.inputs(runs, length, rng, ends=False)
        return x, Y.truth(x), np.ones(runs)

    def mixed(_, runs, length, rng):                                  # half ordinary, half of those that broke it before
        x = Y.inputs(runs, A.LENGTH, rng)
        if len(hard):
            x[runs // 2:] = hard[rng.integers(0, len(hard), runs - runs // 2)]
        return x, Y.truth(x), np.ones(runs)
    some = [T.learn(T.start(memory, 64, rng), "", 2000, batch, rate, rng, draw=easy)[0] for _ in range(starts)]
    test = easy("", 10000, T.LENGTH, rng)
    p = min(some, key=lambda q: T.slopes(q, *test)[0])
    for i in range(ROUNDS):
        p = T.learn(p, "", STEPS, batch, max(rate * (1 + np.cos(np.pi * i / ROUNDS)) / 2, .05 * rate), rng, draw=mixed)[0]
        found = [A.evolve(H.system(p), rng, 2000, 40)[:2] for _ in range(2)]
        hard = np.vstack([hard, *(x[np.argsort(-e)[:1000]] for x, e in found)])[-KEPT:]
        curve.append(float(max(e.max() for _, e in found)))
    x = Y.inputs(10000, 10, np.random.default_rng([memory, seed, 973]))
    error = float(A.errors(H.system(p), x).max())
    return dict(task=f"sturdy memory {memory}", margin=.1, seed=seed, error=error, good=error <= LIMIT, curve=curve, seconds=time.perf_counter() - t0, net={k: v.tolist() for k, v in p.items()})


def jobs():
    return json.loads((Path(__file__).parent / "results" / "sturdy_train.json").read_text(encoding="utf8"))


def run(row):
    """The attack that decides, with other random numbers and also longer sequences, and then the reading of the program."""
    t0, net = time.perf_counter(), H.system({k: np.array(v, float) for k, v in row["net"].items()})
    tries = [float(A.evolve(net, np.random.default_rng([row["seed"], len(row["task"]), i, 974]), A.MANY, A.ROUNDS, length)[1].max()) for i, length in enumerate((24,) * 4 + (48,) * 4)]
    x = Y.inputs(1000, 1000, np.random.default_rng([row["seed"], 975]))
    out = dict(attack=max(tries), tries=tries, long=float(A.errors(net, x).max()))
    out["passes"] = bool(row["good"] and out["attack"] <= LIMIT and out["long"] <= LIMIT)
    return Y.run(row) | out | dict(seconds=time.perf_counter() - t0)


def table(rows):
    for r in rows:
        print(f"{r['task']} seed {r['seed']} | passes {r['passes']} | error at random {r['error']:.3f}, in 1,000 steps {r['long']:.3f}, attack {r['attack']:.3f} | modes {r['modes']} table right {r.get('right_table')} variables {r.get('variables')} program at 1,000 steps {r.get('far_1000')} | {r['why']} | {r['seconds']:.0f} s")
    print("networks that pass:", sum(r["passes"] for r in rows), "of", len(rows), "| of them with the right program:", sum(bool(r["passes"] and r.get("right_table") and r["far_1000"] <= .1) for r in rows))


def proof_jobs():
    """First what must not be accepted: wrong programs of the networks that pass, and networks of 2 numbers that the attack breaks, with a right program. Then the networks that pass, with their own program."""
    nets = {(r["task"], r["seed"]): r["net"] for r in jobs()}
    rows = [r | dict(net=nets[r["task"], r["seed"]]) for r in json.loads((Path(__file__).parent / "results" / "sturdy.json").read_text(encoding="utf8"))]
    good = sorted((r for r in rows if r["passes"] and r.get("program")), key=lambda r: (r["task"], r["attack"]))
    small = [r for r in good if r["task"].endswith("2")]
    lend = next((r["program"] for r in good if r["right_table"]), None)
    out = [r | dict(case=w, program=M.changed(r["program"], w), config=SMALL[1]) for r in small for w in M.WRONG]
    if lend:
        out += [r | dict(case="broken by the attack", program=lend, config=SMALL[1]) for r in rows if r["task"].endswith("2") and r["attack"] > K.EPS]
    out += [r | dict(case="right", config=c) for c in SMALL for r in small]
    wide = [r for r in good if not r["task"].endswith("2")]
    return out + [r | dict(case="right", config=WIDE) for r in wide] + [r | dict(case="right", config=FINE) for r in wide if r["attack"] < .01]     # smaller cells only where there is most room


def again():
    """One network once more: its region closed with bound 0.108, but a run can have an error of 1.12e-12 and ETA was 1e-12. It was run with 2e-12, changed after seeing that."""
    return [r for r in proof_jobs() if (r["task"], r["seed"], r["config"]) == ("sturdy memory 4", 15, FINE)]


def prove(row):
    """The proof, and then real runs against it: none can pass the error proved."""
    K.LIMIT = row.get("limit") or (700. if row["task"].endswith("2") else 500.)      # so that all of them fit in one hour of the machine
    K.CONTROL = row.get("limit") or K.CONTROL
    out = K.run(row) | dict(attack=row["attack"], runs=None, contradiction=False)
    if out["bound"] is not None:
        out["runs"] = M.runs({k: np.array(v, float) for k, v in row["net"].items()}, row["program"], np.random.default_rng([row["seed"], 976]))
        out["contradiction"] = bool(out["runs"] > out["bound"])
    return out


def proof_table(rows):
    K.table(rows)
    for r in rows:
        if r["bound"] is not None:
            print(f"{r['task']} seed {r['seed']} {r['case']}: proved for ever {r['bound']:.4f}, attack {r['attack']:.4f}, real runs {r['runs']:.4f}, contradiction {r['contradiction']}")
    for case in dict.fromkeys(r["case"] for r in rows):
        mine = [r for r in rows if r["case"] == case]
        print(f"{case}: accepted {len({(r['task'], r['seed']) for r in mine if r['proved']})} of {len({(r['task'], r['seed']) for r in mine})} networks")
