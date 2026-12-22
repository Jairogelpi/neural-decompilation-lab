"""INV-01.07 pilot: hand-built controls K1-K3, five development networks of task T1 and five untrained ones. No T2 network and no evaluation seed.

Usage: python pilot.py    (about 10 minutes, 8 processes)
"""
import json
import os
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import method as M  # noqa: E402
import nets as N  # noqa: E402

DEV = range(5)
OUT = Path(__file__).resolve().parent / "results"


def analyse(job):
    """The method, its two baselines and random groups, on every hidden layer."""
    name, net, truth = job
    x = N.inputs(np.random.default_rng(1), 2000)
    ops, rows = M.find_ops(net, x), []
    for layer in range(len(net) - 1):
        for mode in ("pairs", "single", "activation", "random"):
            lab, energy = M.labels(net, layer, x, "pairs" if mode == "random" else mode)
            form = M.choose_form(lab, energy)
            if mode == "random":
                lab = np.random.default_rng(2).permutation(lab)
            s = M.battery(net, layer, lab, ops, np.random.default_rng(3))
            rows.append(dict(net=name, layer=layer + 1, mode=mode, form=form, chosen=s[form], forms={f: v["balanced"] for f, v in s.items()}, labels=dict(Counter(lab.tolist())),
                             wrong=[(i, t, str(p)) for i, (t, p) in enumerate(zip(truth[layer], lab)) if t != p] if truth and mode != "random" else None))
    return dict(net=name, rmse=N.rmse(net, "T1"), ops=ops, rows=rows)


def best(job):
    name, net, layer, form = job
    rng = np.random.default_rng(4)
    ops = M.find_ops(net, N.inputs(rng, 2000))
    lab = M.best_partition(net, layer, ops, form, rng)
    return dict(net=name, layer=layer + 1, form=form, **M.battery(net, layer, lab, ops, np.random.default_rng(5))[form])


def k3_directions():
    """K3, third layer: interchange along the known directions of each branch, instead of whole units.
    Undoing the known rotation gives exactly the second layer of K1, so the test is run there."""
    net = N.hand_built("K3")[0]
    Q, bias = net[2]
    k1, truth = N.hand_built("K1")
    x = N.inputs(np.random.default_rng(6), 2000)
    undone = (N.hidden(net, x)[2] - bias) @ Q.T
    assert np.allclose(undone, N.hidden(k1, x)[1], atol=1e-9)
    return M.battery(k1, 1, np.array(truth[1]), ("a+b", "a*b"), np.random.default_rng(5))["gated"]


if __name__ == "__main__":
    t0 = time.time()
    forms = [f for f in M.FORMS if f != "opaque"]
    known = {k: N.hand_built(k) for k in ("K1", "K2", "K3")}
    with Pool(8) as pool:
        dev = pool.starmap(N.train, [("T1", s) for s in DEV])
        jobs = [(k, *v) for k, v in known.items()] + [(f"dev{s}", n, None) for s, n in zip(DEV, dev)] + [(f"untrained{s}", N.init(np.random.default_rng([s, 1071])), None) for s in DEV]
        res = pool.map(analyse, jobs, chunksize=1)
        bjobs = [(k, known[k][0], layer, f) for k, layer in (("K1", 0), ("K1", 1), ("K2", 0), ("K3", 2)) for f in forms]
        bjobs += [(f"dev{s}", n, layer, f) for s, n in zip(DEV, dev) for layer in (0, 1) for f in forms]
        top = pool.map(best, bjobs, chunksize=1)
    OUT.mkdir(exist_ok=True)
    (OUT / "pilot.json").write_text(json.dumps(dict(seconds=time.time() - t0, cut=M.CUT, k3_known_directions=k3_directions(), method=res, best_partition=top), indent=1), encoding="utf8", newline="\n")

    for r in res:
        print(f"{r['net']}: rmse {r['rmse']:.4f} {r['ops']}")
        for q in r["rows"]:
            print(f"   layer {q['layer']} {q['mode']:10s} {q['form']:14s} score {q['chosen']['balanced']:.2f} nrmse {q['chosen']['nrmse']:.2f} wrong {None if q['wrong'] is None else len(q['wrong'])} {q['labels']}")
    for key in sorted({(b["net"], b["layer"]) for b in top}):
        print("best partition", *key, {b["form"]: (round(b["balanced"], 2), round(b["nrmse"], 2)) for b in top if (b["net"], b["layer"]) == key})
    print("seconds", round(time.time() - t0))
