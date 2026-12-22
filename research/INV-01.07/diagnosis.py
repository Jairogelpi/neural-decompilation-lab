"""INV-01.07 diagnosis (see DIAGNOSIS.md): the K1 failure, and learned linear directions. Development networks only; no T2 network and no evaluation seed.

Usage: python diagnosis.py    (about half an hour, 8 processes)
"""
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

import directions as D  # noqa: E402
import method as M  # noqa: E402
import nets as N  # noqa: E402

DEV, OPS = range(5), ("a+b", "a*b")
MAIN = ("select", "gated")                                         # form read in layers 1 and 2, fixed in the plan


def untrained(s, spread):
    net = N.init(np.random.default_rng([s, 1071]))
    W, b = net[-1]
    return net[:-1] + [(W * spread / N.output(net, N.inputs(np.random.default_rng(1), 4000)).std(), b)]


def part_a(job):
    """Labels with and without the maximum as a replacement value."""
    name, net, truth = job
    x, rows = N.inputs(np.random.default_rng(1), 2000), []
    for layer in range(2):
        for mode in ("pairs", "pairs+max"):
            lab, energy = M.labels(net, layer, x, mode)
            form = M.choose_form(lab, energy)
            s = M.battery(net, layer, lab, OPS, np.random.default_rng(3))[form]
            wrong = [(i, t, str(p)) for i, (t, p) in enumerate(zip(truth[layer], lab)) if t != p] if truth else None
            rows.append(dict(net=name, layer=layer + 1, mode=mode, form=form, gates=int((lab == "gate").sum()), wrong=wrong, **s))
    return rows


def part_b(job):
    name, net, layer, form, k, wrong = job
    prog = D.program(net, None if name.startswith("untrained") else OPS, wrong)
    R, loss = D.learn(net, layer, form, prog, k, np.random.default_rng([10, layer, k]))
    return dict(net=name, layer=layer + 1, form=form, k=k, wrong_program=wrong, loss=loss, **D.test(net, layer, form, prog, R, k, np.random.default_rng(11)))


def median(rows, nets, k, wrong, kind, key="balanced"):
    """Median over networks of the mean of the two layers, in the forms fixed in the plan."""
    v = [np.mean([r[kind][key] for r in rows if r["net"] == f"{nets}{s}" and r["k"] == k and r["wrong_program"] == wrong and r["form"] == MAIN[r["layer"] - 1]]) for s in DEV]
    return float(np.median(v))


if __name__ == "__main__":
    t0 = time.time()
    known = {k: N.hand_built(k) for k in ("K1", "K2", "K3")}
    spread = N.target("T1", N.inputs(np.random.default_rng(1), 4000)).std()
    with Pool(8) as pool:
        trained = {f"dev{s}": n for s, n in zip(DEV, pool.starmap(N.train, [("T1", s) for s in DEV]))}
        nets = {**trained, **{f"untrained{s}": untrained(s, spread) for s in DEV}}
        a = sum(pool.map(part_a, [(k, *v) for k, v in known.items()] + [(k, n, None) for k, n in trained.items()], chunksize=1), [])
        jobs = [(n, known[n][0], layer, f, k, False) for n, layer, f in (("K1", 0, "select"), ("K1", 1, "gated"), ("K3", 2, "gated")) for k in (1, 4, 8)]
        for name, net in nets.items():
            for layer in (0, 1):
                jobs += [(name, net, layer, f, 4, False) for f in D.ORDER if f != MAIN[layer]]
                jobs += [(name, net, layer, MAIN[layer], k, w) for k in (1, 4, 8) for w in (False, True)]
        b = []
        for r in pool.imap(part_b, jobs, chunksize=1):
            b.append(r)
            print(len(b), "of", len(jobs), round(time.time() - t0), "s", flush=True)
    summary = {f"k={k}": {f"{n}{' wrong program' if w else ''}": {f"{kind} {key}": median(b, n, k, w, kind, key) for kind in ("single", "pair") for key in ("balanced", "nrmse")}
                          for n in ("dev", "untrained") for w in (False, True)} for k in (1, 4, 8)}
    (Path(__file__).resolve().parent / "results" / "diagnosis.json").write_text(json.dumps(dict(seconds=time.time() - t0, summary=summary, k1_failure=a, directions=b), indent=1), encoding="utf8", newline="\n")
    for r in a:
        print(r["net"], r["layer"], r["mode"], r["form"], "score %.2f" % r["balanced"], "gates", r["gates"], "wrong", r["wrong"])
    print(json.dumps(summary, indent=1))
