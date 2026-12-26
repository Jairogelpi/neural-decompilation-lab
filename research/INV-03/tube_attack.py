"""INV-03 (theory/UNIVERSAL.md): try to break the proved distances. Written apart from the prover: only the net, the program or the table, and a search uphill on the sequence.
Usage: python tube_attack.py '{"nets": "sealed_eval", "log": "/path/of/the/lines/of/tube.py"}'"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import hidden as H
from gates import play1

LONG, RUNS, ROUNDS = 24, 400, 150


def outputs(net, x):
    h, y = np.tile(net[7], (len(x), 1)), []
    for t in range(x.shape[1]):
        h = play1(net, h, x[:, t])
        y.append(h @ net[5] + net[6])
    return np.array(y).T


def attack(job):
    row, line = job
    net, law, rng = tuple(np.array(q) if isinstance(q, list) else q for q in row["net"]), np.array(line["law"], float), np.random.default_rng(77)
    far = lambda x: abs(outputs(net, x) - H.run_alone(law, x)[1]).max(1)
    x = rng.uniform(-1.5, 1.5, (RUNS, LONG)).clip(-1, 1)
    best = far(x)
    first = best.max()
    for turn in range(ROUNDS):                                            # change some inputs of each sequence and keep what goes further
        size = rng.choice([.02, .1, .5, 2.], (RUNS, 1))
        y = np.clip(np.where(rng.random(x.shape) < rng.choice([.05, .2], (RUNS, 1)), x + size * rng.normal(size=x.shape), x), -1, 1)
        e = far(y)
        x, best = np.where((e > best)[:, None], y, x), np.maximum(e, best)
        if turn % 30 == 29:                                               # the worst ones are replaced by the best
            o = np.argsort(best)
            x[o[:RUNS // 2]], best[o[:RUNS // 2]] = x[o[RUNS // 2:]], best[o[RUNS // 2:]]
    return dict(kind=row["kind"], seed=row["seed"], proved=line["output"], by_chance=float(first), attacked=float(best.max()), broken=bool(best.max() > line["output"]))


if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    rows = {str(r["seed"]): r for r in json.loads((Path(__file__).parent / "results" / f"{job['nets']}.json").read_text(encoding="utf8"))}
    lines = [json.loads(q) for q in Path(job["log"]).read_text(encoding="utf8", errors="ignore").splitlines() if q.startswith("{")]
    with Pool() as P:
        out = P.map(attack, [(rows[str(q["seed"])], q) for q in lines if q["answer"] == "proved"], chunksize=1)
    for q in out:
        print(json.dumps(q))
    print(len(out), "attacked,", sum(q["broken"] for q in out), "broken; largest part of the proved distance that was reached:", max([q["attacked"] / q["proved"] for q in out], default=0))
