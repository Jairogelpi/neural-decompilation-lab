"""INV-03 (theory/COMMON.md, section 18): programs out of networks that learned real measures, that nobody knows the law of.
How near has a program to be? The data do not say all of a network: another one that learned the same measures is at some distance from it, and that part is chance and not knowledge. So the limit is the distance to its nearest twin (the other kinds, trained with the same data).
And what is it worth? In the last 20 % of the series, that no network and no program has seen: the error of the network, of the program, and of two rivals that need no network.
Usage: python real.py '{"nets": "series_eval", "out": "real_dev"}'    (torch and statsmodels, cloud only)"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import ask
import sealed


def one(job):
    r, twins, seed = job
    torch.set_num_threads(1)
    t0, y = time.time(), sealed.series(r["rule"]["series"])
    ask.NATURAL[:] = [y[:int(.8 * len(y))]]                              # streams like the part that was seen
    net = ask.asked(r)
    x, w = ask.streams(np.random.default_rng(3), 4000, ask.LONG, 1)
    Y = net(x, w)
    twin = min(float(np.quantile(abs(Y - ask.asked(q)(x, w)).max(1), .999)) for q in twins)
    p = ask.rounded(ask.extract(net, 1, limit=max(ask.LIMIT, twin))[0])
    s, _ = ask.sampled(net, p, 1, seed)
    old = np.concatenate([y[:-1], [0.]])[None, :len(y) - 1], np.zeros((1, len(y) - 1), int)
    cut, error = int(.8 * len(y)), lambda v: float(np.sqrt(np.mean((v[cut:] - y[1:][cut:]) ** 2)))
    X = np.column_stack([np.ones(len(y) - 3), y[2:-1], y[1:-2], y[:-3]])
    line = np.r_[0, 0, X @ np.linalg.lstsq(X[:cut - 3], y[3:][:cut - 3], rcond=None)[0]]
    return dict(kind=r["kind"], series=r["rule"]["series"], seed=r["seed"], twin=round(twin, 4), worst=round(s["worst"], 4), usual=round(s["ordinary"], 4), terms=ask.size(p), numbers=p["numbers"], program=ask.text(p), unseen=len(y) - 1 - cut,
                network=round(error(net(*old)[0]), 4), extracted=round(error(ask.run(p, *old)[0]), 4), line=round(error(line), 4), same=round(error(y[:-1]), 4), seconds=round(time.time() - t0))


if __name__ == "__main__":
    job, where = json.loads(sys.argv[1]), Path(__file__).parent / "results"
    N, rows = json.loads((where / f"{job['nets']}.json").read_text(encoding="utf8")), []
    with Pool(job.get("threads", 16)) as P:
        for r in P.imap_unordered(one, [(r, [q for q in N if q["rule"] == r["rule"] and q["kind"] != r["kind"]], job.get("seed", 0)) for r in N], chunksize=1):
            rows.append(r)
            print({k: v for k, v in r.items() if k != "program"}, flush=True)
            (where / f"{job['out']}.json").write_text(json.dumps(sorted(rows, key=lambda r: (r["series"], r["kind"]))), encoding="utf8")
