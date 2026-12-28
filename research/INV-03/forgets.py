"""INV-03 (theory/UNIVERSAL.md): does the answer forget? For the same last n inputs, the largest difference found between the answers after two different memories: any inside the limits, and real ones.
Half of it is the least distance that any table of the last n inputs can have: over 0.15, no such table exists, with any method. It is found by trying, so it is a bound from below.
Usage: python forgets.py sealed_dev series_eval"""
import json
import sys
from multiprocessing import Pool

import numpy as np

import decompile as D
from gates import limits, play1

LONG = [1, 2, 3, 4, 6, 8, 12, 20]


def look(r):
    net, rng = tuple(np.array(q) if isinstance(q, list) else q for q in r["net"]), np.random.default_rng(0)
    m, size, seqs, mems = len(net[7]), limits(net), 1500, 60
    out = {}
    for name in ("any", "real"):
        if name == "any" and not np.isfinite(size).all():
            continue
        if name == "any":
            h = rng.uniform(-1.4, 1.4, (seqs * mems, m)).clip(-1, 1) * size
        else:
            h = np.tile(net[7], (seqs * mems, 1))
            push = rng.uniform(-1.4, 1.4, len(h)).clip(-1, 1)
            for t in range(40):
                h = play1(net, h, np.where(rng.random(len(h)) < .5, push, rng.uniform(-1.4, 1.4, len(h)).clip(-1, 1)))
        far = []
        keep = np.where(rng.random((seqs, 1)) < .5, rng.uniform(-1, 1, (seqs, 1)), 9.)                   # half of the sequences say always the same
        for n in LONG:
            x = np.where(keep < 5, keep, rng.uniform(-1.4, 1.4, (seqs, n)).clip(-1, 1))
            g = h
            for t in range(n):
                g = play1(net, g, np.repeat(x[:, t], mems))
            y = (g @ net[5]).reshape(seqs, mems)
            far.append(round(float((y.max(1) - y.min(1)).max()) / 2, 3))
        out[name] = far
    return dict(kind=r["kind"], seed=r["seed"], text=r["text"]) | out


if __name__ == "__main__":
    rows = [r for f in sys.argv[1:] for r in json.loads((D.RESULTS / f"{f}.json").read_text(encoding="utf8"))]
    with Pool() as P:
        for q in P.imap(look, rows):
            print(json.dumps(q), flush=True)
