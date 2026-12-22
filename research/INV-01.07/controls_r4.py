"""INV-01.07 revision 4: controls on hand-built networks. If any fails with k = 4, the work stops before the trained networks.

Usage: python controls_r4.py    (a few minutes, 8 processes)
"""
import json
from multiprocessing import Pool
from pathlib import Path

import nets as N
import numpy as np
import stored as S

# network, layer index, side of c in use, is the other branch stored?
CASES = [("K1", 0, 1, True), ("K1", 0, -1, True), ("K5", 1, 1, False), ("K5", 1, -1, True), ("K6", 1, 1, True), ("K6", 1, -1, False)]


def run(job):
    kind, layer, sign, stored, k = job
    net = N.hand_built(kind)[0]
    R, loss = S.learn(net, layer, sign, "right", k, np.random.default_rng([14, layer, k]))
    r = S.test(net, layer, sign, "right", R, k, np.random.default_rng(15))
    return dict(net=kind, layer=layer + 1, unused="a*b" if sign > 0 else "a+b", stored=stored, k=k, passed=bool(r["score"] >= 0.80 if stored else r["score"] <= 0.50), loss=loss, **r)


if __name__ == "__main__":
    with Pool(8) as pool:
        rows = pool.map(run, [(*c, k) for k in (4, 1, 8) for c in CASES], chunksize=1)
    (Path(__file__).resolve().parent / "results" / "controls_r4.json").write_text(json.dumps(rows, indent=1), encoding="utf8", newline="\n")
    for r in rows:
        print("k", r["k"], r["net"], r["layer"], "unused", r["unused"], "stored" if r["stored"] else "NOT stored", "PASS" if r["passed"] else "FAIL",
              *(f"{q} {r[q]:.3f}" for q in ("loss", "score", "step1", "step2", "score_read_only", "cases")))
