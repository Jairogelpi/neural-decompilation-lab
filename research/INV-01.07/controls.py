"""INV-01.07 revision 3: the four known-network controls. If any fails, the work stops before the trained networks.

Usage: python controls.py    (a few minutes, 4 processes)
"""
import json
from multiprocessing import Pool
from pathlib import Path

import common as C
import directions as D
import nets as N
import numpy as np

CASES = [("K1", 0, "both"), ("K1", 1, "gated"), ("K3", 2, "gated"), ("K4", 1, "correct0")]


def run(case):
    kind, layer, right = case
    net = N.hand_built(kind)[0]
    r = C.compare(net, layer, D.program(net, ("a+b", "a*b")), np.random.default_rng([13, layer]))
    s = {c: v["balanced"] for c, v in r["all"].items()}
    rival = max(v for c, v in s.items() if c != right)
    return dict(net=kind, layer=layer + 1, right=right, passed=bool(s[right] >= 0.95 and s[right] - rival > 0.05), score=s[right], best_rival=rival, **r)


if __name__ == "__main__":
    with Pool(4) as pool:
        rows = pool.map(run, CASES, chunksize=1)
    (Path(__file__).resolve().parent / "results" / "controls_r3.json").write_text(json.dumps(rows, indent=1), encoding="utf8", newline="\n")
    for r in rows:
        print(r["net"], r["layer"], r["right"], "PASS" if r["passed"] else "FAIL", {c: round(v["balanced"], 3) for c, v in r["all"].items()}, "apart %.2f" % r["share_apart"],
              r["apart"] and {c: round(v["balanced"], 3) for c, v in r["apart"].items()}, "gated classes differ by at most %.1e" % r["largest_gap_between_gated_classes"], {c: round(v, 4) for c, v in r["loss"].items()})
