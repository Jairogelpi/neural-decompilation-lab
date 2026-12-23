"""INV-02, exploratory: largest error of the five development networks of INV-01.07 over the whole of D, and whether the verifier certifies the true program.

The program is supplied, not discovered. Usage: modal run research/INV-02/modal_exploratory.py --what dev
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "INV-01.07"))
import nets as N
import verifier as V

A, B = ("x", 0), ("x", 1)
PROGRAM = ("if", [(2, ">", 0.0)], ("+", A, B), ("*", A, B))
DOMAIN = [([-1, -1, 0.2], [1, 1, 1]), ([-1, -1, -1], [1, 1, -0.2])]
RANGE = 4                                       # a + b goes from -2 to 2


def run(seed):
    net, rng = N.train("T1", seed), np.random.default_rng(41)
    error = lambda x: abs(N.output(net, x) - N.target("T1", x))
    x = N.inputs(rng, 400000)
    e = error(x)
    top, r = x[np.argsort(-e)[:400]], 0.1
    for _ in range(150):                        # random local search from the worst points, inside D
        c = np.clip(top + rng.normal(0, r, (20, *top.shape)), -1, 1)
        side = np.sign(top[:, 2])
        c[..., 2] = side * np.maximum(side * c[..., 2], 0.2)
        ce = error(c.reshape(-1, 3)).reshape(20, -1)
        best, k = ce.argmax(0), np.arange(len(top))
        up = ce[best, k] > error(top)
        top[up] = c[best, k][up]
        r *= 0.96
    found = float(error(top).max())
    row = dict(seed=seed, rmse=float(np.sqrt((e ** 2).mean())), found=found, found_share=found / RANGE, at=top[error(top).argmax()].tolist())
    for name, eps in (("eps_5pct", 0.05 * RANGE), ("eps_tight", 1.1 * found)):
        v = V.verify(net, PROGRAM, DOMAIN, eps, 40.0)
        row[name] = dict(eps=eps, status=v["status"], bound=float(v["bound"]) if "bound" in v else None, seconds=v["seconds"])
    return row

