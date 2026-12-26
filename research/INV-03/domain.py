"""Where is the program right? The proof of reach.py, not touched, with the inputs in [-TOP, TOP] in place of [-1, 1] (SHARP.md, section 20).
Usage: modal_exploratory.py --what domain

Prediction, written before the first run that could decide: 1202, 1210 and 1212 of damped swing are proved with 0.9 at level 0 or 1, and their wrong programs are rejected."""
import copy

import numpy as np

import reach as R

TOP, SEEDS = .9, (1202, 1210, 1212)
UNITS = np.array([TOP ** t.count(2) for t in R.S.H.powers(2)])[:, None]          # a program with the input measured in units of TOP


def smaller(net):
    """The same network with the input measured in units of TOP."""
    held, row, start, r = net
    row, W = copy.deepcopy(row), np.array(row["net"]["W"])
    W[-1] *= TOP
    return held, row | dict(net=row["net"] | dict(W=W.tolist())), start, r


def main():
    H, V, true = R.S.H, R.V, R.V.true_law
    olds = [n for n in R.undecided() if n[1]["task"] == "damped swing" and n[1]["seed"] in SEEDS]
    laws, nets, x = {n[1]["seed"]: UNITS * R.Z.program(n) for n in olds}, [smaller(n) for n in olds], H.inputs(2000, 60, np.random.default_rng(4))
    for old, new in zip(olds, nets):                                            # only the units change
        a, b = H.system(V.net(new[1])), H.system(V.net(old[1]))
        assert abs(H.play(a, H.begin(a, 2000), x)[1] - H.play(b, H.begin(b, 2000), TOP * x)[1]).max() < 1e-9
        assert abs(H.run_alone(laws[new[1]["seed"]], x)[1] - H.run_alone(R.Z.program(old), TOP * x)[1]).max() < 1e-9
    print("units checked", flush=True)
    R.Z.program, V.true_law = lambda net: laws[net[1]["seed"]], lambda task: UNITS * true(task)
    R.main("domain", lambda: nets, seconds=1500., each=500.)
