"""INV-01.07, exploratory: can we tell apart programs with the same output by how the output is really added up? Nothing is learned and nothing is intervened on.

The output is a sum over the units of the last hidden layer: N(x) = const + sum_i v_i h_i(x). A program whose last step is `part + rest` needs a group of units whose
contributions add up to `part`. The smallest possible largest error over ALL groups is bounded below by a linear program: give each unit a share in [0, 1].
`used` = shares in [0, 1] of what each unit really adds to the output. `present` = any linear reading of the layer. Both on a finite set of points, so both are lower bounds
of the largest error over the whole domain: a large value refutes the program for that layer; a small one confirms nothing.
Usage: modal run research/INV-02/modal_exploratory.py --what shares"""
import numpy as np
from scipy.optimize import linprog

import nets as N

PARTS = {  # the same function, added up in different ways; g = 1 if c > 0
    "A: if c then a+b else a*b": lambda a, b, g: g * (a + b),
    "B: a*b + (if c then a+b-a*b)": lambda a, b, g: a * b,
    "C: a+b + (if not c then a*b-a-b)": lambda a, b, g: a + b,
    "wrong: a*b while c": lambda a, b, g: g * a * b}
JOBS = [f"K{i}" for i in range(1, 7)] + list(range(5)) + [f"untrained{s}" for s in range(3)]


def points(rng, n=1500):
    """Random points, and points with coordinates at the ends of their range."""
    x = N.inputs(rng, n)
    y = N.inputs(rng, n)
    y[:, :2] = np.where(rng.random((n, 2)) < .6, np.sign(y[:, :2]), y[:, :2])
    y[:, 2] = np.where(rng.random(n) < .6, np.sign(y[:, 2]) * rng.choice([.2, 1], n), y[:, 2])
    return np.vstack([x, y])


def fit(M, y, low, high):
    """min over s in [low, high] and a constant of max |M s + const - y|."""
    M = M[:, abs(M).max(0) > 1e-12]
    n, d = M.shape
    one = np.ones((n, 1))
    A = np.vstack([np.hstack([M, one, -one]), np.hstack([-M, -one, -one])])
    r = linprog(np.r_[np.zeros(d + 1), 1], A, np.r_[y, -y], bounds=[(low, high)] * d + [(None, None), (0, None)], method="highs")
    return float(r.fun) if r.status == 0 else None


def run(name):
    if isinstance(name, int):
        net = N.train("T1", name)
    elif name.startswith("untrained"):
        net = N.init(np.random.default_rng([int(name[-1]), 107]))
    else:
        net = N.hand_built(name)[0]
    x = points(np.random.default_rng(11))
    h, v = N.hidden(net, x)[-1], net[-1][0][:, 0]
    a, b, g = x[:, 0], x[:, 1], (x[:, 2] > 0) * 1.0
    return dict(net=str(name), error_of_the_network=float(abs(N.output(net, x) - N.target("T1", x)).max()),
                parts={k: dict(used=fit(h * v, f(a, b, g), 0, 1), present=fit(h, f(a, b, g), None, None), size=float(np.ptp(f(a, b, g)) / 2)) for k, f in PARTS.items()})
