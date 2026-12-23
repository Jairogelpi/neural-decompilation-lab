"""INV-02, step 3: B, D and E on K1-K6 and on the development networks (see STEP3.md). Usage: modal run research/INV-02/modal_exploratory.py --what step3"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "INV-01.07"))
import nets as N
import search as S

DOMAIN = [([-1, -1, 0.2], [1, 1, 1]), ([-1, -1, -1], [1, 1, -0.2])]
KNOWN = [f"K{i}" for i in range(1, 7)]
JOBS = [(n, m, e, s) for n in KNOWN for m in "BDE" for e in (0.05, 0.01) for s in range(3)] + [(d, m, 0.05, s) for d in range(5) for m in "BDE" for s in range(3)]


def network(name):
    return N.train("T1", name) if isinstance(name, int) else N.hand_built(name)[0]


def recovered(r):
    """Certified, right operations on both sides and a threshold in the gap."""
    if r["reason"] != "certified":
        return False
    x = S.sample(DOMAIN, 2000, np.random.default_rng(7))
    return bool(abs(S.value(r["program"], x) - N.target("T1", x)).max() < 1e-9)


def run(job):
    name, method, share, seed = job
    net = network(name)
    r = S.discover(net, DOMAIN, 4 * share, method, seed)
    t = np.array([t for i, t in S.folds(net, -np.ones(3), np.ones(3)) if i == 2])
    return dict(net=name if isinstance(name, str) else f"dev{name}", method=method, eps=4 * share, seed=seed, recovered=recovered(r), **r,
                folds_on_c=len(t), folds_in_gap=int((abs(t) < 0.2).sum()))


def same_function(_):
    """Largest difference between the outputs of K1-K6 on the domain."""
    x = S.sample(DOMAIN, 200000, np.random.default_rng(8))
    y = np.array([N.output(network(k), x) for k in KNOWN])
    return float(np.ptp(y, axis=0).max())
