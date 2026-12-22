"""INV-01.05 Phase A tasks (design §4). One record per (cell, seed, method, budget); SPEX covers its five budgets in one task."""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import methods as m  # noqa: E402

RESULTS = HERE / "results"
PILOT_SEEDS, EVAL_SEEDS = range(0, 10), range(2000, 2100)
_c = dict(n=32, s2=5, e_tail=0.006, dense=0.0)
CELLS = dict(centre=_c, n64=dict(_c, n=64), n128=dict(_c, n=128), s2_1=dict(_c, s2=1), s2_20=dict(_c, s2=20),
             tail_0=dict(_c, e_tail=0.0), tail_012=dict(_c, e_tail=0.012), dense=dict(_c, dense=0.002),
             and5=dict(_c, s2=0, e_tail=0.0, gate=5))
SPEX_UNIT = {32: 84, 64: 108, 128: 123}                 # evaluations = unit · 2^b (SPEX Table 2; checked against the library)
SMALL = (100, 200, 400)
CODE = ("methods.py", "run_phase_a.py", "requirements.txt", "third_party/spex_support_recovery.py",
        "../INV-01.04/bench.py", "../../src/ndl/walsh.py", "../../requirements.txt")


def budgets(n):
    return list(SMALL) + [SPEX_UNIT[n] * 2 ** b for b in m.BS]


def tasks(seeds):
    for cell, cfg in CELLS.items():
        for seed in seeds:
            yield (cell, seed, "spex", 0)
            for M in budgets(cfg["n"]):
                yield (cell, seed, "lasso2", M)
                if cell == "centre":
                    yield (cell, seed, "lasso3", M)


def version():
    h = hashlib.sha256()
    for p in CODE:
        h.update((HERE / p).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def peak_mb():
    sys.path.insert(0, str(HERE.parent / "INV-01.04"))
    import run_benchmark
    return run_benchmark.peak_rss_mb()


def run(task):
    """List of records of one task."""
    cell, seed, method, M = task
    cfg = CELLS[cell]
    n, f = cfg["n"], m.planted(cfg, seed)
    true = m.truth(f)
    base = dict(cell=cell, seed=seed, method=method, version=version())
    t0 = time.process_time()
    if method == "spex":
        recs = []
        for b, (est, evals, unique, error) in m.spex(f, n, m.BS, seed).items():
            assert evals == SPEX_UNIT[n] * 2 ** b, (n, b, evals)
            recs.append(dict(base, M=evals, unique=unique, error=error, scores=m.score(est, true, (1, 2, 3)), n_terms=len(est)))
        cpu = time.process_time() - t0                  # sampling, decoding and scoring of the five budgets together
        return [dict(r, cpu_s=cpu, peak_mb=peak_mb()) for r in recs]
    order = int(method[-1])
    X = m.b04.masks(m.b04.rng_for(seed, 105, *m.key(cfg), 1), M, n)
    v, Phi = f(X), m.design(X, order)
    coef, _, alpha, warned = m.lasso_walsh(Phi, v)
    sets = m.low_sets(n, order)
    est = {sets[i]: float(coef[i]) for i in np.flatnonzero(coef)}
    return [dict(base, M=M, unique=len(np.unique(X, axis=0)), error=None, alpha=alpha, warnings=warned,
                 scores=m.score(est, true, range(1, order + 1)), n_terms=len(est), cpu_s=time.process_time() - t0, peak_mb=peak_mb())]


def failed(task, reason):
    """Record of a task that timed out or died: an empty support (design §5)."""
    cell, seed, method, M = task
    n, true = CELLS[cell]["n"], m.truth(m.planted(CELLS[cell], seed))
    orders = (1, 2, 3) if method == "spex" else range(1, int(method[-1]) + 1)
    Ms = budgets(n)[len(SMALL):] if method == "spex" else [M]
    return [dict(cell=cell, seed=seed, method=method, version=version(), M=k, unique=None, error=reason,
                 scores=m.score({}, true, orders), n_terms=0, cpu_s=None, peak_mb=None) for k in Ms]


def load(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []
