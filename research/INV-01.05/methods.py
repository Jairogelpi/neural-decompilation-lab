"""INV-01.05 methods and scores. Coefficients are {sorted tuple of components: value} in the Walsh basis (-1)^{|S∩x|}."""
import itertools
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "INV-01.04"), str(HERE / "third_party"), str(HERE.parents[1] / "src")]
import bench as b04  # noqa: E402

TAU, T_SPEX, BS = 0.01, 5, (3, 4, 5, 6, 7)
LASSO_ALPHAS = np.logspace(-6, -1, 20)                 # Epistatic Circuits, modal_sparse_walsh_validation.py


# ---------------------------------------------------------------- planted functions

def planted(cell, seed):
    rng = b04.rng_for(seed, 105, *key(cell))
    if cell.get("gate"):
        S = tuple(sorted(int(i) for i in rng.choice(cell["n"], cell["gate"], replace=False)))
        sets = [c for k in range(len(S) + 1) for c in itertools.combinations(S, k)]
        coefs = np.array([(-1) ** len(c) / 2 ** len(S) for c in sets])
        return b04.Planted(cell["n"], sets, coefs, 1.0, dict(gate=cell["gate"]))
    return b04.mode_e(cell["n"], rng, s2=cell["s2"], s3=2, e_tail=cell["e_tail"], dense=cell["dense"])


def key(cell):
    return (cell["n"], cell["s2"], round(cell["e_tail"] * 1e6), round(cell["dense"] * 1e6), cell.get("gate", 0))


def truth(f):
    return {tuple(sorted(int(i) for i in S)): float(c) for S, c in zip(f.supports, f.coefs)}


# ---------------------------------------------------------------- recovery

def spex(f, n, bs, seed):
    """{b: (coefs, evaluations requested, unique masks, crash message or None)}, one nested sample for every b, as in the authors' sampling_strategy."""
    import spex_support_recovery as sr
    np.random.seed(int(b04.rng_for(seed, 105, 5).integers(2 ** 32)))     # sparse_transform draws from the global state
    signal, evals = sr.sampling_strategy(lambda X: f(np.asarray(X).astype(np.int8)), min(bs), max(bs), n, None, t=T_SPEX)
    out = {}
    for b in bs:
        step = 2 ** (max(bs) - b)
        masks = np.concatenate([np.asarray(q)[::step] for rows in signal.all_queries for q in rows]).astype(np.uint8)
        unique = len(np.unique(np.packbits(masks, axis=1), axis=0))
        error, coefs = None, {}
        try:
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                raw = sr.support_recovery("soft", signal, b, t=T_SPEX)
            coefs = {tuple(int(i) for i in np.flatnonzero(k)): float(c) for k, c in raw.items()}
        except (TypeError, AttributeError, ImportError, NameError):
            raise                                   # broken interface or dependency, not a failure of the method
        except Exception as e:                      # design §5: a crash is an empty support, never a dropped run
            error = f"{type(e).__name__}: {e}"
        if not all(math.isfinite(c) for c in coefs.values()):
            error, coefs = "non-finite coefficients", {}
        out[b] = (coefs, int(evals[b]), unique, error)
    return out


def low_sets(n, order):
    return [S for k in range(1, order + 1) for S in itertools.combinations(range(n), k)]


def design(X, order):
    """Walsh features of orders 1..order, columns in low_sets() order."""
    s = 1.0 - 2.0 * np.asarray(X)
    cols, idx, prev = [s], np.arange(s.shape[1])[:, None], s
    for _ in range(order - 1):
        pairs = [(r, j) for r in range(len(idx)) for j in range(idx[r, -1] + 1, s.shape[1])]
        r, j = np.array(pairs).T
        prev, idx = prev[:, r] * s[:, j], np.hstack([idx[r], j[:, None]])
        cols.append(prev)
    return np.hstack(cols)


def lasso_walsh(Phi, v):
    """The authors' recipe, unchanged. Returns (coefs, intercept, alpha, convergence warnings)."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LassoCV
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        m = LassoCV(alphas=LASSO_ALPHAS, cv=5, max_iter=10000, fit_intercept=True).fit(Phi, v)
    return m.coef_, float(m.intercept_), float(m.alpha_), sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def monte_carlo(Phi, v, centred=True):
    return Phi.T @ (v - v.mean() if centred else v) / len(v)


def ols(Phi, v):
    return np.linalg.lstsq(np.hstack([np.ones((len(v), 1)), Phi]), v, rcond=None)[0][1:]


# ---------------------------------------------------------------- scores

def score(est, true, orders):
    """Per order: support counts at |θ̂| ≥ TAU and at θ̂ ≠ 0, plus squared error and squared norm of the truth."""
    out = {}
    for k in orders:
        t = {S: c for S, c in true.items() if len(S) == k}
        e = {S: c for S, c in est.items() if len(S) == k}
        T = {S for S, c in t.items() if abs(c) >= TAU}
        row = dict(err2=sum((e.get(S, 0) - t.get(S, 0)) ** 2 for S in set(e) | set(t)), norm2=sum(c * c for c in t.values()), relevant=len(T))
        for name, cut in (("tau", TAU), ("raw", 1e-12)):
            P = {S for S, c in e.items() if abs(c) >= cut}
            row[name] = dict(tp=len(P & T), reported=len(P))
        out[str(k)] = row
    return out


def f1(tp, reported, relevant):
    return 2 * tp / (reported + relevant) if reported + relevant else 1.0


def nrmse(row):
    return math.sqrt(row["err2"] / row["norm2"]) if row["norm2"] else None
