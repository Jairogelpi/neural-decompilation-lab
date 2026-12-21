"""INV-01.04 benchmark: generator, estimators, certification and metrics (seeds 500-999 only)."""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "research" / "INV-01.04"
sys.path.insert(0, str(D)); sys.path.insert(0, str(ROOT / "src"))
import bench as b  # noqa: E402
from ndl import walsh as w  # noqa: E402

spec = importlib.util.spec_from_file_location("run_benchmark", D / "run_benchmark.py")
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)


def table(f):
    return f(w.masks(f.n).astype(np.int8))


# ---------------------------------------------------------------- generator

@pytest.mark.parametrize("seed", [500, 501, 502])
@pytest.mark.parametrize("kw", [dict(), dict(s2=0), dict(s2=20, s3=5), dict(e_tail=0.0), dict(e_tail=0.012)])
def test_mode_e_energies_and_bound(seed, kw):
    f = b.mode_e(10, b.rng_for(seed, 1), **kw)
    W = f.level_energy()
    assert math.isclose(W.sum(), b.T_ENERGY, abs_tol=1e-12)
    assert math.isclose(f.tail, kw.get("e_tail", 0.006), abs_tol=1e-12)
    assert f.bound <= 1 and np.abs(table(f)).max() <= f.bound + 1e-12
    assert len(set(f.supports)) == len(f.supports)


@pytest.mark.parametrize("n", [6, 8, 12])
def test_planted_matches_fwht(n):
    f = b.mode_e(n, b.rng_for(503, n), s2=5, s3=2) if n > 6 else b.mode_e(n, b.rng_for(503, n), s2=3, s3=2)
    c = w.fwht(table(f))
    for S, coef in zip(f.supports, f.coefs):
        assert math.isclose(c[sum(1 << i for i in S)], coef, abs_tol=1e-12)
    assert math.isclose(np.sum(c ** 2), f.level_energy().sum(), abs_tol=1e-12)


def test_dense_and_mode_a():
    f = b.mode_e(12, b.rng_for(504, 1), dense=0.002)
    assert math.isclose(f.tail, 0.006, abs_tol=1e-12) and f.bound <= 1
    a = b.mode_a(16, b.rng_for(504, 2), n_threshold=2)
    mags = sorted(abs(c) for S, c in a.low_order().items())
    assert mags.count(b.DELTA) == 2 and mags.count(0.08) == 7


@pytest.mark.parametrize("call", [lambda r: b.mode_e(32, r, s2=50), lambda r: b.mode_a(32, r, s2=8),
                                  lambda r: b.mode_e(6, r, dense=0.002), lambda r: b.mode_e(6, r, s3=21)])
def test_infeasible_configurations_raise(call):
    with pytest.raises(b.Infeasible):
        call(b.rng_for(505, 1))


# ---------------------------------------------------------------- U-statistic

@pytest.mark.parametrize("n,m,seed", [(3, 50, 510), (8, 200, 511), (20, 150, 512), (40, 120, 513)])
def test_gram_identity_matches_direct(n, m, seed):
    rng = b.rng_for(seed, 1)
    X = b.masks(rng, m, n)
    for v in (rng.uniform(-1, 1, m), b.mode_e(max(n, 6), rng)(np.pad(X, ((0, 0), (0, max(0, 6 - n)))))):
        g = b.GramU(n); g.update(X, v)
        assert math.isclose(g.tail(), b.tail_direct(X, v), rel_tol=1e-9, abs_tol=1e-12)


def test_gram_chunks_and_nested_budgets():
    n, rng = 12, b.rng_for(514, 1)
    f = b.mode_e(n, b.rng_for(514, 2))
    est, g = b.ustat_curve(f, n, [100, 400, 1000], b.rng_for(514, 3))
    X = b.masks(b.rng_for(514, 3), 1000, n)          # same stream, one call: same masks as the chunks
    for M, e in zip([100, 400, 1000], est):
        assert math.isclose(e, b.tail_direct(X[:M], f(X[:M])), rel_tol=1e-9, abs_tol=1e-12)


def test_ustat_unbiased():
    n, f = 8, b.mode_e(8, b.rng_for(515, 1), s3=3, e_tail=0.012)
    reps = [b.ustat_curve(f, n, [60], b.rng_for(515, 2, r))[0][0] for r in range(1500)]
    assert abs(np.mean(reps) - f.tail) < 4 * np.std(reps) / math.sqrt(len(reps))


# ---------------------------------------------------------------- chosen queries

def test_poly_tail_exact_on_exact_stability():
    f = b.mode_e(10, b.rng_for(520, 1), dense=0.002)
    c = w.fwht(table(f)); ev2 = float(np.mean(table(f) ** 2))
    g = lambda r: w.stab_exact(c, r)
    rho = 0.3
    assert math.isclose(b.poly_tail([-rho, 0, rho], [g(-rho), g(0), g(rho)], ev2),
                        w.tail_finite_diff(g(-rho), g(0), g(rho), ev2, rho), abs_tol=1e-12)
    nodes = b.cheb_nodes(10, 0.9)                     # degree n interpolation of a degree-n polynomial: exact
    assert math.isclose(b.poly_tail(nodes, [g(r) for r in nodes], ev2), f.tail, abs_tol=1e-8)


def test_counter_counts_evaluations_and_unique_masks():
    f = b.mode_e(6, b.rng_for(521, 1))
    cnt = b.Counter(f, track_unique=True)
    X = np.array([[0, 1, 0, 1, 0, 1]] * 3 + [[1] * 6], dtype=np.int8)
    cnt(X); cnt(X[:2])
    assert cnt.evals == 6 and cnt.unique == 2
    _, ev = b.chosen_query_tail(b.Counter(f), 6, [-0.3, 0, 0.3], 600, b.rng_for(521, 2))
    assert ev == 600


# ---------------------------------------------------------------- certification

def reference_logM(y, grid, alpha_p, c=b.C_CLIP):
    """Sequential hedged capital ½K⁺ + ½K⁻ on a grid with the same WSR bets (INV-01.03 lab 09 style)."""
    lp = np.zeros_like(grid); lm = np.zeros_like(grid)
    mu, s2, S, Q = 0.5, 0.25, 0.0, 0.0
    hist = []
    with np.errstate(divide="ignore"):
        cp, cm = c / grid, c / (1 - grid)
    for i, x in enumerate(y, 1):
        lam = math.sqrt(2 * math.log(2 / alpha_p) / (s2 * i * math.log(i + 1)))
        lp += np.log1p(np.minimum(lam, cp) * (x - grid)); lm += np.log1p(-np.minimum(lam, cm) * (x - grid))
        S += x; Q += (x - mu) ** 2; mu = (0.5 + S) / (i + 1); s2 = (0.25 + Q) / (i + 1)
        hist.append(np.logaddexp(lp, lm) - math.log(2))
    return np.array(hist)


def test_two_point_decisions_are_implied_by_reference_capital():
    n, rng = 3, b.rng_for(530, 1)
    f = b.mode_a(6, rng, s1=2, s2=1, s3=1)           # use 3 of its components below
    cert = b.TwoPointCert(n, 0.2)
    X = b.masks(b.rng_for(530, 2), 3000, n)
    v = f(np.pad(X, ((0, 0), (0, 3))))
    for k in range(0, 3000, 500):
        cert.update(X[k:k + 500], v[k:k + 500])
    Y = (v[:, None] * cert.chis(X) + 1) / 2
    grid = np.linspace(0, 1, 2001)
    checked = 0
    for j in range(cert.N):
        if cert.label[j] == 0:
            continue
        logM = reference_logM(Y[:, j], grid, cert.alpha_p)[cert.when[j] - 1]
        region = grid <= cert.dp if cert.label[j] == cert.REL and Y[:, j].mean() > 0.5 else \
            grid >= cert.dm if cert.label[j] == cert.REL else (grid <= cert.dm) | (grid >= cert.dp)
        assert np.all(logM[region] >= math.log(1 / cert.alpha_p) - 1e-9), j
        checked += 1
    assert checked >= 3


def test_threshold_coefficients_only_abstain_or_err():
    th = np.array([b.DELTA, -b.DELTA, 0.08, 0.0])
    for lab in (b.TwoPointCert.REL, b.TwoPointCert.NEG):
        errs = b.label_errors(np.full(4, lab), th)
        assert errs[0] and errs[1]
    assert not b.label_errors(np.zeros(4, dtype=np.int8), th).any()


def test_threshold_pairs_stay_undetermined():
    decided = 0
    for r in range(30):
        f = b.mode_a(10, b.rng_for(531, r), n_threshold=2)
        cert, th, _ = b.certify(f, 10, 0.05, 20_000, b.rng_for(531, 100 + r), f.low_order())
        decided += int((cert.label[np.abs(np.abs(th) - b.DELTA) < 1e-12] > 0).any())
    assert decided <= 3


def test_certified_family_error_is_rare_and_censoring_reported():
    errors = 0
    for r in range(40):
        f = b.mode_a(8, b.rng_for(532, r))
        cert, th, target = b.certify(f, 8, 0.2, 50_000, b.rng_for(532, 100 + r), f.low_order())
        errors += int(b.label_errors(cert.label, th).any())
        assert np.all(cert.label[target] > 0)
    assert errors <= 16                              # α = 0.2 over 40 runs: generous binomial bound
    f = b.mode_a(8, b.rng_for(532, 999))
    cert, th, target = b.certify(f, 8, 0.05, 50, b.rng_for(532, 998), f.low_order(), chunk=25)
    assert cert.t == 50 and not np.all(cert.label[target] > 0)
    assert np.all(b.labels_at(cert, 10) == np.where((cert.when > 0) & (cert.when <= 10), cert.label, 0))


def test_monotonicity_assertion_holds_and_inputs_checked():
    cert = b.TwoPointCert(4, 0.05)
    with pytest.raises(AssertionError):
        cert.update(np.zeros((2, 4), dtype=np.int8), np.array([1.5, 0.0]))


# ---------------------------------------------------------------- sparse fits

def test_ols_recovers_planted_low_order_without_tail():
    n = 6
    f = b.mode_e(n, b.rng_for(540, 1), s2=4, e_tail=0.0)
    X = w.masks(n).astype(np.int8)
    icpt, coefs = b.ols_fit(X, f(X))
    t0, vec = b.low_order_vector(n, f.low_order())
    assert math.isclose(icpt, t0, abs_tol=1e-12) and np.allclose(coefs, vec, atol=1e-12)
    assert math.isclose(b.fit_tail(float(np.mean(f(X) ** 2)), icpt, coefs), 0.0, abs_tol=1e-12)


def test_lasso_path_shapes_and_dense_cap():
    X = b.masks(b.rng_for(541, 1), 400, 8); f = b.mode_e(8, b.rng_for(541, 2))
    path = b.lasso_fit(X, f(X), [1e-3, 1e-4])
    assert len(path) == 2 and path[0][2].shape == (b.n2(8) - 1,)
    assert b.dense_design_ok(10 ** 5, 32) and not b.dense_design_ok(10 ** 6, 32) and not b.dense_design_ok(10 ** 3, 1000)


# ---------------------------------------------------------------- metrics

def test_m_eps_rule():
    B = [100, 1000, 10000, 100000]
    assert b.m_eps(B, [0.1, 0.05, 0.02, 0.03], 0.01) == (100000, True)
    m, c = b.m_eps(B, [0.1, 0.005, 0.02, 0.004], 0.01)          # non-monotone: last down-crossing
    assert not c and 10000 < m < 100000
    assert b.m_eps(B, [0.001] * 4, 0.01) == (100, False)
    m, c = b.m_eps(B, [0.1, 0.0316227766, 0.001, 0.0001], 0.01)   # log-log: halfway in 1000 → 10000
    assert not c and math.isclose(m, 1000 * 10 ** (1 / 3), rel_tol=1e-6)


def test_wilson_and_verdicts():
    L, U = b.wilson(25, 500)
    assert math.isclose(L, 0.0341, abs_tol=5e-4) and math.isclose(U, 0.0728, abs_tol=5e-4)
    assert b.coverage_verdict(25, 500, 0.05, 1) == "inconclusive"
    assert b.coverage_verdict(5, 500, 0.05, 1) == "conservative"
    assert b.coverage_verdict(60, 500, 0.05, 1) == "violation"
    assert b.coverage_verdict(40, 500, 0.05, 50) == "inconclusive"   # multiplicity widens the interval


def test_km_median():
    assert b.km_median([1, 2, 3, 4], [False] * 4) == 2
    assert b.km_median([1, 2, 3, 4], [False, True, True, True]) == math.inf
    lo, hi = b.paired_bootstrap(np.arange(50.0), np.arange(50.0) - 1, B=200)
    assert lo == hi == 1.0


def test_control_ladder_additive_logits():
    res = b.control_ladder(550, n_hidden=8)
    assert res["additive_linear/logit"]["energy_above_1"] < 1e-20
    assert res["additive_sigmoid/logit"]["energy_above_1"] < 1e-20
    assert res["additive_sigmoid/prob"]["energy_above_1"] > 0


# ---------------------------------------------------------------- seeds and guard

def test_seed_ranges_disjoint_and_tuning_tasks_use_tuning_seeds():
    assert max(b.TUNING_SEEDS) < 500 and b.EVAL_SEED_START >= 1000
    tasks = rb.make_tasks(rb.tuning_blocks(), lambda R: range(R), None)
    assert all(t[4] in b.TUNING_SEEDS for t in tasks)
    assert all(R <= 500 for _, _, R, _ in rb.eval_blocks().values())


def test_eval_refused_without_approval():
    r = subprocess.run([sys.executable, str(D / "run_benchmark.py"), "eval"], capture_output=True, text=True)
    assert r.returncode != 0 and "approval" in (r.stderr + r.stdout)


def test_every_eval_config_is_feasible():
    for name, (_, _, _, cfgs) in rb.eval_blocks().items():
        for cfg in cfgs:
            if "mech" in cfg:
                f = rb.func_for(500, cfg["mech"], cfg["n"])
                assert f.bound <= 1, (name, cfg)
