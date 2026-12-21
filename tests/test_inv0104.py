"""INV-01.04 benchmark: generator, estimators, certification and metrics (seeds 500-999 only)."""
import importlib.util
import json
import math
import shutil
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

spec_an = importlib.util.spec_from_file_location("analyze", D / "analyze.py")
an = importlib.util.module_from_spec(spec_an); spec_an.loader.exec_module(an)
TUNING = json.loads((D / "results" / "tuning.json").read_text())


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
    path, diag = b.lasso_fit(X, f(X), [1e-3, 1e-4])
    assert len(path) == 2 and path[0][2].shape == (b.n2(8) - 1,) and "convergence_warnings" in diag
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
    assert all(t[3] in b.TUNING_SEEDS for t in tasks)
    assert all(R <= 500 for _, R, _ in rb.eval_blocks().values())


def test_eval_refused_without_approval():
    r = subprocess.run([sys.executable, str(D / "run_benchmark.py"), "eval"], capture_output=True, text=True)
    assert r.returncode != 0 and "approval" in (r.stderr + r.stdout)


def test_every_eval_config_is_feasible():
    for name, (_, _, cfgs) in rb.eval_blocks().items():
        for cfg in cfgs:
            if "mech" in cfg:
                f = rb.func_for(500, cfg["mech"], cfg["n"])
                assert f.bound <= 1, (name, cfg)



# ---------------------------------------------------------------- Addendum 4: streams, pairing, timing, safety

@pytest.mark.parametrize("n", [6, 10, 16, 64, 100])
def test_masks_do_not_depend_on_chunking(n):
    A = b.masks(b.rng_for(560, n), 1000, n)
    r = b.rng_for(560, n)
    C = np.vstack([b.masks(r, 329, n), b.masks(r, 671, n)])
    assert np.array_equal(A, C) and abs(A.mean() - 0.5) < 0.03


def test_chosen_queries_do_not_depend_on_chunking(monkeypatch):
    f = b.mode_e(10, b.rng_for(561, 1))
    e1, _ = b.chosen_query_tail(f, 10, [-0.3, 0, 0.3], 3000, b.rng_for(561, 2))
    monkeypatch.setattr(b, "chunk_size", lambda n: 97)
    e2, _ = b.chosen_query_tail(f, 10, [-0.3, 0, 0.3], 3000, b.rng_for(561, 2))
    assert math.isclose(e1, e2, rel_tol=1e-12, abs_tol=1e-15)       # same pairs; only summation order differs


def test_random_sample_methods_share_masks():
    blocks = rb.eval_blocks()
    cert = blocks["q5_cert"][2][3]; point = blocks["q5_point"][2][3]; lasso = blocks["pr3_lasso"][2][0]
    a01 = blocks["q5_cert"][2][-1]
    streams = [b.masks(rb.mask_stream(562, c["mech"], 32), 50, 32) for c in (cert, point, lasso, a01)]
    assert all(np.array_equal(streams[0], s) for s in streams[1:])
    ust = blocks["q12_ustat"][2][3]; q3c = blocks["q3"][2][2]; q4c = blocks["q4"][2][3]
    s2 = [b.masks(rb.mask_stream(562, c["mech"], 32), 50, 32) for c in (ust, q3c, q4c)]
    assert all(np.array_equal(s2[0], s) for s in s2[1:])
    assert not np.array_equal(streams[0], s2[0])            # different functions → different streams


def test_cert_exact_and_executed_times():
    f = b.mode_a(10, b.rng_for(563, 1))
    cert, th, target = b.certify(f, 10, 0.05, 100_000, b.rng_for(563, 2), f.low_order(), chunk=2000)
    exact, executed = b.cert_times(cert, target)
    assert exact == cert.when[target].max() and exact <= executed and executed % 2000 == 0
    assert executed - exact < 2000
    small, _, tg = b.certify(f, 10, 0.05, 40, b.rng_for(563, 2), f.low_order(), chunk=20)
    assert b.cert_times(small, tg) == (None, 40)


def test_lasso_intercept_with_uncentred_features():
    rng = b.rng_for(564, 1)
    X = (rng.random((4000, 6)) < 0.8).astype(np.int8)       # biased sample: features far from mean 0
    v = 0.3 + 0.2 * (1 - 2.0 * X[:, 0])
    (alpha, icpt, coefs), = b.lasso_fit(X, v, [1e-7])[0]
    assert abs(icpt - 0.3) < 1e-3 and abs(coefs[0] - 0.2) < 1e-3


def test_ols_chunked_equals_lstsq():
    X = b.masks(b.rng_for(565, 1), 900, 7); v = b.mode_e(7, b.rng_for(565, 2))(X) + 0.01 * b.rng_for(565, 3).normal(size=900)
    i1, c1 = b.ols_fit(X, v, chunk=128)
    Phi = np.hstack([np.ones((900, 1)), b.design(X)])
    beta = np.linalg.lstsq(Phi, v, rcond=None)[0]
    assert math.isclose(i1, beta[0], abs_tol=1e-10) and np.allclose(c1, beta[1:], atol=1e-10)


def test_m_eps_with_zero_rmse():
    m, c = b.m_eps([100, 1000, 10000], [0.1, 0.02, 0.0], 0.01)
    assert not c and 1000 < m < 10000 and math.isfinite(m)


def test_tuning_ties_go_to_largest_alpha():
    sc = {a: 0.0 for a in rb.LASSO_ALPHAS}
    assert rb.argmin_first(sc, sorted(rb.LASSO_ALPHAS, reverse=True)) == max(rb.LASSO_ALPHAS)
    assert rb.argmin_first({0.1: 2.0, 0.3: 1.0, 0.5: 1.0}, [0.1, 0.3, 0.5]) == 0.3
    assert rb.argmin_first({4: -3.0, 6: -5.0, 8: -4.0}, [4, 6, 8]) == 6          # negative scores (log RMSE)


def test_worker_admission_and_cap():
    assert rb.admitted_workers(10, 750, avail=100_000) == rb.MAX_WORKERS
    assert rb.admitted_workers(6, 750, avail=1800) == 1
    assert rb.admitted_workers(6, 1400, avail=1800) == 0
    r = subprocess.run([sys.executable, str(D / "run_benchmark.py"), "tune", "--workers", "7"], capture_output=True, text=True)
    assert r.returncode != 0 and "capped" in r.stderr + r.stdout


def test_resume_refuses_mixed_versions(tmp_path):
    (tmp_path / "x.jsonl").write_text(json.dumps(dict(block="x", config=0, seed=0, version="old")) + "\n")
    task = ("x", 0, {}, 0, None, "t_control", "new")
    with pytest.raises(SystemExit, match="version"):
        rb.run_tasks([task], tmp_path, 1)


def test_task_records_carry_metadata_and_timing():
    cfg = dict(rb.eval_blocks()["q3"][2][0]); cfg["budgets"] = [100, 1000]
    tun = {"lasso_alpha_E": {"100": 1e-3, "1000": 1e-3}}
    rec = rb.t_q3(cfg, 566, tun)
    for k in ("truth", "l1", "levels", "meta", "unique", "evals", "times", "lasso_diag", "ols_est", "oracle_k_prec",
              "bonf_prec", "lasso_single_times", "lasso_single_est"):
        assert k in rec
    assert "1000" in rec["ols_est"] and "100" not in rec["ols_est"]       # OLS only when M ≥ N₂
    assert set(rec["times"][0]) == {"wall_s", "cpu_s"}


def test_analysis_runs_on_budget_records(tmp_path, monkeypatch):
    src = D / "results" / "budget"
    if not (src / "q5_cert.jsonl").exists():
        pytest.skip("no budget records")
    monkeypatch.setattr(an, "B_CELLS", 500)
    args = ["--src", str(src), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="17701 missing"):       # tuning seeds are not the evaluation (A06)
        an.main(args)
    assert not (tmp_path / "out").exists()
    d = an.main(args + ["--diagnostic"])
    assert d["mode"] == "diagnostic" and d["integrity_problems"]
    for name in ("q1.json", "q3.json", "q4.json", "q5.json", "control.json", "verdicts.json"):
        text = (tmp_path / "out" / name).read_text()
        assert not any(f'"{word}"' in text for word in ("confirmed", "refuted", "violation", "conservative", "inconclusive"))
        json.loads(text, parse_constant=an._reject_constant)
    monkeypatch.setattr(an, "check_records", lambda *a: [])      # the final path, on records that would be complete
    v = an.main(args)
    assert v["mode"] == "final"
    assert all(v[f"Pr{i}"]["verdict"] in ("confirmed", "refuted", "inconclusive") for i in range(1, 8))
    prov = v["provenance"]
    assert len(prov["analysis_hash"]) == 12 and prov["analysis_env"]["sklearn"] and prov["record_versions"]


def test_records_hash_covers_requirements(tmp_path, monkeypatch):
    h1 = rb.version_hash(None)
    req = ROOT / "requirements.txt"
    fake = tmp_path / "requirements.txt"; fake.write_text(req.read_text() + "\n# changed\n")
    monkeypatch.setattr(rb, "HERE", tmp_path / "a" / "b")
    (tmp_path / "a" / "b").mkdir(parents=True)
    for p in ("bench.py", "run_benchmark.py"):
        (tmp_path / "a" / "b" / p).write_bytes((D / p).read_bytes())
    assert rb.version_hash(None) != h1


def test_bonferroni_support_is_not_oracle():
    th = np.zeros(b.n2(6)); th[1] = 0.3
    est = th.copy(); est[2] = 1e-4
    sel = rb.bonferroni_support(est, 0.3, 10_000, 6)
    assert sel[0] and not sel[1:].any()


# ---------------------------------------------------------------- Addendum 7: integrity, multiplicity, censoring

def planned_records():
    env = dict(an.rb.environment(), commit="c0", dirty=False)
    version = an.rb.version_hash(TUNING)
    return [dict(block=t[0], config=t[1], seed=t[3], version=version, env=env, blas_threads=1)
            for t in an.rb.make_tasks(an.rb.eval_blocks(), an.rb.eval_seeds, TUNING)]


def problems_of(recs, path):
    path.mkdir()
    for block in {r["block"] for r in recs}:
        (path / f"{block}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs if r["block"] == block))
    return an.check_records(path, TUNING)


def test_manifest_accepts_only_the_planned_evaluation(tmp_path):
    recs = planned_records()
    assert len(recs) == 17_701 and len({(r["block"], r["config"]) for r in recs}) == 52
    assert problems_of(recs, tmp_path / "ok") == []
    env = recs[0]["env"]
    cases = {
        "1 missing": recs[1:],
        "500 missing": [r for r in recs if r["block"] != "p5"],
        "1 duplicated": recs + recs[:1],
        "1 unexpected": recs + [dict(recs[0], seed=99)],
        "record versions": [dict(recs[0], version="old")] + recs[1:],
        "2 different environments": [dict(recs[0], env=dict(env, commit="c1"))] + recs[1:],
        "without a clean commit": [dict(r, env=dict(env, dirty=True)) for r in recs],
        "analysis runs with": [dict(r, env=dict(env, numpy="0")) for r in recs],
        "BLAS threads": [dict(recs[0], blas_threads=2)] + recs[1:],
        "unreadable": [dict(recs[0], est=math.nan)] + recs[1:],
    }
    for i, (expected, bad) in enumerate(cases.items()):
        assert any(expected in p for p in problems_of(bad, tmp_path / str(i))), expected


def test_manifest_rejects_another_tuning_file(tmp_path):
    problems_of(planned_records(), tmp_path / "r")
    other = dict(TUNING, m_point=dict(TUNING["m_point"], n32=418))
    assert any("record versions" in p for p in an.check_records(tmp_path / "r", other))
    assert an.check_tuning(TUNING, D / "results" / "tuning") == []
    assert an.check_tuning(other, D / "results" / "tuning") and an.check_tuning(TUNING, tmp_path)


def test_tuning_json_follows_from_its_records(tmp_path, monkeypatch):
    shutil.copytree(D / "results" / "tuning", tmp_path / "tuning")
    monkeypatch.setattr(rb, "RESULTS", tmp_path)
    again = json.loads(json.dumps(rb.summarize_tuning()))
    assert {k: v for k, v in again.items() if k != "version"} == {k: v for k, v in TUNING.items() if k != "version"}


def test_evaluation_requires_clean_commit():
    rb.require_clean(dict(commit="c0", dirty=False))
    for env in (dict(commit="c0", dirty=True), dict(commit="", dirty=False), dict(commit=None, dirty=None)):
        with pytest.raises(SystemExit, match="clean"):
            rb.require_clean(env)


def test_version_hash_ignores_line_endings(tmp_path, monkeypatch):
    hashes = []
    for name, eol in (("lf", b"\n"), ("crlf", b"\r\n")):
        here = tmp_path / name / "a" / "b"; here.mkdir(parents=True)
        for p, dst in ((D / "bench.py", here), (D / "run_benchmark.py", here), (ROOT / "requirements.txt", tmp_path / name)):
            (dst / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", eol))
        monkeypatch.setattr(rb, "HERE", here)
        hashes.append(rb.version_hash(None))
    assert hashes[0] == hashes[1]


INF = math.inf


@pytest.mark.parametrize("va,vb,interval,outcome", [
    ([INF] * 1000, [INF] * 1000, (-INF, INF), "unclear"),                          # everything censored
    ([1e4] * 1000, [INF] * 1000, (-INF, -2), "A"),                                 # only B censored: M_B ≥ 1e6
    ([INF] * 1000, [1e4] * 1000, (2, INF), "B"),                                   # only A censored
    ([1e4] * 1000, [1e5] * 500 + [INF] * 500, (-INF, -1), "A"),                    # finite and infinite, same sign
    ([1e5] * 1000, [1e4] * 500 + [INF] * 500, (-INF, 1), "unclear"),               # finite and infinite, sign flips
    ([1e4] * 900 + [INF] * 100, [1e5] * 900 + [INF] * 100, (-INF, INF), "unclear"),  # 10 % both censored
    ([1e4] * 990 + [INF] * 10, [1e5] * 990 + [INF] * 10, (-1, -1), "A"),           # 1 % both censored: below the tail
])
def test_log_diff_ci_with_censoring(va, vb, interval, outcome):
    lo, hi = an.log_diff_ci(np.array(va), np.array(vb))
    assert (lo, hi) == pytest.approx(interval) and an.sign_outcome(lo, hi) == outcome


def test_ci_never_drops_or_interpolates_undefined_replicates():
    x = np.arange(1.0, 2000.0)                                                      # B + 1 = 2000
    assert an.ci(x) == [50.0, 1950.0]
    assert an.ci(np.where(x > 1900, np.nan, x)) == [-INF, INF]                      # 5 % unknown on each side
    assert an.ci([]) == [-INF, INF] and an.ci(x[:20]) == [-INF, INF]                # tail not resolvable
    assert [an.jf(v) for v in (INF, -INF, math.nan, 1.5, None)] == ["inf", "-inf", "nan", 1.5, None]


def pr_cells(**changes):
    cells = [dict(n=n, eps=e, informative=e == 0.005, better="A", refutes=False)
             for n in an.PR12_NS for e in an.EPS_PRIMARY]
    cells[0].update(changes)
    return cells


def test_pr12_multiplicity_and_completeness():
    assert an.PR12_CELLS == 12
    verdict = lambda cells: an.pr_from_cells(cells, "X")["verdict"]
    assert verdict(pr_cells()) == "confirmed"
    assert verdict(pr_cells(better="B")) == "confirmed"          # marginal evidence in an uninformative cell only
    assert verdict(pr_cells(better="B", refutes=True)) == "refuted"
    assert verdict(pr_cells(informative=True, better="unclear")) == "inconclusive"
    assert verdict(pr_cells()[1:]) == "inconclusive" and verdict([]) == "inconclusive"
    d = np.random.default_rng(570).normal(2.4, 1, 10_000)         # significant alone, not among 12
    lo95, losim = (an.log_diff_ci(10 ** (3 + d / 10), np.full(10_000, 1e3), c)[0] for c in (0.95, 1 - 0.05 / 12))
    assert lo95 > 0 > losim


def pr5_inputs(M_cert, baseline="conservative", M_max=10 ** 6):
    names = [f"n{n}" for n in (6, 10, 16, 32, 64)]
    reps = np.full(2000, float(M_cert))
    km = {nm: (float(M_cert), reps, float(M_cert), reps, M_max) for nm in names}
    mreps = {nm: np.full(2000, float(TUNING["m_point"][nm])) for nm in names}
    rc = {nm: dict(exact=M_cert / TUNING["m_point"][nm], executed=None, executed_ci=None, m_point=TUNING["m_point"][nm],
                   exact_ci=an.ratio_ci(reps, M_max, TUNING["m_point"][nm]), exact_ci_with_m_point_uncertainty=None,
                   baseline_fwer_verdict=baseline, equal_risk_interpretable=baseline == "conservative") for nm in names}
    return dict(r_cert=rc), km, TUNING, mreps


def test_pr5_scope_and_censoring():
    r = an.pr5(*pr5_inputs(2000))
    assert r["verdict"] == "confirmed" and r["centre"]["equal_risk_interpretable"] and r["growth"]["equal_risk_interpretable"]
    r = an.pr5(*pr5_inputs(2000, "inconclusive"))                 # same price vs the frozen M_point, no equal-risk claim
    assert r["verdict"] == "confirmed" and not r["centre"]["equal_risk_interpretable"]
    r = an.pr5(*pr5_inputs(INF))                                  # all censored: R ≥ 1e6 / M_point > 10, slope unknown
    assert r["centre"]["ci"] == [pytest.approx(1e6 / 417), INF] and r["centre"]["verdict"] == "refuted"
    assert r["growth"]["verdict"] == "inconclusive"
    q, km, tun, mreps = pr5_inputs(2000); del km["n10"]
    assert an.pr5(q, km, tun, mreps)["growth"]["verdict"] == "inconclusive"


def test_m_point_uncertainty_is_propagated():
    mreps = an.m_point_reps(D / "results" / "tuning")
    assert set(mreps) == set(TUNING["m_point"]) and len(np.unique(mreps["n32"])) > 1
    reps = np.full(2000, 2000.0)
    lo, hi = an.ratio_ci(reps, 10 ** 6, 417)
    plo, phi = an.ratio_ci(reps, 10 ** 6, mreps["n32"])
    assert plo < lo == hi < phi


@pytest.mark.parametrize("M,alpha", [(1000, 1e-3), (10_000, 1e-4)])
def test_lasso_single_fit_equals_path(M, alpha):
    f = b.mode_e(32, b.rng_for(571, M)); X = b.masks(b.rng_for(571, M, 1), M, 32); v = f(X)
    _, i1, c1 = rb._lasso_select(b.lasso_fit(X, v, rb.LASSO_ALPHAS)[0], alpha)
    (_, i2, c2), = b.lasso_fit(X, v, [alpha])[0]
    ev2 = float(np.mean(v ** 2))
    assert abs(b.fit_tail(ev2, i1, c1) - b.fit_tail(ev2, i2, c2)) <= an.LASSO_EQUIV_TOL and np.allclose(c1, c2, atol=1e-5)
