"""INV-01.04 runner: tuning (seeds 0-99), budget measurement, and the (guarded) evaluation run.

  python research/INV-01.04/run_benchmark.py tune   [--workers K]   # tuning seeds only → results/tuning/*.jsonl, tuning.json
  python research/INV-01.04/run_benchmark.py budget [--workers K]   # time + peak RSS per eval config, tuning seeds 98-99
  python research/INV-01.04/run_benchmark.py eval --approved ...    # evaluation seeds; refused without --approved

Every finished task is appended to a .jsonl file at once; re-running skips finished tasks (resume after
interruption). Records carry a version hash of the code (and tuning.json); a results folder holding records of
another version is refused, so versions never mix.

Safety (Addendum 4): ≤ 6 worker processes; workers admitted only if available RAM covers their measured peak;
LASSO tasks run in a separate single-worker pool; a task whose process peak exceeds 2 GB stops the run;
one BLAS thread per process (forced and verified with threadpoolctl).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"          # forced, not setdefault: parallelism comes from processes only

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench as b  # noqa: E402

RESULTS = HERE / "results"
BUDGETS = [10 ** k for k in range(2, 7)]
SMALL = [10 ** k for k in range(2, 6)]
NS = [6, 10, 16, 32, 64, 128, 256, 1000]
# Addendum 4: grids widened where Addendum 3 found optima at the edge
FD_RHOS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]
CHEB_D, CHEB_R = [4, 6, 8], [0.5, 0.7, 0.9, 0.95, 1.0]
BOUND_RHOS = [0.3, 0.5, 0.7, 0.9, 0.95, 0.99]
LASSO_ALPHAS = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
MPOINT_GRID = sorted(set(np.unique(np.logspace(2, 5, 30).astype(int)).tolist()))
P2 = dict(mode="E", s2=5, s3=2, e_tail=0.006, dense=0.0)
P3 = dict(mode="E", s2=5, s3=2, e_tail=0.006, dense=0.002)
MAX_WORKERS, RSS_CAP_MB, RAM_MARGIN_MB = 6, 2048, 512
BUDGET_SEEDS = range(95, 100)                     # tuning seeds used to measure the budget (A01)
PEAK_LIGHT_MB, PEAK_LASSO_MB = 750, 1400          # measured peaks (Addendum 3) plus margin


# ---------------------------------------------------------------- process / machine helpers

def peak_rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024          # Linux: kB
    except ImportError:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (k, ctypes.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2 ** 20


def available_mb():
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (k, ctypes.c_ulonglong) for k in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile",
                                                  "ullAvailPageFile", "ullTotalVirtual", "ullAvailVirtual",
                                                  "ullAvailExtendedVirtual")]
        ms = MS(); ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys / 2 ** 20


_LIMITER = None


ENV = None


def _init_worker():
    global _LIMITER, ENV
    ENV = environment()
    from threadpoolctl import threadpool_limits
    _LIMITER = threadpool_limits(limits=1)


def blas_threads():
    from threadpoolctl import threadpool_info
    return max([p["num_threads"] for p in threadpool_info()] or [1])


def environment():
    """Effective versions and git commit (A05)."""
    import platform
    import subprocess
    import scipy
    import sklearn
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=HERE,
                                    capture_output=True, text=True).stdout.strip())   # result files being written don't count
    except OSError:
        commit, dirty = None, None
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, commit=commit, dirty=dirty)


def version_hash(tuning=None):
    """Records hash: generating code + pinned requirements (+ tuning.json). analyze.py has its own hash."""
    h = hashlib.sha256()
    for p in (HERE / "bench.py", HERE / "run_benchmark.py", HERE.parents[1] / "requirements.txt"):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))       # same hash on Windows and Linux checkouts
    if tuning is not None:
        h.update(json.dumps(tuning, sort_keys=True).encode())
    return h.hexdigest()[:12]


# ---------------------------------------------------------------- functions and streams

def func_key(cfg, n):
    return (7, 0 if cfg["mode"] == "E" else 1, n, cfg.get("s2", 0), cfg.get("s3", 0),
            round(cfg.get("e_tail", 0) * 1e6), round(cfg.get("dense", 0) * 1e6), cfg.get("n_threshold", 0))


def func_for(seed, cfg, n):
    """Planted function shared by every method of a repetition (paired comparisons)."""
    rng = b.rng_for(seed, *func_key(cfg, n))
    if cfg["mode"] == "E":
        return b.mode_e(n, rng, s2=cfg["s2"], s3=cfg["s3"], e_tail=cfg["e_tail"], dense=cfg["dense"])
    return b.mode_a(n, rng, s2=cfg.get("s2", 3), n_threshold=cfg.get("n_threshold", 0))


def mask_stream(seed, cfg, n):
    """Random-sample mask sequence shared by every random-sample method on the same function (A1.7)."""
    return b.rng_for(seed, *func_key(cfg, n), 1)


def chosen_stream(seed, cfg, n, method, M):
    """Chosen-query methods: own stream per (method family, budget); shared across tuning values."""
    return b.rng_for(seed, *func_key(cfg, n), 2, hash_m(method), M)


def hash_m(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name.rstrip("0123456789") or name))


def fmeta(f):
    W = f.level_energy()
    return dict(truth=f.tail, l1=f.bound, levels={str(k): float(W[k]) for k in np.flatnonzero(W)}, meta=f.meta)


def support_pr(theta_hat, th, k):
    """ORACLE-k diagnostic: precision / recall of the top-k |θ̂| (order 1-2, constant excluded), where k is the
    true support size. Uses privileged information; not a discovery method (A05.4)."""
    est, true = np.abs(theta_hat[1:]), np.abs(th[1:]) > 0
    top = np.zeros_like(true); top[np.argsort(-est)[:k]] = True
    tp = int((top & true).sum())
    return tp / max(1, top.sum()), tp / max(1, true.sum())


def bonferroni_support(theta_hat, sd, M, n, alpha=0.05):
    """Non-oracle support rule: |θ̂_S| > z_{1-α/(2N₂)}·sd/√M (plug-in sd of v·χ_S = √mean v²). Uncertified."""
    from scipy.stats import norm
    z = norm.ppf(1 - alpha / (2 * b.n2(n)))
    return np.abs(theta_hat[1:]) > z * sd / math.sqrt(M)


def nz_pr(coefs, th):
    nz, true = np.abs(coefs) > 0, np.abs(th[1:]) > 0
    tp = int((nz & true).sum())
    return tp / max(1, nz.sum()), tp / max(1, true.sum())


def truth_vec(f):
    return b.TwoPointCert(f.n, 0.05).truth_vector(f.low_order())


class Clock:
    def __init__(self):
        self.w, self.c = time.perf_counter(), time.process_time()

    def lap(self):
        return dict(wall_s=time.perf_counter() - self.w, cpu_s=time.process_time() - self.c)


# ---------------------------------------------------------------- task functions (one repetition each)

def t_ustat(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    cnt = b.Counter(f, track_unique=True)
    rng, g, done, est, times, clk = mask_stream(seed, cfg["mech"], cfg["n"]), b.GramU(cfg["n"]), 0, [], [], Clock()
    cs = b.chunk_size(cfg["n"])
    for M in cfg["budgets"]:
        while done < M:
            c = min(cs, M - done)
            X = b.masks(rng, c, cfg["n"]); g.update(X, cnt(X)); done += c
        est.append(g.tail()); times.append(clk.lap())          # cumulative time at each nested budget
    return dict(fmeta(f), est=est, evals=cnt.evals, unique=cnt.unique, times=times)


def t_chosen(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    out = dict(fmeta(f), est={}, evals={}, unique={}, times={})
    for M in cfg["budgets"]:
        for method in cfg["methods"]:
            rng = chosen_stream(seed, cfg["mech"], cfg["n"], method, M)
            cnt, clk = b.Counter(f, track_unique=True), Clock()
            if method == "fd":
                rho = tuning["fd_rho"][str(M)] if tuning else cfg["rho"]
                e, _ = b.chosen_query_tail(cnt, cfg["n"], [-rho, 0.0, rho], M, rng)
            elif method.startswith("cheb"):
                D = int(method[4:])
                r = tuning["cheb_r"][str(D)][str(M)] if tuning else cfg["r"]
                e, _ = b.chosen_query_tail(cnt, cfg["n"], b.cheb_nodes(D, r), M, rng)
            else:
                rho = tuning["bound_rho"][str(M)] if tuning else cfg["rho"]
                e, _ = b.stability_bound(cnt, cfg["n"], rho, M, rng)
            for key, val in (("est", e), ("evals", cnt.evals), ("unique", cnt.unique), ("times", clk.lap())):
                out[key].setdefault(method, []).append(val)
    return out


def _lasso_select(fits, alpha):
    return next(fx for fx in fits if math.isclose(fx[0], alpha, rel_tol=1e-9))


def t_q3(cfg, seed, tuning):
    n, mech = cfg["n"], cfg["mech"]
    f = func_for(seed, mech, n)
    th = truth_vec(f)
    k = 6 + mech["s2"]
    cnt = b.Counter(f, track_unique=True)
    X = b.masks(mask_stream(seed, mech, n), max(cfg["budgets"]), n); v = cnt(X)
    g, done, clk = b.GramU(n), 0, Clock()
    out = dict(fmeta(f), est=[], oracle_k_prec=[], oracle_k_rec=[], bonf_prec=[], bonf_rec=[], times=[])
    if cfg.get("lasso"):
        out.update(lasso_est={}, lasso_prec={}, lasso_rec={}, lasso_diag={}, ols_est={}, lasso_times={},
                   lasso_single_times={}, lasso_single_est={})
    for M in cfg["budgets"]:
        g.update(X[done:M], v[done:M]); done = M
        out["est"].append(g.tail()); out["times"].append(clk.lap())
        thv = b.theta_hat_vector(g)
        p, r = support_pr(thv, th, k); out["oracle_k_prec"].append(p); out["oracle_k_rec"].append(r)
        p, r = nz_pr(bonferroni_support(thv, math.sqrt(g.sv2 / g.m), M, n).astype(float), th)
        out["bonf_prec"].append(p); out["bonf_rec"].append(r)
        if cfg.get("lasso"):
            lc = Clock()
            fits, diag = b.lasso_fit(X[:M], v[:M], LASSO_ALPHAS)
            _, icpt, coefs = _lasso_select(fits, tuning["lasso_alpha_E"][str(M)])
            ev2 = float(np.mean(v[:M] ** 2))
            out["lasso_est"][str(M)] = b.fit_tail(ev2, icpt, coefs)
            out["lasso_prec"][str(M)], out["lasso_rec"][str(M)] = nz_pr(coefs, th)
            out["lasso_diag"][str(M)] = diag
            out["lasso_times"][str(M)] = lc.lap()                  # whole path (used for the estimate)
            sc = Clock()                                            # cost of the selected baseline alone (A02)
            ((_, si, sco),), _ = b.lasso_fit(X[:M], v[:M], [tuning["lasso_alpha_E"][str(M)]])
            out["lasso_single_times"][str(M)] = sc.lap()
            out["lasso_single_est"][str(M)] = b.fit_tail(ev2, si, sco)
            if M >= b.n2(n):
                oi, oc = b.ols_fit(X[:M], v[:M]); out["ols_est"][str(M)] = b.fit_tail(ev2, oi, oc)
    out.update(evals=cnt.evals, unique=cnt.unique)
    return out


def t_q4(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    cnt = b.Counter(f, track_unique=True)
    out = dict(fmeta(f), lb={}, evals={}, times={})
    for M in cfg["budgets"]:
        clk = Clock()
        lbs, ev = b.batch_lower_bounds(cnt, cfg["n"], M, mask_stream(seed, cfg["mech"], cfg["n"]), (0.05, 0.01))
        out["lb"][str(M)] = {str(a): v for a, v in lbs.items()}; out["evals"][str(M)] = ev; out["times"][str(M)] = clk.lap()
    out["unique"] = cnt.unique
    return out


def t_cert(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    cnt, clk = b.Counter(f, track_unique=True), Clock()
    cert, th, target = b.certify(cnt, cfg["n"], cfg["alpha"], cfg["M_max"], mask_stream(seed, cfg["mech"], cfg["n"]),
                                 f.low_order())
    m_exact, m_exec = b.cert_times(cert, target)
    grid = sorted({M for M in BUDGETS + MPOINT_GRID if M <= cfg["M_max"]})
    lab_t = [b.labels_at(cert, M) for M in grid]
    thr = np.abs(np.abs(th) - b.DELTA) < 1e-12
    return dict(fmeta(f), m_cert_exact=m_exact, m_cert_executed=m_exec, completed=m_exact is not None,
                evals=cnt.evals, unique=cnt.unique, times=clk.lap(),
                any_error=bool(b.label_errors(cert.label, th).any()),
                target_error=bool(b.label_errors(cert.label, th)[target].any()), conflict=bool(cert.conflict.any()),
                threshold_labels=cert.label[thr].tolist(),
                abstention=[float((L[target] == 0).mean()) for L in lab_t],
                correct_certified=[float(((L[target] > 0) & ~b.label_errors(L, th)[target]).mean()) for L in lab_t],
                grid=grid)


def t_point(cfg, seed, tuning):
    """Uncertified Monte Carlo thresholded at δ: FWER event on the target at each budget of the grid."""
    f = func_for(seed, cfg["mech"], cfg["n"])
    th = truth_vec(f)
    target = np.abs(np.abs(th) - b.DELTA) >= 0.03 - 1e-12
    mpt = tuning["m_point"].get(cfg["name"]) if tuning else None
    grid = sorted(set(cfg["grid"]) | ({mpt} if mpt else set()))
    cnt, clk = b.Counter(f, track_unique=True), Clock()
    rng, g, done, ev = mask_stream(seed, cfg["mech"], cfg["n"]), b.GramU(cfg["n"]), 0, []
    for M in grid:
        X = b.masks(rng, M - done, cfg["n"]); g.update(X, cnt(X)); done = M
        L = b.threshold_labels(b.theta_hat_vector(g))
        ev.append(bool(b.label_errors(L, th)[target].any()))
    return dict(fmeta(f), grid=grid, error=ev, evals=cnt.evals, unique=cnt.unique, times=clk.lap(), m_point=mpt)


def t_lasso_cls(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    th = truth_vec(f)
    target = np.abs(np.abs(th) - b.DELTA) >= 0.03 - 1e-12
    cnt = b.Counter(f, track_unique=True)
    X = b.masks(mask_stream(seed, cfg["mech"], cfg["n"]), max(cfg["budgets"]), cfg["n"]); v = cnt(X)
    out = dict(fmeta(f), error={}, wrong={}, diag={}, ols_error={}, times={})
    for M in cfg["budgets"]:
        clk = Clock()
        fits, diag = b.lasso_fit(X[:M], v[:M], LASSO_ALPHAS)
        out["diag"][str(M)] = diag
        sel = [_lasso_select(fits, tuning["lasso_alpha_cls"][str(M)])] if tuning else fits
        for alpha, icpt, coefs in sel:
            wrong = b.label_errors(b.threshold_labels(np.concatenate([[icpt], coefs])), th)[target]
            key = str(M) if tuning else f"{M}/{alpha:g}"
            out["error"][key] = bool(wrong.any()); out["wrong"][key] = int(wrong.sum())
        if tuning and M >= b.n2(cfg["n"]):
            oi, oc = b.ols_fit(X[:M], v[:M])
            out["ols_error"][str(M)] = bool(b.label_errors(b.threshold_labels(np.concatenate([[oi], oc])), th)[target].any())
        out["times"][str(M)] = clk.lap()
    out.update(evals=cnt.evals, unique=cnt.unique)
    return out


def t_q3_tune(cfg, seed, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    X = b.masks(mask_stream(seed, cfg["mech"], cfg["n"]), max(cfg["budgets"]), cfg["n"]); v = f(X)
    out = dict(fmeta(f), est={}, diag={})
    for M in cfg["budgets"]:
        fits, out["diag"][str(M)] = b.lasso_fit(X[:M], v[:M], LASSO_ALPHAS)
        for alpha, icpt, coefs in fits:
            out["est"][f"{M}/{alpha:g}"] = b.fit_tail(float(np.mean(v[:M] ** 2)), icpt, coefs)
    return out


def t_control(cfg, seed, tuning):
    return dict(ladder=b.control_ladder(seed), gates={str(k): b.gate_sparsity(k) for k in (3, 5, 8)})


LASSO_FNS = {"t_q3_tune", "t_lasso_cls"}


def uses_lasso(fn_name, cfg):
    return fn_name in LASSO_FNS or (fn_name == "t_q3" and cfg.get("lasso"))


# ---------------------------------------------------------------- blocks (design §3-§5, Addenda 1-4)

CHOSEN = ["fd", "cheb4", "cheb6", "cheb8", "bound"]


def eval_blocks():
    A = dict(mode="A", s2=3)
    return {
        "q12_ustat": (t_ustat, 200, [dict(n=n, mech=P2, budgets=BUDGETS) for n in NS]
                      + [dict(n=32, mech=P3, budgets=BUDGETS)]),
        "q12_chosen": (t_chosen, 200, [dict(n=n, mech=P2, budgets=BUDGETS, methods=CHOSEN) for n in (6, 32, 256, 1000)]
                       + [dict(n=32, mech=P3, budgets=BUDGETS, methods=CHOSEN)]),
        "q3": (t_q3, 200, [dict(n=32, mech=dict(P2, s2=s), budgets=SMALL, lasso=True) for s in (0, 1, 5, 20, 30)]
               + [dict(n=32, mech=dict(P2, s3=s), budgets=SMALL) for s in (1, 5, 20)]
               + [dict(n=32, mech=dict(P2, e_tail=e), budgets=SMALL) for e in (0.0, 0.0015, 0.003, 0.012)]),
        "q4": (t_q4, 500, [dict(n=32, mech=dict(P2, e_tail=e), budgets=[10 ** 3, 10 ** 4, 10 ** 5])
                           for e in (0.0, 0.0015, 0.003, 0.006, 0.012)]),
        "q5_cert": (t_cert, 500, [dict(n=n, mech=A, alpha=0.05, M_max=10 ** 6, name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                    + [dict(n=32, mech=dict(A, s2=s), alpha=0.05, M_max=10 ** 6, name=f"s2_{s}") for s in (0, 1, 6)]
                    + [dict(n=32, mech=A, alpha=0.01, M_max=10 ** 6, name="n32_a01")]),
        "p5": (t_cert, 500, [dict(n=32, mech=dict(A, n_threshold=2), alpha=0.05, M_max=10 ** 5, name="p5")]),
        "q5_point": (t_point, 500, [dict(n=n, mech=A, grid=BUDGETS[:4], name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                     + [dict(n=32, mech=dict(A, s2=s), grid=BUDGETS[:4], name=f"s2_{s}") for s in (0, 1, 6)]
                     + [dict(n=32, mech=A, grid=BUDGETS[:4], name="n32_a01", alpha=0.01)]),
        "pr3_lasso": (t_lasso_cls, 500, [dict(n=32, mech=A, budgets=[10 ** 3, 10 ** 4, 10 ** 5])]),
        "control": (t_control, 1, [dict()]),
    }


def eval_seeds(R):
    return range(b.EVAL_SEED_START, b.EVAL_SEED_START + R)


def tuning_blocks():
    A = dict(mode="A", s2=3)
    return {
        "tune_fd": (t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=["fd"], rho=r) for r in FD_RHOS]),
        "tune_cheb": (t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=[f"cheb{D}"], r=r)
                                      for D in CHEB_D for r in CHEB_R]),
        "tune_bound": (t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=["bound"], rho=r) for r in BOUND_RHOS]),
        "tune_lasso_E": (t_q3_tune, 20, [dict(n=32, mech=P2, budgets=SMALL)]),
        "tune_lasso_cls": (t_lasso_cls, 20, [dict(n=32, mech=A, budgets=[10 ** 3, 10 ** 4, 10 ** 5])]),
        "tune_mpoint": (t_point, 100, [dict(n=n, mech=A, grid=MPOINT_GRID, name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                        + [dict(n=32, mech=dict(A, s2=s), grid=MPOINT_GRID, name=f"s2_{s}") for s in (0, 1, 6)]
                        + [dict(n=32, mech=A, grid=MPOINT_GRID, name="n32_a01", alpha=0.01)]),
    }


# ---------------------------------------------------------------- execution with resume

def _run(task):
    block, ci, cfg, seed, tuning, fn_name, version = task
    clk = Clock()
    rec = globals()[fn_name](cfg, seed, tuning)
    rec.update(block=block, config=ci, seed=seed, version=version, task_time=clk.lap(),
               peak_rss_mb=peak_rss_mb(), blas_threads=blas_threads(), env=ENV)
    return rec


def _pool(todo, out_dir, workers, fresh):
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, maxtasksperchild=1 if fresh else None) as pool:
        for k, rec in enumerate(pool.imap_unordered(_run, todo), 1):
            with open(out_dir / f"{rec['block']}.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if rec["peak_rss_mb"] > RSS_CAP_MB:
                pool.terminate()
                sys.exit(f"ABORT: {rec['block']} config {rec['config']} reached {rec['peak_rss_mb']:.0f} MB > {RSS_CAP_MB} MB")
            if rec["blas_threads"] != 1:
                pool.terminate()
                sys.exit(f"ABORT: {rec['blas_threads']} BLAS threads in a worker")
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)


def admitted_workers(requested, peak_mb, avail=None):
    avail = available_mb() if avail is None else avail
    return max(0, min(requested, MAX_WORKERS, int((avail - RAM_MARGIN_MB) // peak_mb)))


def run_tasks(tasks, out_dir, workers, fresh=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    version = tasks[0][6] if tasks else None
    done = set()
    for p in out_dir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get("version") != version:
                sys.exit(f"{p} holds records of version {r.get('version')} (current {version}); move them away first")
            done.add((r["block"], r["config"], r["seed"]))
    todo = [t for t in tasks if (t[0], t[1], t[3]) not in done]
    light = [t for t in todo if not uses_lasso(t[5], t[2])]
    heavy = [t for t in todo if uses_lasso(t[5], t[2])]
    print(f"{len(tasks) - len(todo)} done, {len(light)} light + {len(heavy)} LASSO to run (version {version})", flush=True)
    for group, peak, req in ((light, PEAK_LIGHT_MB, workers), (heavy, PEAK_LASSO_MB, 1)):
        if not group:
            continue
        k = admitted_workers(req, peak)
        if k < 1:
            sys.exit(f"not enough free RAM ({available_mb():.0f} MB) for one worker of {peak} MB + {RAM_MARGIN_MB} MB margin")
        print(f"  pool: {len(group)} tasks, {k} workers (requested {req}, {available_mb():.0f} MB free)", flush=True)
        _pool(group, out_dir, k, fresh)


def make_tasks(blocks, seeds_for, tuning, names=None):
    version = version_hash(tuning)
    tasks = []
    for name, (fn, R, cfgs) in blocks.items():
        if names and name not in names:
            continue
        for ci, cfg in enumerate(cfgs):
            for seed in seeds_for(R):
                tasks.append((name, ci, cfg, seed, tuning, fn.__name__, version))
    return tasks


# ---------------------------------------------------------------- tuning summary → tuning.json

def load(dir_, block):
    p = dir_ / f"{block}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def m_point_from(errors, alpha):
    """M_point rule: last down-crossing of the empirical FWER (rows = repetitions, columns = MPOINT_GRID)."""
    bad = np.flatnonzero(np.mean(errors, axis=0) > alpha)
    k = 0 if len(bad) == 0 else bad[-1] + 1
    return int(MPOINT_GRID[k]) if k < len(MPOINT_GRID) else None


def argmin_first(scores, order):
    """Smallest score; ties (within 1e-12 relative) go to the first key in order."""
    best = min(scores.values())
    return next(k for k in order if k in scores and scores[k] - best <= 1e-12 * abs(best))


def summarize_tuning():
    d = RESULTS / "tuning"
    tb = tuning_blocks()
    out = {"seeds": "0-99 (LASSO: 0-19)",
           "rule": "per budget: argmin aggregate RMSE (fd, cheb r), min mean estimate (bound); cheb_D: min mean over "
                   "budgets of log RMSE at tuned r; LASSO: min RMSE (E) / min mean wrong labels (cls), ties to the "
                   "largest alpha; m_point: last down-crossing of empirical FWER <= alpha (Addendum 2.5, 4)"}

    def rmse_of(recs, method, M_i):
        return math.sqrt(np.mean([(r["est"][method][M_i] - r["truth"]) ** 2 for r in recs]))

    def by_param(block, param, method_of, score):
        recs, cfgs, best, table = load(d, block), tb[block][2], {}, {}
        for M_i, M in enumerate(BUDGETS):
            sc = {}
            for ci, cfg in enumerate(cfgs):
                if method_of(cfg) is None:
                    continue
                rs = [r for r in recs if r["config"] == ci]
                sc[cfg[param]] = score(rs, method_of(cfg), M_i)
            best[str(M)] = argmin_first(sc, sorted(sc))
            table[str(M)] = {str(k): v for k, v in sc.items()}
        return best, table

    mean_est = lambda rs, m, M_i: float(np.mean([r["est"][m][M_i] for r in rs]))
    out["fd_rho"], fd_tab = by_param("tune_fd", "rho", lambda c: "fd", rmse_of)
    out["bound_rho"], bound_tab = by_param("tune_bound", "rho", lambda c: "bound", mean_est)
    out["cheb_r"], cheb_tab, cheb_score = {}, {}, {}
    for D in CHEB_D:
        out["cheb_r"][str(D)], cheb_tab[str(D)] = by_param(
            "tune_cheb", "r", lambda c, D=D: f"cheb{D}" if c["methods"][0] == f"cheb{D}" else None, rmse_of)
        cheb_score[D] = float(np.mean([math.log(cheb_tab[str(D)][str(M)][str(out["cheb_r"][str(D)][str(M)])])
                                       for M in BUDGETS]))
    out["cheb_D"] = argmin_first(cheb_score, CHEB_D)
    big_first = sorted(LASSO_ALPHAS, reverse=True)
    recs = load(d, "tune_lasso_E")
    out["lasso_alpha_E"], lasso_e_tab = {}, {}
    for M in SMALL:
        sc = {a: float(np.mean([(r["est"][f"{M}/{a:g}"] - r["truth"]) ** 2 for r in recs])) for a in LASSO_ALPHAS}
        out["lasso_alpha_E"][str(M)] = argmin_first(sc, big_first); lasso_e_tab[str(M)] = {f"{a:g}": v for a, v in sc.items()}
    recs = load(d, "tune_lasso_cls")
    out["lasso_alpha_cls"], lasso_c_tab = {}, {}
    for M in (10 ** 3, 10 ** 4, 10 ** 5):
        sc = {a: float(np.mean([r["wrong"][f"{M}/{a:g}"] for r in recs])) for a in LASSO_ALPHAS}
        out["lasso_alpha_cls"][str(M)] = argmin_first(sc, big_first); lasso_c_tab[str(M)] = {f"{a:g}": v for a, v in sc.items()}
    recs = load(d, "tune_mpoint"); out["m_point"], fwer_tab = {}, {}
    for ci, cfg in enumerate(tb["tune_mpoint"][2]):
        rs = [r for r in recs if r["config"] == ci]
        errors = [r["error"] for r in rs]
        out["m_point"][cfg["name"]] = m_point_from(errors, cfg.get("alpha", 0.05))
        fwer_tab[cfg["name"]] = np.mean(errors, axis=0).tolist()
    conv = sum(dg["convergence_warnings"] for blk in ("tune_lasso_E", "tune_lasso_cls")
               for r in load(d, blk) for dg in r["diag"].values())
    out["lasso_convergence_warnings"] = conv
    out["edge_optima"] = edge_report(out)
    out["records_version"] = sorted({r["version"] for blk in tb for r in load(d, blk)})
    out["version"] = version_hash(None)
    (RESULTS / "tuning.json").write_text(json.dumps(out, indent=2))
    (RESULTS / "tuning_scores.json").write_text(json.dumps(dict(fd=fd_tab, bound=bound_tab, cheb=cheb_tab, cheb_D=cheb_score,
                                                                lasso_E=lasso_e_tab, lasso_cls=lasso_c_tab, m_point_fwer=fwer_tab,
                                                                m_point_grid=MPOINT_GRID), indent=1))
    return out


def edge_report(t):
    edges = []
    for name, grid, sel in (("fd_rho", FD_RHOS, t["fd_rho"]), ("bound_rho", BOUND_RHOS, t["bound_rho"]),
                            ("lasso_alpha_E", LASSO_ALPHAS, t["lasso_alpha_E"]), ("lasso_alpha_cls", LASSO_ALPHAS, t["lasso_alpha_cls"])):
        edges += [f"{name}[{M}]={v}" for M, v in sel.items() if v in (min(grid), max(grid))]
    for D, sel in t["cheb_r"].items():
        edges += [f"cheb_r[{D}][{M}]={v}" for M, v in sel.items() if v in (min(CHEB_R), max(CHEB_R))]
    return edges


def require_clean(env):
    """The analysis only accepts records of one clean commit (A10): refuse before spending the CPU, not after."""
    if not env["commit"] or env["dirty"] is not False:
        sys.exit("evaluation needs a clean git commit: commit or stash tracked changes first")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["tune", "budget", "eval"])
    ap.add_argument("--workers", type=int, default=min(MAX_WORKERS, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--blocks", nargs="*")
    ap.add_argument("--approved", action="store_true", help="required for evaluation seeds")
    a = ap.parse_args()
    if a.workers > MAX_WORKERS:
        sys.exit(f"--workers is capped at {MAX_WORKERS} (Addendum 1, A1.8)")
    if a.phase == "tune":
        run_tasks(make_tasks(tuning_blocks(), lambda R: range(R), None, a.blocks), RESULTS / "tuning", a.workers)
        print(json.dumps(summarize_tuning(), indent=1))
    elif a.phase == "budget":
        tuning = json.loads((RESULTS / "tuning.json").read_text())
        run_tasks(make_tasks(eval_blocks(), lambda R: list(BUDGET_SEEDS)[:R], tuning, a.blocks), RESULTS / "budget",
                  a.workers, fresh=True)
    else:
        if not a.approved:
            sys.exit("evaluation seeds need review approval: re-run with --approved once tests, tuning.json and the budget are approved")
        tuning = json.loads((RESULTS / "tuning.json").read_text())
        require_clean(environment())
        run_tasks(make_tasks(eval_blocks(), eval_seeds, tuning, a.blocks), RESULTS / "eval", a.workers)


if __name__ == "__main__":
    main()
