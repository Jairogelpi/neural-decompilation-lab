"""INV-01.04 runner: tuning (seeds 0-99), budget measurement, and the (guarded) evaluation run.

  python research/INV-01.04/run_benchmark.py tune   [--workers K]   # tuning seeds only → results/tuning/*.jsonl, tuning.json
  python research/INV-01.04/run_benchmark.py budget [--workers K]   # time + peak RSS per eval config, on tuning seeds
  python research/INV-01.04/run_benchmark.py eval --approved ...    # evaluation seeds; refused without --approved

Every finished task is appended to a .jsonl file at once; re-running skips finished tasks (resume after interruption).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")          # one BLAS thread per process: parallelism comes from processes

import argparse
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
FD_RHOS = [0.1, 0.2, 0.3, 0.5, 0.7]
CHEB_D, CHEB_R = [4, 6, 8], [0.5, 0.7, 0.9]
BOUND_RHOS = [0.3, 0.5, 0.7, 0.9]
LASSO_ALPHAS = [3e-5, 1e-4, 3e-4, 1e-3, 3e-3]
MPOINT_GRID = sorted(set(np.unique(np.logspace(2, 5, 30).astype(int)).tolist()))
P2 = dict(mode="E", s2=5, s3=2, e_tail=0.006, dense=0.0)
P3 = dict(mode="E", s2=5, s3=2, e_tail=0.006, dense=0.002)


# ---------------------------------------------------------------- helpers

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


def func_for(seed, cfg, n):
    """Planted function shared by every method of a repetition (paired comparisons)."""
    key = (7, 0 if cfg["mode"] == "E" else 1, n, cfg.get("s2", 0), cfg.get("s3", 0),
           round(cfg.get("e_tail", 0) * 1e6), round(cfg.get("dense", 0) * 1e6), cfg.get("n_threshold", 0))
    rng = b.rng_for(seed, *key)
    if cfg["mode"] == "E":
        return b.mode_e(n, rng, s2=cfg["s2"], s3=cfg["s3"], e_tail=cfg["e_tail"], dense=cfg["dense"])
    return b.mode_a(n, rng, s2=cfg.get("s2", 3), n_threshold=cfg.get("n_threshold", 0))


def support_pr(theta_hat, th, k):
    """Precision / recall of the top-k |θ̂| (order 1-2, constant excluded) against the planted support."""
    est, true = np.abs(theta_hat[1:]), np.abs(th[1:]) > 0
    top = np.zeros_like(true); top[np.argsort(-est)[:k]] = True
    tp = int((top & true).sum())
    return tp / max(1, top.sum()), tp / max(1, true.sum())


def truth_vec(f):
    return b.TwoPointCert(f.n, 0.05).truth_vector(f.low_order())


# ---------------------------------------------------------------- task functions (one repetition each)

def t_ustat(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    cnt = b.Counter(f, track_unique=True)
    est, _ = b.ustat_curve(cnt, cfg["n"], cfg["budgets"], b.rng_for(seed, code, ci))
    return dict(truth=f.tail, est=est, evals=cnt.evals, unique=cnt.unique, l1=f.bound)


def t_chosen(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    out = dict(truth=f.tail, l1=f.bound, est={}, evals={})
    for M in cfg["budgets"]:
        for method in cfg["methods"]:
            rng = b.rng_for(seed, code, ci, M, hash_m(method))
            cnt = b.Counter(f, track_unique=True)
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
            out["est"].setdefault(method, []).append(e)
            out["evals"].setdefault(method, []).append(cnt.evals)
            out.setdefault("unique", {}).setdefault(method, []).append(cnt.unique)
    return out


def hash_m(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name))


def t_q3(cfg, seed, code, ci, tuning):
    n, mech = cfg["n"], cfg["mech"]
    f = func_for(seed, mech, n)
    th = truth_vec(f)
    k = 6 + mech["s2"]
    rng = b.rng_for(seed, code, ci)
    X = b.masks(rng, max(cfg["budgets"]), n); v = f(X)
    g, done, out = b.GramU(n), 0, dict(truth=f.tail, est=[], prec=[], rec=[], lasso_est=[], lasso_prec=[], lasso_rec=[])
    for M in cfg["budgets"]:
        g.update(X[done:M], v[done:M]); done = M
        out["est"].append(g.tail())
        p, r = support_pr(b.theta_hat_vector(g), th, k); out["prec"].append(p); out["rec"].append(r)
        if cfg.get("lasso"):
            alpha = tuning["lasso_alpha_E"][str(M)]
            (_, icpt, coefs), = b.lasso_fit(X[:M], v[:M], [alpha])
            out["lasso_est"].append(b.fit_tail(float(np.mean(v[:M] ** 2)), icpt, coefs))
            nz = np.abs(coefs) > 0
            tp = int((nz & (np.abs(th[1:]) > 0)).sum())
            out["lasso_prec"].append(tp / max(1, nz.sum())); out["lasso_rec"].append(tp / max(1, (np.abs(th[1:]) > 0).sum()))
    out["evals"] = max(cfg["budgets"])
    return out


def t_q4(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    out = dict(truth=f.tail, lb={}, evals={})
    for M in cfg["budgets"]:
        for a in (0.05, 0.01):
            lb, ev = b.batch_lower_bound(f, cfg["n"], M, b.rng_for(seed, code, ci, M, int(a * 100)), a)
            out["lb"][f"{M}/{a}"] = lb; out["evals"][f"{M}/{a}"] = ev
    return out


def t_cert(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    cnt = b.Counter(f, track_unique=True)
    cert, th, target = b.certify(cnt, cfg["n"], cfg["alpha"], cfg["M_max"], b.rng_for(seed, code, ci), f.low_order())
    grid = [M for M in BUDGETS if M <= cfg["M_max"]]
    lab_t = [b.labels_at(cert, M) for M in grid]
    thr = np.abs(np.abs(th) - b.DELTA) < 1e-12
    return dict(steps=int(cert.t), completed=bool(np.all(cert.label[target] > 0)), evals=cnt.evals, unique=cnt.unique,
                any_error=bool(b.label_errors(cert.label, th).any()), conflict=bool(cert.conflict.any()),
                threshold_labels=cert.label[thr].tolist(),
                abstention=[float((L[target] == 0).mean()) for L in lab_t],
                correct_certified=[float(((L[target] > 0) & ~b.label_errors(L, th)[target]).mean()) for L in lab_t],
                grid=grid)


def t_point(cfg, seed, code, ci, tuning):
    """Uncertified Monte Carlo thresholded at δ: FWER event on the target at each budget of the grid."""
    f = func_for(seed, cfg["mech"], cfg["n"])
    th = truth_vec(f)
    target = np.abs(np.abs(th) - b.DELTA) >= 0.03 - 1e-12
    mpt = tuning["m_point"].get(cfg["name"]) if tuning else None
    grid = sorted(set(cfg["grid"]) | ({mpt} if mpt else set()))
    rng, g, done, ev = b.rng_for(seed, code, ci), b.GramU(cfg["n"]), 0, []
    for M in grid:
        X = b.masks(rng, M - done, cfg["n"]); g.update(X, f(X)); done = M
        L = b.threshold_labels(b.theta_hat_vector(g))
        ev.append(bool(b.label_errors(L, th)[target].any()))
    return dict(grid=grid, error=ev, evals=done)


def t_lasso_cls(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    th = truth_vec(f)
    target = np.abs(np.abs(th) - b.DELTA) >= 0.03 - 1e-12
    rng = b.rng_for(seed, code, ci)
    X = b.masks(rng, max(cfg["budgets"]), cfg["n"]); v = f(X)
    out = dict(error={}, wrong={})
    for M in cfg["budgets"]:
        alphas = [tuning["lasso_alpha_cls"][str(M)]] if tuning else LASSO_ALPHAS
        for alpha, icpt, coefs in b.lasso_fit(X[:M], v[:M], alphas):
            L = b.threshold_labels(np.concatenate([[icpt], coefs]))
            wrong = b.label_errors(L, th)[target]
            out["error"][f"{M}/{alpha:g}"] = bool(wrong.any()); out["wrong"][f"{M}/{alpha:g}"] = int(wrong.sum())
    out["evals"] = max(cfg["budgets"])
    return out


def t_control(cfg, seed, code, ci, tuning):
    return dict(ladder=b.control_ladder(seed), gates={k: b.gate_sparsity(k) for k in (3, 5, 8)})


# ---------------------------------------------------------------- blocks (design §3-§5, Addenda 1-2)

def eval_blocks():
    A = dict(mode="A", s2=3)
    blocks = {
        "q12_ustat": (11, t_ustat, 200, [dict(n=n, mech=P2, budgets=BUDGETS) for n in NS]
                      + [dict(n=32, mech=P3, budgets=BUDGETS)]),
        "q12_chosen": (12, t_chosen, 200, [dict(n=n, mech=P2, budgets=BUDGETS, methods=["fd", "cheb4", "cheb6", "cheb8", "bound"])
                                           for n in (6, 32, 256, 1000)]
                       + [dict(n=32, mech=P3, budgets=BUDGETS, methods=["fd", "cheb4", "cheb6", "cheb8", "bound"])]),
        "q3": (13, t_q3, 200, [dict(n=32, mech=dict(P2, s2=s), budgets=SMALL, lasso=True) for s in (0, 1, 5, 20, 30)]
               + [dict(n=32, mech=dict(P2, s3=s), budgets=SMALL) for s in (1, 5, 20)]
               + [dict(n=32, mech=dict(P2, e_tail=e), budgets=SMALL) for e in (0.0, 0.0015, 0.003, 0.012)]),
        "q4": (14, t_q4, 500, [dict(n=32, mech=dict(P2, e_tail=e), budgets=[10 ** 3, 10 ** 4, 10 ** 5])
                               for e in (0.0, 0.0015, 0.003, 0.006, 0.012)]),
        "q5_cert": (15, t_cert, 500, [dict(n=n, mech=A, alpha=0.05, M_max=10 ** 6, name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                    + [dict(n=32, mech=dict(A, s2=s), alpha=0.05, M_max=10 ** 6, name=f"s2_{s}") for s in (0, 1, 6)]
                    + [dict(n=32, mech=A, alpha=0.01, M_max=10 ** 6, name="n32_a01")]),
        "p5": (16, t_cert, 500, [dict(n=32, mech=dict(A, n_threshold=2), alpha=0.05, M_max=10 ** 5, name="p5")]),
        "q5_point": (17, t_point, 500, [dict(n=n, mech=A, grid=BUDGETS[:4], name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                     + [dict(n=32, mech=dict(A, s2=s), grid=BUDGETS[:4], name=f"s2_{s}") for s in (0, 1, 6)]),
        "pr3_lasso": (18, t_lasso_cls, 500, [dict(n=32, mech=A, budgets=[10 ** 3, 10 ** 4, 10 ** 5])]),
        "control": (19, t_control, 1, [dict()]),
    }
    for name, (_, _, _, cfgs) in blocks.items():
        for c in cfgs:
            for key in ("mech",):
                if key in c and "mode" not in c[key]:
                    c[key] = dict(P2, **c[key])
    return blocks


def tuning_blocks():
    A = dict(mode="A", s2=3)
    return {
        "tune_fd": (21, t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=["fd"], rho=r) for r in FD_RHOS]),
        "tune_cheb": (22, t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=[f"cheb{D}"], r=r)
                                          for D in CHEB_D for r in CHEB_R]),
        "tune_bound": (23, t_chosen, 100, [dict(n=32, mech=P2, budgets=BUDGETS, methods=["bound"], rho=r) for r in BOUND_RHOS]),
        "tune_lasso_E": (24, t_q3_tune, 20, [dict(n=32, mech=P2, budgets=SMALL)]),
        "tune_lasso_cls": (25, t_lasso_cls, 20, [dict(n=32, mech=A, budgets=[10 ** 3, 10 ** 4, 10 ** 5])]),
        "tune_mpoint": (26, t_point, 100, [dict(n=n, mech=A, grid=MPOINT_GRID, name=f"n{n}") for n in (6, 10, 16, 32, 64)]
                        + [dict(n=32, mech=dict(A, s2=s), grid=MPOINT_GRID, name=f"s2_{s}") for s in (0, 1, 6)]),
    }


def t_q3_tune(cfg, seed, code, ci, tuning):
    f = func_for(seed, cfg["mech"], cfg["n"])
    X = b.masks(b.rng_for(seed, code, ci), max(cfg["budgets"]), cfg["n"]); v = f(X)
    out = dict(truth=f.tail, est={})
    for M in cfg["budgets"]:
        for alpha, icpt, coefs in b.lasso_fit(X[:M], v[:M], LASSO_ALPHAS):
            out["est"][f"{M}/{alpha:g}"] = b.fit_tail(float(np.mean(v[:M] ** 2)), icpt, coefs)
    return out


# ---------------------------------------------------------------- execution with resume

def _run(task):
    block, code, ci, cfg, seed, tuning, fn_name = task
    t0 = time.perf_counter()
    rec = globals()[fn_name](cfg, seed, code, ci, tuning)
    rec.update(block=block, config=ci, seed=seed, time_s=time.perf_counter() - t0, peak_rss_mb=peak_rss_mb())
    return rec


def run_tasks(tasks, out_dir, workers, fresh=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    for p in out_dir.glob("*.jsonl"):
        for line in p.read_text().splitlines():
            r = json.loads(line); done[(r["block"], r["config"], r["seed"])] = True
    todo = [t for t in tasks if (t[0], t[2], t[4]) not in done]
    print(f"{len(tasks) - len(todo)} done, {len(todo)} to run, {workers} workers", flush=True)
    if not todo:
        return
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers, maxtasksperchild=1 if fresh else None) as pool:
        for k, rec in enumerate(pool.imap_unordered(_run, todo), 1):
            with open(out_dir / f"{rec['block']}.jsonl", "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            if k % 50 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)}", flush=True)


def make_tasks(blocks, seeds_for, tuning, names=None):
    tasks = []
    for name, (code, fn, R, cfgs) in blocks.items():
        if names and name not in names:
            continue
        for ci, cfg in enumerate(cfgs):
            for seed in seeds_for(R):
                tasks.append((name, code, ci, cfg, seed, tuning, fn.__name__))
    return tasks


# ---------------------------------------------------------------- tuning summary → tuning.json

def load(dir_, block):
    p = dir_ / f"{block}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def summarize_tuning():
    d = RESULTS / "tuning"
    tb = tuning_blocks()
    out = {"seeds": "0-99 (LASSO: 0-19)", "rule": "argmin aggregate RMSE (estimators); min mean bound (bound); "
                                                  "min mean wrong labels (LASSO classifier); last down-crossing of FWER ≤ α (m_point)"}

    def pick(block, param_of, methods_key):
        recs = load(d, block); cfgs = tb[block][3]; best = {}
        for M_i, M in enumerate(BUDGETS):
            scores = {}
            for ci, cfg in enumerate(cfgs):
                rs = [r for r in recs if r["config"] == ci]
                m = cfg["methods"][0]
                err = [r["est"][m][M_i] - r["truth"] for r in rs]
                scores.setdefault(param_of(cfg), []).append(math.sqrt(np.mean(np.square(err))) if methods_key == "rmse"
                                                            else float(np.mean([r["est"][m][M_i] for r in rs])))
            best[str(M)] = min(scores, key=lambda k: min(scores[k]))
        return best

    out["fd_rho"] = pick("tune_fd", lambda c: c["rho"], "rmse")
    cheb = {}
    for D in CHEB_D:
        recs = load(d, "tune_cheb"); cfgs = tb["tune_cheb"][3]; best = {}
        for M_i, M in enumerate(BUDGETS):
            sc = {}
            for ci, cfg in enumerate(cfgs):
                if cfg["methods"][0] != f"cheb{D}":
                    continue
                rs = [r for r in recs if r["config"] == ci]
                sc[cfg["r"]] = math.sqrt(np.mean([(r["est"][f"cheb{D}"][M_i] - r["truth"]) ** 2 for r in rs]))
            best[str(M)] = min(sc, key=sc.get)
        cheb[str(D)] = best
    out["cheb_r"] = cheb
    out["bound_rho"] = pick("tune_bound", lambda c: c["rho"], "mean")
    recs = load(d, "tune_lasso_E")
    out["lasso_alpha_E"] = {str(M): min(LASSO_ALPHAS, key=lambda a: np.mean([(r["est"][f"{M}/{a:g}"] - r["truth"]) ** 2 for r in recs]))
                            for M in SMALL}
    recs = load(d, "tune_lasso_cls")
    out["lasso_alpha_cls"] = {str(M): min(LASSO_ALPHAS, key=lambda a: np.mean([r["wrong"][f"{M}/{a:g}"] for r in recs]))
                              for M in (10 ** 3, 10 ** 4, 10 ** 5)}
    recs = load(d, "tune_mpoint"); mp_ = {}
    for ci, cfg in enumerate(tb["tune_mpoint"][3]):
        rs = [r for r in recs if r["config"] == ci]
        fwer = np.mean([r["error"] for r in rs], axis=0)
        ok = np.flatnonzero(fwer > 0.05)
        k = 0 if len(ok) == 0 else ok[-1] + 1
        mp_[cfg["name"]] = int(MPOINT_GRID[k]) if k < len(MPOINT_GRID) else None
    out["m_point"] = mp_
    (RESULTS / "tuning.json").write_text(json.dumps(out, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["tune", "budget", "eval"])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--blocks", nargs="*")
    ap.add_argument("--approved", action="store_true", help="required for evaluation seeds")
    a = ap.parse_args()
    if a.phase == "tune":
        run_tasks(make_tasks(tuning_blocks(), lambda R: range(R), None, a.blocks), RESULTS / "tuning", a.workers)
        print(json.dumps(summarize_tuning(), indent=1))
    elif a.phase == "budget":
        tuning = json.loads((RESULTS / "tuning.json").read_text())
        run_tasks(make_tasks(eval_blocks(), lambda R: [98, 99], tuning, a.blocks), RESULTS / "budget", a.workers, fresh=True)
    else:
        if not a.approved:
            sys.exit("evaluation seeds need review approval: re-run with --approved once tests, tuning.json and the budget are approved")
        tuning = json.loads((RESULTS / "tuning.json").read_text())
        seeds = lambda R: range(b.EVAL_SEED_START, b.EVAL_SEED_START + R)
        run_tasks(make_tasks(eval_blocks(), seeds, tuning, a.blocks), RESULTS / "eval", a.workers)


if __name__ == "__main__":
    main()
